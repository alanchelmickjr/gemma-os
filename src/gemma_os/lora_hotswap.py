"""T3 FP16 LoRA Adapter Crystallization, Validation, Safe Hot-Swap & Rollback.

Enforces Volta `sm_72` hardware rules (`FP16_ONLY_ON_VOLTA_SM72`, rejecting BF16)
and SSD storage boundaries (`R-001`):
- Pure-stdlib GGUF v2/v3 header, KV metadata, and GGML tensor dtype verifier.
- Atomic state & 1-step rollback ledger (`${GEMMA_OS_DATA_DIR}/adapters/active_lora_state.json`).
- Exact `llama-server --lora-scaled FNAME:SCALE` argument builder for `Steward-E4B`.
- Zero-downtime `POST /lora-adapters` scale hot-swap with post-swap `/health` verification
  and automatic rollback on crash or failed healthcheck.
"""

import hashlib
import json
import os
import sqlite3
import struct
import time
import urllib.request
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple

from .config import GemmaOSConfig
from .gates import GateViolationError, StorageBoundaryGate
from .realtime_trainer import hot_swap_llama_server_lora

GGUF_MAGIC = b"GGUF"
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30
LLAMA_FTYPE_MOSTLY_BF16 = 32

_GGUF_SCALAR_FORMATS: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _default_http_healthy(host: str, port: int, timeout_sec: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=timeout_sec) as resp:
            return resp.status == 200
    except Exception:
        return False


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"Truncated GGUF stream (expected {n} bytes, got {len(buf)})")
    return buf


def _read_gguf_string(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 4 * 1024 * 1024:
        raise ValueError(f"Implausible GGUF string length: {length}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _read_gguf_value(fh: BinaryIO, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_FORMATS:
        fmt, size = _GGUF_SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if vtype == 8:  # STRING
        return _read_gguf_string(fh)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > 1_000_000:
            raise ValueError(f"Implausible GGUF array count: {count}")
        return [_read_gguf_value(fh, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_gguf_lora_adapter(cfg: GemmaOSConfig, adapter_path: str) -> Dict[str, Any]:
    """Verifies SSD boundary, GGUF v2/v3 structure, adapter type, FP16 Volta rule, and SHA-256."""
    clean_path = os.path.abspath(adapter_path.strip())
    gate = StorageBoundaryGate(cfg)
    gate.assert_allowed_storage_path(clean_path, purpose="validate T3 GGUF LoRA adapter")
    if not os.path.isfile(clean_path):
        raise FileNotFoundError(f"LoRA adapter GGUF not found at '{clean_path}'")

    file_bytes = os.path.getsize(clean_path)
    if file_bytes < 24:
        raise ValueError(f"Invalid GGUF file '{clean_path}' (size {file_bytes} < 24 bytes)")

    metadata: Dict[str, Any] = {}
    tensor_dtypes: List[int] = []

    with open(clean_path, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in '{clean_path}'")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
        if kv_count > 100_000 or tensor_count > 200_000:
            raise ValueError("Implausible GGUF header counts")

        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            metadata[key] = _read_gguf_value(fh, vtype)

        for _ in range(tensor_count):
            _ = _read_gguf_string(fh)  # tensor name
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            if n_dims > 8:
                raise ValueError(f"Invalid GGUF tensor n_dims={n_dims}")
            if n_dims > 0:
                _read_exact(fh, 8 * n_dims)
            ggml_type, _offset = struct.unpack("<IQ", _read_exact(fh, 12))
            tensor_dtypes.append(int(ggml_type))

    gen_type = str(metadata.get("general.type", "adapter")).strip().lower()
    if gen_type != "adapter":
        raise ValueError(f"GGUF general.type must be 'adapter', got '{gen_type}'")

    adapter_type = str(metadata.get("adapter.type", "lora")).strip().lower()
    if adapter_type != "lora":
        raise ValueError(f"GGUF adapter.type must be 'lora', got '{adapter_type}'")

    file_type = metadata.get("general.file_type")
    dtype_str = str(metadata.get("adapter.dtype", "")).strip().lower()
    has_bf16_meta = (
        file_type == LLAMA_FTYPE_MOSTLY_BF16
        or "bf16" in dtype_str
        or "bfloat16" in dtype_str
    )
    has_bf16_tensor = any(dt == GGML_TYPE_BF16 for dt in tensor_dtypes)
    if has_bf16_meta or has_bf16_tensor:
        raise GateViolationError(
            "FP16_ONLY_ON_VOLTA_SM72: BF16 LoRA adapters are forbidden on NVIDIA Volta sm_72"
        )

    return {
        "adapter_gguf": clean_path,
        "sha256": _sha256_file(clean_path),
        "file_bytes": file_bytes,
        "gguf_version": int(version),
        "tensor_count": int(tensor_count),
        "tensor_ggml_types": sorted(set(tensor_dtypes)),
        "precision_rule": "FP16_ONLY_ON_VOLTA_SM72",
        "architecture": metadata.get("general.architecture"),
        "lora_alpha": metadata.get("adapter.lora.alpha"),
    }


class T3LoraHotSwapManager:
    """Manages T3 FP16 LoRA crystallization readiness, safe hot-swap, and instant rollback."""

    def __init__(self, cfg: GemmaOSConfig) -> None:
        self.cfg = cfg
        self.gate = StorageBoundaryGate(cfg)
        self.adapters_dir = os.path.join(cfg.data_dir, "adapters")
        self.gate.assert_allowed_storage_path(self.adapters_dir, purpose="T3 LoRA adapters dir")
        os.makedirs(self.adapters_dir, exist_ok=True)
        self.state_path = os.path.join(self.adapters_dir, "active_lora_state.json")

    def _default_state(self) -> Dict[str, Any]:
        return {
            "enabled": False,
            "active_adapter_gguf": None,
            "active_sha256": None,
            "active_scale": 0.0,
            "slot_id": 0,
            "manifest_version": None,
            "previous_verified": None,
            "rollback_count": 0,
            "last_rollback_reason": None,
            "updated_at_epoch": time.time(),
        }

    def load_state(self) -> Dict[str, Any]:
        if not os.path.isfile(self.state_path):
            return self._default_state()
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            base = self._default_state()
            if isinstance(loaded, dict):
                base.update(loaded)
            return base
        except (OSError, ValueError):
            return self._default_state()

    def _save_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["updated_at_epoch"] = time.time()
        self.gate.assert_allowed_storage_path(self.state_path, purpose="save active_lora_state.json")
        tmp_path = f"{self.state_path}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, self.state_path)
        return state

    def is_active(self) -> bool:
        st = self.load_state()
        return bool(st.get("enabled") and st.get("active_adapter_gguf"))

    def _count_crystallization_inputs(self) -> Tuple[int, int, List[str]]:
        exported_lines = 0
        jsonl_path = os.path.join(self.cfg.lora_dataset_export_dir, "consolidated_lessons.jsonl")
        if os.path.isfile(jsonl_path):
            try:
                with open(jsonl_path, "r", encoding="utf-8") as fh:
                    exported_lines = sum(1 for ln in fh if ln.strip())
            except OSError:
                exported_lines = 0

        db_candidates = 0
        if os.path.isfile(self.cfg.memory_graph_db_path):
            try:
                uri = f"file:{os.path.abspath(self.cfg.memory_graph_db_path)}?mode=ro"
                conn = sqlite3.connect(uri, uri=True, timeout=2.0)
                try:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='consolidation_candidates'"
                    ).fetchone()
                    if row and int(row[0]) > 0:
                        db_candidates = int(
                            conn.execute("SELECT COUNT(*) FROM consolidation_candidates").fetchone()[0]
                        )
                finally:
                    conn.close()
            except sqlite3.Error:
                db_candidates = 0

        manifests: List[str] = []
        if os.path.isdir(self.adapters_dir):
            manifests = sorted(
                os.path.join(self.adapters_dir, fn)
                for fn in os.listdir(self.adapters_dir)
                if fn.startswith("lora_manifest_v") and fn.endswith(".json")
            )
        return exported_lines, db_candidates, manifests

    def get_status(self) -> Dict[str, Any]:
        st = self.load_state()
        exported_lines, db_candidates, manifests = self._count_crystallization_inputs()
        effective_count = max(exported_lines, db_candidates)
        return {
            "ok": True,
            "precision_rule": "FP16_ONLY_ON_VOLTA_SM72",
            "crystallize_threshold": self.cfg.lora_crystallize_threshold,
            "default_scale": self.cfg.lora_active_scale,
            "exported_jsonl_lessons": exported_lines,
            "consolidation_candidates": db_candidates,
            "ready_for_crystallization": effective_count >= self.cfg.lora_crystallize_threshold,
            "manifests": manifests,
            "latest_manifest": manifests[-1] if manifests else None,
            "state": st,
        }

    def build_steward_cli_args(self) -> List[str]:
        """Returns verified llama-server CLI flags (`--lora-scaled FNAME:SCALE`) or auto-rolls back."""
        st = self.load_state()
        adapter = st.get("active_adapter_gguf")
        if not st.get("enabled") or not adapter:
            return []

        try:
            meta = validate_gguf_lora_adapter(self.cfg, str(adapter))
            expected_sha = st.get("active_sha256")
            if expected_sha and meta["sha256"] != expected_sha:
                raise ValueError("Adapter SHA-256 mismatch against active_lora_state.json")
        except Exception as exc:
            self.rollback(
                reason=f"Pre-spawn adapter verification failed ({exc})",
                apply_live=False,
            )
            st = self.load_state()
            adapter = st.get("active_adapter_gguf")
            if not st.get("enabled") or not adapter:
                return []

        scale = float(st.get("active_scale") or 0.0)
        if scale > 0.0:
            return ["--lora-scaled", f"{adapter}:{scale:.4f}"]
        return ["--lora", str(adapter), "--lora-init-without-apply"]

    def activate_adapter(
        self,
        adapter_gguf: str,
        *,
        scale: Optional[float] = None,
        manifest_version: Optional[int] = None,
        slot_id: int = 0,
        apply_live: bool = True,
        arbiter: Optional[Any] = None,
        health_fn: Optional[Callable[[], bool]] = None,
        hot_swap_fn: Optional[Callable[[str, int, List[Dict[str, Any]], float], Any]] = None,
    ) -> Dict[str, Any]:
        """Validates an FP16 GGUF LoRA adapter, updates state, and performs safe live scale swap."""
        eff_scale = float(self.cfg.lora_active_scale if scale is None else scale)
        if eff_scale < 0.0 or eff_scale > 4.0:
            raise ValueError(f"LoRA scale must be in [0.0, 4.0]; got {eff_scale}")

        verified = validate_gguf_lora_adapter(self.cfg, adapter_gguf)
        cur = self.load_state()
        prev_snapshot = {
            "enabled": bool(cur.get("enabled")),
            "active_adapter_gguf": cur.get("active_adapter_gguf"),
            "active_sha256": cur.get("active_sha256"),
            "active_scale": float(cur.get("active_scale") or 0.0),
            "slot_id": int(cur.get("slot_id") or 0),
            "manifest_version": cur.get("manifest_version"),
        }

        cur.update(
            {
                "enabled": True,
                "active_adapter_gguf": verified["adapter_gguf"],
                "active_sha256": verified["sha256"],
                "active_scale": eff_scale,
                "slot_id": int(slot_id),
                "manifest_version": manifest_version,
                "previous_verified": prev_snapshot,
            }
        )
        self._save_state(cur)

        check_health = health_fn or (
            lambda: _default_http_healthy(self.cfg.steward_host, self.cfg.steward_port)
        )
        swap_call = hot_swap_fn or hot_swap_llama_server_lora

        applied_live = False
        restart_required = not apply_live
        if apply_live:
            if not check_health():
                restart_required = True
            else:
                payload = [{"id": int(slot_id), "scale": eff_scale}]
                swap_err: Optional[Exception] = None
                try:
                    if arbiter is not None:
                        with arbiter.acquire_gpu_phase("PHASE_IDLE_CONSOLIDATION"):
                            swap_call(
                                self.cfg.steward_host,
                                self.cfg.steward_port,
                                payload,
                                self.cfg.http_request_timeout_seconds,
                            )
                    else:
                        swap_call(
                            self.cfg.steward_host,
                            self.cfg.steward_port,
                            payload,
                            self.cfg.http_request_timeout_seconds,
                        )
                except Exception as exc:
                    swap_err = exc

                post_healthy = check_health()
                if not post_healthy:
                    rb = self.rollback(
                        reason=(
                            f"Post-swap Steward healthcheck failed ({swap_err})"
                            if swap_err
                            else "Post-swap Steward healthcheck failed"
                        ),
                        apply_live=False,
                    )
                    return {
                        "ok": False,
                        "rolled_back": True,
                        "reason": rb["state"]["last_rollback_reason"],
                        "state": rb["state"],
                    }
                if swap_err is None:
                    applied_live = True
                    restart_required = False
                else:
                    # Steward remained healthy, meaning it was booted without this --lora slot loaded yet
                    applied_live = False
                    restart_required = True

        return {
            "ok": True,
            "rolled_back": False,
            "applied_live": applied_live,
            "restart_required": restart_required,
            "verified_adapter": verified,
            "state": self.load_state(),
        }

    def rollback(
        self,
        *,
        reason: str = "Operator requested T3 LoRA rollback",
        apply_live: bool = True,
        arbiter: Optional[Any] = None,
        hot_swap_fn: Optional[Callable[[str, int, List[Dict[str, Any]], float], Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically restores previous verified LoRA state (or base model scale=0.0)."""
        cur = self.load_state()
        prev = cur.get("previous_verified")
        cur_slot = int(cur.get("slot_id") or 0)

        if isinstance(prev, dict) and prev.get("enabled") and prev.get("active_adapter_gguf"):
            restored_enabled = True
            restored_path = prev.get("active_adapter_gguf")
            restored_sha = prev.get("active_sha256")
            restored_scale = float(prev.get("active_scale") or 0.0)
            restored_slot = int(prev.get("slot_id") or 0)
            restored_ver = prev.get("manifest_version")
        else:
            restored_enabled = False
            restored_path = None
            restored_sha = None
            restored_scale = 0.0
            restored_slot = cur_slot
            restored_ver = None

        cur.update(
            {
                "enabled": restored_enabled,
                "active_adapter_gguf": restored_path,
                "active_sha256": restored_sha,
                "active_scale": restored_scale,
                "slot_id": restored_slot,
                "manifest_version": restored_ver,
                "previous_verified": None,
                "rollback_count": int(cur.get("rollback_count") or 0) + 1,
                "last_rollback_reason": reason[:240],
            }
        )
        self._save_state(cur)

        live_zeroed = False
        if apply_live:
            swap_call = hot_swap_fn or hot_swap_llama_server_lora
            payload = [{"id": restored_slot, "scale": restored_scale}]
            try:
                if arbiter is not None:
                    with arbiter.acquire_gpu_phase("PHASE_IDLE_CONSOLIDATION"):
                        swap_call(
                            self.cfg.steward_host,
                            self.cfg.steward_port,
                            payload,
                            self.cfg.http_request_timeout_seconds,
                        )
                else:
                    swap_call(
                        self.cfg.steward_host,
                        self.cfg.steward_port,
                        payload,
                        self.cfg.http_request_timeout_seconds,
                    )
                live_zeroed = True
            except Exception:
                live_zeroed = False

        return {
            "ok": True,
            "rolled_back": True,
            "applied_live": live_zeroed,
            "state": self.load_state(),
        }
