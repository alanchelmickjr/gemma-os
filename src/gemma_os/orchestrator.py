"""Independent Master Orchestrator & Long-Term Background Consolidation Worker.

Implements Sections 1 and 2 of docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md:
- Supervises Steward (E4B), Executive (26B-A4B), and UnixSocketDaemon (0600 gos.sock).
- Auto-restarts crashed model servers on healthcheck ticks.
- Runs LongTermConsolidationWorker during quiet windows under SingleBusGpuArbiter:
  prunes decayed noise, runs Volta CUDA0 PyTorch AdamW replay, and emits versioned
  LoRA crystallization manifests when consolidated lessons reach threshold.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, IO, List, Optional, Tuple

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate
from .lora_hotswap import T3LoraHotSwapManager
from .socket_bridge import GemmaOSService, UnixSocketDaemon
from .wakeword import is_voice_precedence_active


def _http_healthy(host: str, port: int, timeout_sec: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=timeout_sec) as resp:
            return resp.status == 200
    except Exception:
        return False


class _ActivityTrackingService(GemmaOSService):
    """Wraps GemmaOSService to record monotonic timestamps of operator/MCP activity."""

    def __init__(self, cfg: GemmaOSConfig) -> None:
        super().__init__(cfg)
        self.graph.ensure_core_standing_rules()
        self.last_activity_monotonic = time.monotonic()

    def handle(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        on_stream_chunk: Optional[Any] = None,
        should_abort: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if method not in ("status", "training_status", "graph_telemetry", "vault_list", "orchestrator_diagnostics"):
            self.last_activity_monotonic = time.monotonic()
        return super().handle(method, params, on_stream_chunk=on_stream_chunk, should_abort=should_abort)


class LongTermConsolidationWorker:
    """Executes forgetting, Volta CUDA0 replay, and LoRA manifest emission in quiet windows."""

    def __init__(self, cfg: GemmaOSConfig, service: _ActivityTrackingService) -> None:
        self.cfg = cfg
        self.service = service
        self.storage_gate = StorageBoundaryGate(cfg)
        self.cycles_run = 0
        self.last_summary: Dict[str, Any] = {}

    def maybe_consolidate(self, *, force: bool = False) -> Optional[Dict[str, Any]]:
        idle_sec = time.monotonic() - self.service.last_activity_monotonic
        if not force and idle_sec < self.cfg.idle_consolidation_quiet_seconds:
            return None

        if not force:
            voice_on, voice_phase = is_voice_precedence_active(self.cfg)
            if voice_on and voice_phase in ("STARTING", "LISTENING", "THINKING", "SPEAKING"):
                # Defer non-safety background consolidation while operator is in an active voice window
                return None

        with self.service.arbiter.acquire_gpu_phase("PHASE_IDLE_CONSOLIDATION"):
            consol = self.service.graph.run_consolidation_cycle(export_jsonl=True)
            t_status = self.service.graph.plasticity.get_status()
            replay_res: Dict[str, Any] = {"replayed_triplets": 0, "backend": "none"}
            if t_status["pending_cuda_triplets"] > 0:
                replay_res = self.service.graph.plasticity.run_cuda_replay_batch()

            manifest_path = self._maybe_emit_lora_manifest()

        self.cycles_run += 1
        self.last_summary = {
            "cycle": self.cycles_run,
            "timestamp_epoch": time.time(),
            "idle_seconds": round(idle_sec, 2),
            "pruned_nodes": consol["pruned_nodes"],
            "exported_lora_records": consol["exported_lora_records"],
            "cuda_replay": replay_res,
            "lora_manifest": manifest_path,
        }
        return self.last_summary

    def _maybe_emit_lora_manifest(self) -> Optional[str]:
        jsonl_path = os.path.join(self.cfg.lora_dataset_export_dir, "consolidated_lessons.jsonl")
        if not os.path.isfile(jsonl_path):
            return None
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        if len(lines) < self.cfg.lora_crystallize_threshold:
            return None

        adapters_dir = os.path.join(self.cfg.data_dir, "adapters")
        self.storage_gate.assert_allowed_storage_path(adapters_dir, purpose="write LoRA manifest")
        os.makedirs(adapters_dir, exist_ok=True)
        batch_version = len(lines) // self.cfg.lora_crystallize_threshold
        manifest_file = os.path.join(adapters_dir, f"lora_manifest_v{batch_version}.json")
        if os.path.isfile(manifest_file):
            return None

        manifest = {
            "manifest_version": batch_version,
            "created_at_epoch": time.time(),
            "lesson_count": len(lines),
            "dataset_jsonl": jsonl_path,
            "target_steward_model": self.cfg.steward_model_gguf,
            "active_scale": self.cfg.lora_active_scale,
            "precision_rule": "FP16_ONLY_ON_VOLTA_SM72",
        }
        with open(manifest_file, "w", encoding="utf-8") as mfh:
            json.dump(manifest, mfh, indent=2, sort_keys=True)
        return manifest_file


class MasterOrchestrator:
    """Independent 24/7 GemmaOS supervisor managing models, UNIX socket, and consolidation."""

    def __init__(self, cfg: GemmaOSConfig, *, spawn_models: bool = True) -> None:
        self.cfg = cfg
        self.spawn_models = spawn_models
        self.storage_gate = StorageBoundaryGate(cfg)
        os.makedirs(cfg.data_dir, exist_ok=True)
        os.makedirs(cfg.log_dir, exist_ok=True)
        os.makedirs(cfg.tmp_dir, exist_ok=True)
        self.storage_gate.assert_allowed_storage_path(cfg.data_dir, purpose="orchestrator data dir")

        self.pid_file = os.path.join(cfg.data_dir, "orchestrator.pid")
        self.state_file = os.path.join(cfg.data_dir, "orchestrator_state.json")

        self.service = _ActivityTrackingService(cfg)
        self.socket_daemon = UnixSocketDaemon(cfg, service=self.service)
        self.consolidator = LongTermConsolidationWorker(cfg, self.service)
        self.lora_manager = T3LoraHotSwapManager(cfg)

        self._stop_event = threading.Event()
        self._child_lock = threading.Lock()
        self._executive_boot_released = False
        self._children: Dict[str, Tuple[subprocess.Popen, IO[str]]] = {}
        self._restarts: Dict[str, int] = {"steward": 0, "executive": 0, "pulse": 0}

    def _build_runtime_env(self) -> Dict[str, str]:
        runtime_lib = os.path.join(os.path.dirname(os.path.dirname(self.cfg.llama_server_bin)), "lib")
        env = dict(os.environ)
        env["TMPDIR"] = self.cfg.tmp_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        ld_parts = [runtime_lib, "/usr/local/cuda-11.4/lib64", env.get("LD_LIBRARY_PATH", "")]
        env["LD_LIBRARY_PATH"] = ":".join(p for p in ld_parts if p)
        return env

    def _spawn_llama_child(self, role: str) -> None:
        if role == "steward":
            model = self.cfg.steward_model_gguf
            host = self.cfg.steward_host
            port = self.cfg.steward_port
            ctx = self.cfg.steward_ctx_tokens
            ngl = self.cfg.steward_gpu_layers
            kv = self.cfg.steward_kv_cache_type
        else:
            model = self.cfg.executive_model_gguf
            host = self.cfg.executive_host
            port = self.cfg.executive_port
            ctx = self.cfg.executive_ctx_tokens
            ngl = self.cfg.executive_gpu_layers
            kv = self.cfg.executive_kv_cache_type

        if _http_healthy(host, port):
            return

        log_path = os.path.join(self.cfg.log_dir, f"{role}_server.log")
        self.storage_gate.assert_allowed_storage_path(log_path, purpose=f"{role} server log")
        lf = open(log_path, "a", encoding="utf-8")
        cmd = [
            self.cfg.llama_server_bin,
            "-m",
            model,
            "--host",
            host,
            "--port",
            str(port),
            "-ngl",
            str(ngl),
            "-fa",
            "on",
            "-ctk",
            kv,
            "-ctv",
            kv,
            "-c",
            str(ctx),
            "-np",
            "1",
            "--swa-full",
            "-cms",
            "512",
            "--cache-reuse",
            "256",
        ]
        if self.cfg.cpu_pinning_enabled:
            cmd.extend(
                [
                    "--threads",
                    str(self.cfg.llm_num_threads),
                    "--threads-batch",
                    str(self.cfg.llm_num_threads),
                    "--cpu-range",
                    self.cfg.llm_cpu_range,
                    "--cpu-range-batch",
                    self.cfg.llm_cpu_range,
                ]
            )
        if role == "steward":
            cmd.extend(self.lora_manager.build_steward_cli_args())

        target_nice = 6 if role == "steward" else 0

        def _child_preexec() -> None:
            if target_nice > 0:
                try:
                    os.nice(target_nice)
                except OSError:
                    pass

        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=self._build_runtime_env(),
            preexec_fn=_child_preexec if os.name == "posix" else None,
        )
        with self._child_lock:
            self._children[role] = (proc, lf)
        self._log(f"Spawned {role} llama-server pid={proc.pid} on {host}:{port}")

    @staticmethod
    def _log(msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stdout.write(f"[{stamp}] [ORCH] {msg}\n")
        sys.stdout.flush()

    def _pulse_binary_path(self) -> str:
        return os.path.join(self.cfg.storage_root, "gemma-os", "bin", "gemma-pulse")

    def _spawn_pulse_child(self) -> None:
        pulse_bin = self._pulse_binary_path()
        if not os.path.isfile(pulse_bin) or not os.access(pulse_bin, os.X_OK):
            return
        with self._child_lock:
            existing = self._children.get("pulse")
            if existing is not None and existing[0].poll() is None:
                return

        log_path = os.path.join(self.cfg.log_dir, "gemma_pulse.log")
        self.storage_gate.assert_allowed_storage_path(log_path, purpose="gemma-pulse rust daemon log")
        lf = open(log_path, "a", encoding="utf-8")
        env = self._build_runtime_env()
        env["GEMMA_OS_DATA_DIR"] = self.cfg.data_dir
        env["GEMMA_OS_SOCKET_PATH"] = self.cfg.socket_path

        def _pulse_preexec() -> None:
            try:
                os.nice(5)
            except OSError:
                pass
            if hasattr(os, "sched_setaffinity"):
                try:
                    online = set(os.sched_getaffinity(0))
                    non_safety = {c for c in (6, 7) if c in online} or {c for c in online if c not in (0, 1)}
                    if non_safety:
                        os.sched_setaffinity(0, non_safety)
                except OSError:
                    pass

        proc = subprocess.Popen(
            [pulse_bin, "--data-dir", self.cfg.data_dir, "--socket", self.cfg.socket_path],
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=_pulse_preexec if os.name == "posix" else None,
        )
        with self._child_lock:
            self._children["pulse"] = (proc, lf)
        self._log(f"Spawned Rust gemma-pulse autonomous core pid={proc.pid} (cores 6,7 | boots DISARMED unless armed)")

    def _check_and_heal_children(self) -> None:
        if not self.spawn_models:
            return
        roles = ("steward", "executive") if self._executive_boot_released else ("steward",)
        for role in roles:
            with self._child_lock:
                entry = self._children.get(role)
            if entry is None:
                self._spawn_llama_child(role)
                continue
            proc, lf = entry
            if proc.poll() is not None:
                rc = proc.returncode
                lf.close()
                with self._child_lock:
                    self._children.pop(role, None)
                self._restarts[role] += 1
                if role == "steward" and rc != 0 and self.lora_manager.is_active():
                    self.lora_manager.rollback(
                        reason=f"Steward exited (rc={rc}) with active T3 LoRA adapter",
                        apply_live=False,
                    )
                    self._log("Auto-rolled back active T3 LoRA adapter after non-zero Steward exit")
                self._log(f"Child {role} exited (rc={rc}); auto-restarting (#{self._restarts[role]})")
                self._spawn_llama_child(role)

        if self._executive_boot_released and os.path.isfile(self._pulse_binary_path()):
            with self._child_lock:
                p_entry = self._children.get("pulse")
            if p_entry is None:
                self._spawn_pulse_child()
            elif p_entry[0].poll() is not None:
                rc_p = p_entry[0].returncode
                p_entry[1].close()
                with self._child_lock:
                    self._children.pop("pulse", None)
                self._restarts["pulse"] += 1
                self._log(f"Rust gemma-pulse exited (rc={rc_p}); auto-restarting (#{self._restarts['pulse']})")
                self._spawn_pulse_child()

    def write_state_snapshot(self) -> Dict[str, Any]:
        with self._child_lock:
            live_pids = {k: v[0].pid for k, v in self._children.items() if v[0].poll() is None}
        state = {
            "orchestrator_pid": os.getpid(),
            "updated_at_epoch": time.time(),
            "socket_path": self.cfg.socket_path,
            "spawn_models": self.spawn_models,
            "steward_healthy": _http_healthy(self.cfg.steward_host, self.cfg.steward_port),
            "executive_healthy": _http_healthy(self.cfg.executive_host, self.cfg.executive_port),
            "child_pids": live_pids,
            "restarts": dict(self._restarts),
            "consolidation_cycles": self.consolidator.cycles_run,
            "last_consolidation": self.consolidator.last_summary,
            "lora_hotswap": self.lora_manager.get_status()["state"],
        }
        tmp_state = self.state_file + ".tmp"
        with open(tmp_state, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
        os.replace(tmp_state, self.state_file)
        return state

    def _staged_model_and_voice_boot(self) -> None:
        """Loads Steward E4B first, then Executive 26B sequentially to prevent MAXN/USB-UAS tag storms."""
        t_deadline = time.monotonic() + 45.0
        while not self._stop_event.is_set() and time.monotonic() < t_deadline:
            if _http_healthy(self.cfg.steward_host, self.cfg.steward_port):
                break
            time.sleep(0.5)

        if self._stop_event.is_set():
            return

        self._executive_boot_released = True
        self._spawn_llama_child("executive")
        self.write_state_snapshot()

        e_deadline = time.monotonic() + 90.0
        while not self._stop_event.is_set() and time.monotonic() < e_deadline:
            if _http_healthy(self.cfg.executive_host, self.cfg.executive_port):
                break
            time.sleep(0.75)

        if self._stop_event.is_set():
            return

        self.write_state_snapshot()
        try:
            from .duplex_audio import VoiceDaemonManager

            vmgr = VoiceDaemonManager(self.cfg)
            if vmgr.should_autostart():
                v_st = vmgr.start()
                self._log(
                    f"Auto-resumed PowerConf full-duplex voice (pid={v_st.get('pid')} | "
                    f"wakeword='{v_st.get('wakeword_phrase')}' [{v_st.get('wakeword_enabled')}])"
                )
        except Exception as exc:
            self._log(f"Voice auto-resume skipped: {exc}")

        # Pre-warm Executive-26B Slot-0 SWA KV prefix so the operator's very first turn is instant
        try:
            t_w0 = time.monotonic()
            self.service.coordinator.run_executive_turn(
                "standby",
                persist_to_stream=False,
                async_steward_digest=False,
                max_tokens=1,
            )
            self._log(f"Pre-warmed Executive-26B Slot-0 KV prefix in {(time.monotonic() - t_w0):.1f}s")
        except Exception as exc:
            self._log(f"Executive KV pre-warm skipped: {exc}")

        # Launch native ARM64 Rust gemma-pulse autonomous core (respects DISARMED default in pulse_control.json)
        self._spawn_pulse_child()
        self.write_state_snapshot()

    def start(self) -> None:
        with open(self.pid_file, "w", encoding="utf-8") as pfh:
            pfh.write(f"{os.getpid()}\n")
        self.socket_daemon.start_in_background()
        self._log(f"MasterOrchestrator pid={os.getpid()} online | socket={self.cfg.socket_path}")
        if self.spawn_models:
            if self.cfg.dashboard_enabled and not _http_healthy(self.cfg.dashboard_host, self.cfg.dashboard_port):
                try:
                    from .dashboard import GemmaOSDashboardServer

                    self._dashboard = GemmaOSDashboardServer(self.cfg)
                    self._dashboard.start_in_background()
                    self._log(f"Steampunk Command Deck online at {self._dashboard.url}")
                except OSError as exc:
                    self._log(f"Dashboard bind skipped: {exc}")
                    self._dashboard = None
            # Stage 1: Load Steward-E4B first; Stage 2 (background thread): Executive-26B + PowerConf Voice
            self._spawn_llama_child("steward")
            threading.Thread(target=self._staged_model_and_voice_boot, daemon=True).start()
        self.write_state_snapshot()

    def run_forever(self) -> None:
        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

        self.start()
        next_health = time.monotonic() + self.cfg.healthcheck_interval_seconds
        next_consol = time.monotonic() + self.cfg.consolidation_check_interval_seconds
        poll_quantum = min(
            1.0,
            self.cfg.healthcheck_interval_seconds,
            self.cfg.consolidation_check_interval_seconds,
        )
        try:
            while not self._stop_event.wait(timeout=poll_quantum):
                now_m = time.monotonic()
                if now_m >= next_health:
                    self._check_and_heal_children()
                    self.write_state_snapshot()
                    next_health = now_m + self.cfg.healthcheck_interval_seconds
                if now_m >= next_consol:
                    res = self.consolidator.maybe_consolidate()
                    if res is not None:
                        replayed = int((res.get("cuda_replay") or {}).get("replayed_triplets", 0))
                        if (
                            res["cycle"] == 1
                            or res["pruned_nodes"] > 0
                            or res["exported_lora_records"] > 0
                            or replayed > 0
                        ):
                            self._log(
                                f"Consolidation cycle #{res['cycle']} | pruned={res['pruned_nodes']} | "
                                f"lora_exported={res['exported_lora_records']}"
                            )
                    self.write_state_snapshot()
                    next_consol = now_m + self.cfg.consolidation_check_interval_seconds
        finally:
            self._log("MasterOrchestrator shutting down cleanly")
            self.shutdown()

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            from .duplex_audio import VoiceDaemonManager

            VoiceDaemonManager(self.cfg).stop(preserve_autostart=True)
        except Exception:
            pass
        dash = getattr(self, "_dashboard", None)
        if dash is not None:
            try:
                dash.shutdown()
            except Exception:
                pass
            self._dashboard = None
        with self._child_lock:
            children_items = list(self._children.items())
            self._children.clear()
        for _, (proc, lf) in children_items:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            lf.close()
        self.socket_daemon.shutdown()
        for fpath in (self.pid_file, self.state_file):
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass


def inspect_orchestrator_status(cfg: GemmaOSConfig) -> Dict[str, Any]:
    pid_file = os.path.join(cfg.data_dir, "orchestrator.pid")
    state_file = os.path.join(cfg.data_dir, "orchestrator_state.json")
    pid: Optional[int] = None
    running = False
    if os.path.isfile(pid_file):
        try:
            with open(pid_file, "r", encoding="utf-8") as fh:
                pid = int(fh.read().strip())
            os.kill(pid, 0)
            running = True
        except (OSError, ValueError):
            running = False

    state_data: Dict[str, Any] = {}
    if os.path.isfile(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as sfh:
                state_data = json.load(sfh)
        except (OSError, json.JSONDecodeError):
            state_data = {}

    return {
        "running": running,
        "pid": pid,
        "steward_healthy": _http_healthy(cfg.steward_host, cfg.steward_port),
        "executive_healthy": _http_healthy(cfg.executive_host, cfg.executive_port),
        "socket_exists": os.path.exists(cfg.socket_path),
        "state": state_data,
    }


def stop_orchestrator(cfg: GemmaOSConfig) -> Dict[str, Any]:
    info = inspect_orchestrator_status(cfg)
    pid = info.get("pid")
    if not info["running"] or not pid:
        return {"stopped": False, "reason": "Orchestrator not running"}
    child_pids = list((info.get("state") or {}).get("child_pids", {}).values())
    os.kill(int(pid), signal.SIGTERM)
    deadline = time.monotonic() + max(20.0, cfg.healthcheck_interval_seconds)
    while time.monotonic() < deadline:
        try:
            os.kill(int(pid), 0)
            time.sleep(0.2)
        except OSError:
            return {"stopped": True, "pid": pid}

    # Escalate to SIGKILL so two 26B CUDA0 / USB-UAS model instances can NEVER overlap on MAXN!
    for cpid in child_pids:
        try:
            os.kill(int(cpid), signal.SIGKILL)
        except OSError:
            pass
    try:
        os.kill(int(pid), signal.SIGKILL)
    except OSError:
        pass
    kill_deadline = time.monotonic() + 3.0
    while time.monotonic() < kill_deadline:
        try:
            os.kill(int(pid), 0)
            time.sleep(0.1)
        except OSError:
            break
    for fpath in (
        os.path.join(cfg.data_dir, "orchestrator.pid"),
        os.path.join(cfg.data_dir, "orchestrator_state.json"),
    ):
        if os.path.exists(fpath):
            try:
                os.remove(fpath)
            except OSError:
                pass
    return {"stopped": True, "pid": pid, "escalated_sigkill": True}


def launch_detached_orchestrator(cfg: GemmaOSConfig, *, no_models: bool = False) -> Dict[str, Any]:
    status = inspect_orchestrator_status(cfg)
    if status["running"]:
        return {"started": False, "already_running": True, "pid": status["pid"]}

    gate = StorageBoundaryGate(cfg)
    os.makedirs(cfg.log_dir, exist_ok=True)
    master_log = os.path.join(cfg.log_dir, "master_orchestrator.log")
    gate.assert_allowed_storage_path(master_log, purpose="master orchestrator log")

    cmd: List[str] = [sys.executable, "-B", "-m", "gemma_os.cli", "up", "--foreground"]
    if no_models:
        cmd.append("--no-models")

    env = dict(os.environ)
    env["TMPDIR"] = cfg.tmp_dir
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    src_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")

    with open(master_log, "a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    return {"started": True, "pid": proc.pid, "log_file": master_log}
