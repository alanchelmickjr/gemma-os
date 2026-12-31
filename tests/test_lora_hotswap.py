"""Tests for T3 FP16 LoRA Crystallization, Volta sm_72 Validation, Hot-Swap & Rollback."""

import dataclasses
import json
import os
import shutil
import struct
import unittest
from typing import Any, Dict, List

from gemma_os.config import GemmaOSConfig
from gemma_os.gates import GateViolationError
from gemma_os.lora_hotswap import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGUF_MAGIC,
    LLAMA_FTYPE_MOSTLY_BF16,
    T3LoraHotSwapManager,
    validate_gguf_lora_adapter,
)
from gemma_os.orchestrator import LongTermConsolidationWorker, _ActivityTrackingService
from gemma_os.salience import SalienceSignals
from gemma_os.socket_bridge import GemmaOSService


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_minimal_gguf_lora(
    path: str,
    *,
    general_type: str = "adapter",
    adapter_type: str = "lora",
    tensor_ggml_type: int = GGML_TYPE_F16,
    file_type: int = 1,
) -> str:
    """Writes a valid GGUF v3 binary header with 3 KV entries and 1 LoRA weight tensor."""
    kvs = [
        _pack_gguf_str("general.type") + struct.pack("<I", 8) + _pack_gguf_str(general_type),
        _pack_gguf_str("adapter.type") + struct.pack("<I", 8) + _pack_gguf_str(adapter_type),
        _pack_gguf_str("general.file_type") + struct.pack("<II", 4, file_type),
        _pack_gguf_str("adapter.lora.alpha") + struct.pack("<If", 6, 16.0),
    ]
    tensor_info = (
        _pack_gguf_str("blk.0.attn_q.weight.lora_a")
        + struct.pack("<I", 2)
        + struct.pack("<QQ", 16, 64)
        + struct.pack("<IQ", tensor_ggml_type, 0)
    )
    payload = b"\x00" * 128
    with open(path, "wb") as fh:
        fh.write(GGUF_MAGIC)
        fh.write(struct.pack("<IQQ", 3, 1, len(kvs)))
        for kv in kvs:
            fh.write(kv)
        fh.write(tensor_info)
        fh.write(payload)
    return path


class T3LoraHotSwapTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_lora_test_{os.getpid()}_{id(self)}")
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)
        os.makedirs(self.test_root, exist_ok=True)
        data_dir = os.path.join(self.test_root, "data")
        self.cfg = dataclasses.replace(
            base_cfg,
            storage_root=self.test_root,
            data_dir=data_dir,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(data_dir, "lora_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(data_dir, "consolidation_jsonl"),
            socket_path=os.path.join(data_dir, "gos.sock"),
            sandbox_home_dir=os.path.join(data_dir, "sb_home"),
            sandbox_tmp_dir=os.path.join(self.test_root, "tmp", "sb_tmp"),
            lora_crystallize_threshold=4,
            lora_active_scale=0.85,
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)

    def test_fp16_accepted_while_bf16_and_non_ssd_paths_are_rejected(self) -> None:
        fp16_path = _write_minimal_gguf_lora(
            os.path.join(self.test_root, "steward_v1_fp16.gguf"),
            tensor_ggml_type=GGML_TYPE_F16,
            file_type=1,
        )
        meta = validate_gguf_lora_adapter(self.cfg, fp16_path)
        self.assertEqual(meta["precision_rule"], "FP16_ONLY_ON_VOLTA_SM72")
        self.assertEqual(meta["tensor_ggml_types"], [GGML_TYPE_F16])
        self.assertEqual(len(meta["sha256"]), 64)

        bf16_tensor_path = _write_minimal_gguf_lora(
            os.path.join(self.test_root, "bad_bf16_tensor.gguf"),
            tensor_ggml_type=GGML_TYPE_BF16,
            file_type=1,
        )
        with self.assertRaises(GateViolationError):
            validate_gguf_lora_adapter(self.cfg, bf16_tensor_path)

        bf16_meta_path = _write_minimal_gguf_lora(
            os.path.join(self.test_root, "bad_bf16_ftype.gguf"),
            tensor_ggml_type=GGML_TYPE_F16,
            file_type=LLAMA_FTYPE_MOSTLY_BF16,
        )
        with self.assertRaises(GateViolationError):
            validate_gguf_lora_adapter(self.cfg, bf16_meta_path)

        # Reject /tmp path outside verified SSD storage_root
        with self.assertRaises(GateViolationError):
            validate_gguf_lora_adapter(self.cfg, "/tmp/forbidden_emmc_adapter.gguf")

    def test_live_hotswap_steward_cli_args_and_automatic_rollback_on_health_failure(self) -> None:
        mgr = T3LoraHotSwapManager(self.cfg)
        v1_path = _write_minimal_gguf_lora(os.path.join(self.test_root, "steward_v1_fp16.gguf"))
        v2_path = _write_minimal_gguf_lora(os.path.join(self.test_root, "steward_v2_fp16.gguf"))

        swaps_sent: List[List[Dict[str, Any]]] = []

        def fake_swap(_host: str, _port: int, payload: List[Dict[str, Any]], _timeout: float) -> Any:
            swaps_sent.append(payload)
            return payload

        # 1. Activate v1 with healthy Steward -> applied_live=True and exact FNAME:SCALE CLI flag
        res1 = mgr.activate_adapter(
            v1_path,
            scale=0.75,
            manifest_version=1,
            health_fn=lambda: True,
            hot_swap_fn=fake_swap,
        )
        self.assertTrue(res1["ok"])
        self.assertTrue(res1["applied_live"])
        self.assertFalse(res1["restart_required"])
        self.assertEqual(swaps_sent[-1], [{"id": 0, "scale": 0.75}])
        self.assertEqual(
            mgr.build_steward_cli_args(),
            ["--lora-scaled", f"{v1_path}:0.7500"],
        )

        # 2. Attempt to activate v2, but post-swap healthcheck fails -> automatic rollback to v1!
        checks = iter([True, False])
        res2 = mgr.activate_adapter(
            v2_path,
            scale=1.0,
            manifest_version=2,
            health_fn=lambda: next(checks),
            hot_swap_fn=fake_swap,
        )
        self.assertFalse(res2["ok"])
        self.assertTrue(res2["rolled_back"])
        st = mgr.load_state()
        self.assertTrue(st["enabled"])
        self.assertEqual(st["active_adapter_gguf"], v1_path)
        self.assertAlmostEqual(st["active_scale"], 0.75)
        self.assertEqual(st["rollback_count"], 1)

        # 3. Tamper with v1 file bytes -> build_steward_cli_args detects SHA-256 mismatch and rolls back to base
        with open(v1_path, "ab") as fh:
            fh.write(b"corrupt")
        self.assertEqual(mgr.build_steward_cli_args(), [])
        self.assertFalse(mgr.is_active())

    def test_consolidation_manifest_crystallization_and_rpc_integration(self) -> None:
        svc = _ActivityTrackingService(self.cfg)
        try:
            for idx in range(4):
                svc.graph.ingest_node(
                    kind="CORRECTION",
                    detail={"origin": "operator"},
                    summary=f"Volta sm_72 FP16 lesson #{idx + 1}: keep mmproj and LoRA pure F16",
                    signals=SalienceSignals(consequence=0.95, user_correction=0.95, rule_touch=0.8),
                    priority="CRITICAL_LOCKED",
                )
            worker = LongTermConsolidationWorker(self.cfg, svc)
            summary = worker.maybe_consolidate(force=True)
            self.assertIsNotNone(summary)
            self.assertIsNotNone(summary["lora_manifest"])
            self.assertTrue(os.path.isfile(summary["lora_manifest"]))

            with open(summary["lora_manifest"], "r", encoding="utf-8") as mfh:
                manifest = json.load(mfh)
            self.assertEqual(manifest["precision_rule"], "FP16_ONLY_VOLTA" if False else "FP16_ONLY_ON_VOLTA_SM72")
            self.assertGreaterEqual(manifest["lesson_count"], 4)
        finally:
            svc.close()

        rpc = GemmaOSService(self.cfg)
        try:
            st = rpc.handle("lora_status", {})
            self.assertTrue(st["ok"])
            self.assertTrue(st["ready_for_crystallization"])
            self.assertIsNotNone(st["latest_manifest"])
        finally:
            rpc.close()


if __name__ == "__main__":
    unittest.main()
