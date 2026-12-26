"""Tests for Three-Timescale Real-Time Plasticity & Volta CUDA0 PyTorch Replay.

All temporary SQLite WAL files and CUDA replay payloads execute strictly under
GEMMA_OS_TMP_DIR on the verified SSD.
"""

import dataclasses
import io
import json
import os
import shutil
import unittest

from gemma_os.config import GemmaOSConfig
from gemma_os.mcp_server import GemmaOSMcpServer
from gemma_os.memory_graph import SalienceMemoryGraph
from gemma_os.proprioception import ProprioceptiveSnapshot
from gemma_os.salience import SalienceSignals, compute_initial_salience
from gemma_os.socket_bridge import BridgeClient, UnixSocketDaemon


class RealtimePlasticityAndCudaReplayTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_rt_test_{os.getpid()}")
        os.makedirs(self.test_root, exist_ok=True)
        self.cfg = dataclasses.replace(
            base_cfg,
            data_dir=self.test_root,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(self.test_root, "rt_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(self.test_root, "lora_jsonl"),
            socket_path=os.path.join(self.test_root, "gos_rt.sock"),
        )
        self.graph = SalienceMemoryGraph(self.cfg)

    def tearDown(self) -> None:
        self.graph.close()
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)

    def test_t1_online_contrastive_step_reduces_loss_and_promotes_positive_node(self) -> None:
        t0 = 1_700_000_000.0
        snap = ProprioceptiveSnapshot(
            created_at_epoch=t0,
            repo_root="/home/robot/gemma-os",
            git_branch="feat/realtime-training-loop",
        )
        # Distractor shares more surface words with query initially; target holds verified fix
        neg_id = self.graph.ingest_node(
            kind="DECISION",
            summary="Volta kernel cache config option alpha beta gamma",
            signals=SalienceSignals(consequence=0.8, user_correction=0.6),
            snapshot=snap,
            now_epoch=t0,
        )
        pos_id = self.graph.ingest_node(
            kind="CORRECTION",
            summary="Pin CMAKE_CUDA_ARCHITECTURES=72-real and F16 mmproj for Volta Tensor Cores",
            signals=SalienceSignals(consequence=0.8, user_correction=0.6),
            snapshot=snap,
            now_epoch=t0,
        )

        query = "Volta kernel cache config option for Tensor Cores"
        first_step = self.graph.record_recall_feedback(
            query=query,
            positive_node_id=pos_id,
            negative_node_id=neg_id,
            now_epoch=t0 + 1.0,
        )
        self.assertLess(first_step["loss_after"], first_step["loss_before"])
        self.assertGreater(first_step["margin_after"], first_step["margin_before"])

        # Perform a few rapid real-time steps (<5 ms each) and verify rank flips to pos_id #1
        for k in range(4):
            self.graph.record_recall_feedback(
                query=query,
                positive_node_id=pos_id,
                negative_node_id=neg_id,
                now_epoch=t0 + 2.0 + k,
            )

        ranked = self.graph.recall(query, current_snapshot=snap, now_epoch=t0 + 10.0)
        self.assertEqual(ranked[0].node_id, pos_id)

        # Invariant I anti-salience-inflation clamp still holds strictly
        self.assertLessEqual(
            compute_initial_salience(SalienceSignals(prediction_error=1.0), self.cfg),
            self.cfg.salience_llm_subjective_cap,
        )

    def test_supersede_triggers_automatic_t1_plasticity_persistence_and_rollback(self) -> None:
        t0 = 1_700_000_000.0
        old_id = self.graph.ingest_node(
            kind="DECISION",
            summary="Use BF16 vision projector on Jetson Xavier",
            signals=SalienceSignals(consequence=0.7, user_correction=0.7),
            now_epoch=t0,
        )
        self.assertEqual(self.graph.plasticity.get_status()["step_count"], 0)

        self.graph.supersede_node(
            old_node_id=old_id,
            new_summary="Use F16 vision projector on Jetson Xavier sm_72",
            rationale="Volta lacks native BF16 hardware units",
            now_epoch=t0 + 5.0,
        )
        st = self.graph.plasticity.get_status()
        self.assertEqual(st["step_count"], 1)
        self.assertTrue(st["can_rollback"])
        self.assertGreaterEqual(st["min_weight"], self.cfg.online_metric_min_weight)
        self.assertLessEqual(st["max_weight"], self.cfg.online_metric_max_weight)

        # Reopen SQLite DB to verify learned metric weights persist cleanly
        learned_w = self.graph.plasticity.get_weights()
        self.graph.close()
        reopened = SalienceMemoryGraph(self.cfg)
        try:
            self.assertEqual(reopened.plasticity.get_status()["step_count"], 1)
            self.assertEqual(reopened.plasticity.get_weights(), learned_w)

            # Atomic 1-transaction rollback restores unit weights
            self.assertTrue(reopened.plasticity.rollback_parameters())
            self.assertEqual(reopened.plasticity.get_weights(), [1.0] * reopened.plasticity.dim)
        finally:
            self.graph = reopened

    def test_t2_volta_cuda0_pytorch_adamw_batch_replay(self) -> None:
        t0 = 1_700_000_000.0
        n1 = self.graph.ingest_node(
            kind="CORRECTION",
            summary="Route all scratch and SQLite WAL files to verified SSD UUID mount",
            signals=SalienceSignals(consequence=1.0, user_correction=1.0),
            now_epoch=t0,
        )
        n2 = self.graph.ingest_node(
            kind="EPISODE",
            summary="Write temporary scratch files under root /tmp directory",
            signals=SalienceSignals(prediction_error=0.3),
            now_epoch=t0,
        )
        self.graph.record_recall_feedback(
            query="where to put temporary scratch files during tests",
            positive_node_id=n1,
            negative_node_id=n2,
            now_epoch=t0 + 1.0,
        )

        replay_res = self.graph.plasticity.run_cuda_replay_batch(epochs=16)
        self.assertEqual(replay_res["replayed_triplets"], 1)
        self.assertLessEqual(replay_res["loss_after"], replay_res["loss_before"] + 1e-5)
        if os.path.isfile(self.cfg.trainer_python_bin):
            self.assertIn("cuda:0", replay_res["backend"])
            self.assertIn("Xavier", replay_res["backend"])
        self.assertEqual(self.graph.plasticity.get_status()["pending_cuda_triplets"], 0)

    def test_mcp_and_unix_socket_expose_realtime_training_tools(self) -> None:
        daemon = UnixSocketDaemon(self.cfg)
        daemon.start_in_background()
        try:
            mcp = GemmaOSMcpServer(self.cfg, client=BridgeClient(self.cfg))
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "gemma_training_status", "arguments": {}},
                },
            ]
            in_buf = io.BytesIO("".join(json.dumps(r) + "\n" for r in reqs).encode("utf-8"))
            out_buf = io.BytesIO()
            mcp.serve_stdio(instream=in_buf, outstream=out_buf)
            replies = [json.loads(ln.decode("utf-8")) for ln in out_buf.getvalue().splitlines() if ln.strip()]
            tool_names = [t["name"] for t in replies[0]["result"]["tools"]]
            self.assertIn("gemma_train_feedback", tool_names)
            self.assertIn("gemma_train_cuda_replay", tool_names)
            status_obj = json.loads(replies[1]["result"]["content"][0]["text"])
            self.assertEqual(status_obj["_transport"], "unix_socket")
            self.assertEqual(status_obj["dim"], 256)
        finally:
            daemon.shutdown()


if __name__ == "__main__":
    unittest.main()
