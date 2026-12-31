"""Tests for Continuous Temporal Stream, Free-RAM Context Bank, Steward Culling & Odometer UI."""

import dataclasses
import json
import os
import shutil
import unittest
import urllib.request
from typing import Any, Dict

from gemma_os.config import GemmaOSConfig
from gemma_os.dashboard import DashboardStateController, GemmaOSDashboardServer
from gemma_os.memory_graph import SalienceMemoryGraph
from gemma_os.ram_context import FreeRamContextManager, compute_scene_retention_weight
from gemma_os.socket_bridge import GemmaOSService

_VERIFIED_SSD_TMP = "/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f/dexter-work-20260912/tmp"


def _http_get_json(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ContinuousRamContextAndStewardTest(unittest.TestCase):
    def setUp(self) -> None:
        base_tmp = os.environ.get("GEMMA_OS_TMP_DIR") or _VERIFIED_SSD_TMP
        self.assertTrue(os.path.realpath(base_tmp).startswith(os.path.dirname(_VERIFIED_SSD_TMP) + os.sep))
        self.assertTrue(base_tmp and os.path.isdir(base_tmp), "Verified SSD TMPDIR must exist")
        self.test_root = os.path.join(base_tmp, f"gos_ramctx_test_{os.getpid()}_{id(self)}")
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)
        os.makedirs(self.test_root, exist_ok=True)

        base_cfg = GemmaOSConfig.from_env()
        data_dir = os.path.join(self.test_root, "data")
        log_dir = os.path.join(self.test_root, "logs")
        tmp_dir = os.path.join(self.test_root, "tmp")
        self.cfg = dataclasses.replace(
            base_cfg,
            storage_root=self.test_root,
            data_dir=data_dir,
            log_dir=log_dir,
            tmp_dir=tmp_dir,
            memory_graph_db_path=os.path.join(data_dir, "graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(data_dir, "lora_jsonl"),
            socket_path=os.path.join(data_dir, "gos.sock"),
            sandbox_home_dir=os.path.join(data_dir, "gemma_sandbox_home"),
            sandbox_tmp_dir=os.path.join(tmp_dir, "gemma_sandbox_tmp"),
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)

    def test_free_ram_dynamic_budget_and_pinned_hot_context_without_compaction(self) -> None:
        graph = SalienceMemoryGraph(self.cfg)
        try:
            # 1. Plenty of free RAM on 64 GB Xavier (42 GiB free) -> scales up to full 20,480 token budget
            abundant_mgr = FreeRamContextManager(
                self.cfg,
                graph,
                ram_probe_fn=lambda: (65536, 43008),
            )
            self.assertEqual(abundant_mgr.get_status()["dynamic_prompt_tokens"], 20480)

            # 2. Tight RAM (only 8.1 GiB free, right at reserve floor) -> smoothly contracts to min_prompt_tokens
            tight_cfg = dataclasses.replace(
                self.cfg,
                ram_context_min_prompt_tokens=600,
                ram_context_max_prompt_tokens=16000,
            )
            tight_mgr = FreeRamContextManager(
                tight_cfg,
                graph,
                ram_probe_fn=lambda: (65536, 8192),
            )
            self.assertEqual(tight_mgr.get_status()["dynamic_prompt_tokens"], 600)

            # 3. Seed an older high-value pinned commitment turn, then push 20 newer chatter turns past the tail
            t0 = 1_798_260_000.0
            hv_turn = graph.append_dialogue_turn(
                user_text="I need to buy you a new large high-speed NVMe drive, I will order it tomorrow.",
                reply_text="Locked in — I will remind you tomorrow to order the high-speed NVMe drive.",
                channel="TEXT",
                salience_score=0.94,
                pinned_high_value=True,
                now_epoch=t0,
            )
            tight_mgr.record_turn(hv_turn)

            for idx in range(20):
                chatter = graph.append_dialogue_turn(
                    user_text=f"Routine status ping #{idx} checking ambient thermals.",
                    reply_text=f"Thermals nominal at 41C on check #{idx}.",
                    channel="TEXT",
                    salience_score=0.15,
                    pinned_high_value=False,
                    now_epoch=t0 + 60.0 * (idx + 1),
                )
                tight_mgr.record_turn(chatter)

            composed = tight_mgr.compose_temporal_context(
                "What do I need to order tomorrow?",
                now_epoch=t0 + 3600.0,
            )
            # Even though the immediate verbatim tail budget only fits a few recent turns,
            # the older high-value drive order turn is retrieved in <0.1ms from resident Free-RAM!
            self.assertGreaterEqual(composed["pinned_episodes_included"], 1)
            self.assertIn("HIGH_VALUE_RAM_PINNED_HISTORY", composed["context_block"])
            self.assertIn("high-speed NVMe drive", composed["context_block"])
            self.assertIn("Time Since Operator's Previous Message:", composed["context_block"])

            # 4. Verify Weight-Over-Time Active Scene Focus: even with abundant 20K RAM budget,
            # older high-weight turns STAY in active scene focus while Steward-culled low-weight chatter FADES!
            abundant_mgr.record_turn(hv_turn)
            for idx in range(10):
                low_chatter = graph.append_dialogue_turn(
                    user_text=f"What is 2 plus 2 check #{idx}?",
                    reply_text="It is 4.",
                    channel="VOICE",
                    salience_score=0.10,
                    pinned_high_value=False,
                    now_epoch=t0 + 3000.0 + 15.0 * idx,
                )
                abundant_mgr.record_turn(low_chatter)

            w_high_old = compute_scene_retention_weight(hv_turn, turn_age_steps=10, elapsed_hours=2.0)
            w_low_recent = compute_scene_retention_weight(low_chatter, turn_age_steps=3, elapsed_hours=0.02)
            self.assertGreater(w_high_old, 0.70)
            self.assertLess(w_low_recent, 0.25)

            scene_ctx = abundant_mgr.compose_temporal_context("Give me our current status", now_epoch=t0 + 3800.0)
            self.assertGreaterEqual(scene_ctx["faded_low_weight_turns"], 7)
            self.assertIn("high-speed NVMe drive", scene_ctx["context_block"])
            self.assertNotIn("check #1?", scene_ctx["context_block"])
            # Immediate last 2 continuity turns still stay for conversational pronoun resolution
            self.assertIn("check #9?", scene_ctx["context_block"])
        finally:
            graph.close()

    def test_natural_commitment_ingest_steward_culling_and_token_timings(self) -> None:
        svc = GemmaOSService(self.cfg)

        def _mock_post(**kwargs: Any) -> Dict[str, Any]:
            if kwargs.get("port") == self.cfg.steward_port:
                user_blob = kwargs["messages"][-1]["content"]
                if "already ordered the new drive" in user_blob:
                    loops = svc.graph.list_open_loops()
                    lid = loops[0]["loop_id"] if loops else None
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "should_store": True,
                                            "kind": "DECISION",
                                            "priority": "OPERATIONAL_HIGH",
                                            "memory_summary": "Operator ordered the new high-speed drive.",
                                            "pin_high_value": True,
                                            "consequence": 0.7,
                                            "resolved_loop_id": lid,
                                        }
                                    )
                                }
                            }
                        ]
                    }
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "should_store": True,
                                        "kind": "OPEN_LOOP",
                                        "priority": "OPERATIONAL_HIGH",
                                        "memory_summary": "Remind Alan to order a new large high-speed drive tomorrow.",
                                        "pin_high_value": True,
                                        "prediction_error": 0.6,
                                        "commitment_loop": 0.96,
                                        "resolved_loop_id": None,
                                    }
                                )
                            }
                        }
                    ]
                }
            # Executive :8090 response with realistic llama-server usage & timings
            return {
                "choices": [{"message": {"content": "Got it — I have locked an open loop to order the drive tomorrow."}}],
                "usage": {"prompt_tokens": 310, "completion_tokens": 18, "total_tokens": 328},
                "timings": {"predicted_n": 18, "predicted_ms": 620.0},
            }

        svc.coordinator._post_chat_completion = _mock_post  # type: ignore[method-assign]
        try:
            turn1 = svc.handle(
                "consult_architect",
                {
                    "question": "I need to buy you a new large high speed drive, I will order one tomorrow.",
                    "async_steward_digest": False,
                },
            )
            self.assertEqual(turn1["prompt_tokens"], 310)
            self.assertEqual(turn1["completion_tokens"], 18)
            self.assertGreater(turn1["tokens_per_sec"], 20.0)
            self.assertGreater(turn1["turn_id"], 0)

            open_loops = svc.graph.list_open_loops()
            self.assertEqual(len(open_loops), 1)
            self.assertEqual(open_loops[0]["summary"], "I need to buy you a new large high speed drive, I will order one tomorrow.")

            # Verify turn was pinned as high-value in both SQLite stream and resident Free-RAM bank
            pinned = svc.graph.list_dialogue_turns(limit=10, pinned_only=True)
            self.assertEqual(len(pinned), 1)
            self.assertEqual(svc.coordinator.ram_context.get_status()["hot_pinned_episodes"], 1)

            # Now operator reports the drive was ordered -> Steward automatically closes the OPEN_LOOP!
            svc.handle(
                "consult_architect",
                {
                    "question": "I already ordered the new drive just now!",
                    "async_steward_digest": False,
                },
            )
            self.assertEqual(len(svc.graph.list_open_loops()), 0)
        finally:
            svc.close()

    def test_dashboard_persistent_chat_history_odometer_and_5line_autofold_html(self) -> None:
        ctrl1 = DashboardStateController(
            self.cfg,
            reply_fn=lambda _p, frame: f"Persistent reply on {frame['frame_id']}\nL2\nL3\nL4\nL5\nL6\nL7",
        )
        srv1 = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=ctrl1)
        srv1.start_in_background()
        try:
            with urllib.request.urlopen(f"{srv1.url}/", timeout=5.0) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("odoRetrieval", html)
            self.assertIn("setOdometerCount", html)
            self.assertIn("foldOffscreenGemmaCards", html)
            self.assertIn("-webkit-line-clamp: 5", html)
            self.assertIn("loadChatHistory", html)
            self.assertIn("asleep-active", html)

            r1 = _http_post_json(f"{srv1.url}/api/chat", {"message": "First persistent stream message"})
            self.assertTrue(r1["ok"])
            self.assertGreater(r1["result"]["completion_tokens"], 0)
            self.assertGreater(r1["result"]["elapsed_ms"], 0.0)
        finally:
            srv1.shutdown()

        # Simulate browser F5 reload + brand-new Dashboard server instance against the same SSD DB!
        ctrl2 = DashboardStateController(self.cfg)
        srv2 = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=ctrl2)
        srv2.start_in_background()
        try:
            hist = _http_get_json(f"{srv2.url}/api/chat/history?limit=50")
            self.assertTrue(hist["ok"])
            turns = hist["history"]["turns"]
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0]["user_text"], "First persistent stream message")
            self.assertIn("Persistent reply", turns[0]["reply_text"])
            self.assertGreater(turns[0]["completion_tokens"], 0)
        finally:
            srv2.shutdown()


if __name__ == "__main__":
    unittest.main()
