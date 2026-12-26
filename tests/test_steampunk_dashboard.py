"""Tests for Space-Edge Steampunk Command Deck, Hardware Telemetry Probe, Vault Lockbox, and Chat API.

All temporary SQLite WAL files, vault envelopes, and UNIX sockets execute strictly
under GEMMA_OS_TMP_DIR on the verified SSD.
"""

import dataclasses
import json
import os
import shutil
import unittest
import urllib.request
from typing import Any, Dict

from gemma_os.config import GemmaOSConfig
from gemma_os.dashboard import (
    DashboardStateController,
    GemmaOSDashboardServer,
)


def _http_get_json(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class SteampunkDashboardAndTelemetryTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_dash_test_{os.getpid()}")
        os.makedirs(self.test_root, exist_ok=True)
        self.cfg = dataclasses.replace(
            base_cfg,
            data_dir=self.test_root,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(self.test_root, "dash_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(self.test_root, "lora_jsonl"),
            socket_path=os.path.join(self.test_root, "gos_dash.sock"),
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)

    def test_steampunk_ui_html_and_live_hardware_memory_retrieval_telemetry(self) -> None:
        controller = DashboardStateController(
            self.cfg,
            reply_fn=lambda prompt, frame: f"Architect reply for frame {frame['frame_id']} ({len(prompt)} chars)",
        )
        srv = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=controller)
        srv.start_in_background()
        try:
            # 1. Verify air-gapped Space-Edge Steampunk Command Deck HTML renders with zero external CDNs
            with urllib.request.urlopen(f"{srv.url}/", timeout=5.0) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("Aether-Volta Mk.IV", html)
            self.assertIn("Volta sm_72 Engine Room", html)
            self.assertIn("Aetheric Crypto-Vault", html)
            self.assertIn("Aether-Teletype Architect Console", html)
            self.assertNotIn("https://cdn", html)

            # 2. Seal a sensitive password via /api/vault/seal and verify zero secret leak in telemetry
            synthetic_secret = "SyntheticOrbitalVaultPass_7744!"
            seal_res = _http_post_json(
                f"{srv.url}/api/vault/seal",
                {
                    "key_name": "orbital_ssh_key",
                    "secret_value": synthetic_secret,
                    "description": "Synthetic lab credential sealed from dashboard lockbox",
                },
            )
            self.assertTrue(seal_res["ok"])
            self.assertEqual(seal_res["result"]["vault_ref"], "VAULT_REF:orbital_ssh_key")
            self.assertNotIn(synthetic_secret, json.dumps(seal_res))

            # 3. Verify /api/telemetry reports live Xavier hardware, memory, retrievals, and sealed vault
            tel_payload = _http_get_json(f"{srv.url}/api/telemetry")
            self.assertTrue(tel_payload["ok"])
            tel = tel_payload["telemetry"]
            self.assertNotIn(synthetic_secret, json.dumps(tel))

            hw = tel["hardware"]
            self.assertGreater(hw["ram"]["total_mib"], 1024)
            self.assertGreater(hw["ssd"]["total_gib"], 10.0)
            self.assertGreaterEqual(hw["gpu_pct"], 0.0)
            self.assertLessEqual(hw["gpu_pct"], 100.0)

            vault_info = tel["vault"]
            self.assertTrue(vault_info["sealed"])
            self.assertEqual(vault_info["vault_mode"], "0o600")
            self.assertEqual(vault_info["key_mode"], "0o400")
            self.assertEqual(vault_info["key_count"], 1)
            self.assertEqual(vault_info["vault_keys"][0]["vault_ref"], "VAULT_REF:orbital_ssh_key")

            mem_info = tel["memory"]
            self.assertGreaterEqual(mem_info["active_total"], 1)
            self.assertGreaterEqual(mem_info["priority_counts"]["CRITICAL_LOCKED"], 1)
        finally:
            srv.shutdown()

    def test_dashboard_chat_plasticity_secret_redaction_and_recall_probe(self) -> None:
        captured_prompts = []

        def _mock_reply(prompt: str, frame: Dict[str, Any]) -> str:
            captured_prompts.append(prompt)
            return f"Acknowledged ({len(frame.get('causal_recalls', []))} recalls)"

        controller = DashboardStateController(self.cfg, reply_fn=_mock_reply)
        srv = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=controller)
        srv.start_in_background()
        try:
            # Seed an initial architectural memory node via /rule slash command
            cmd_res = _http_post_json(
                f"{srv.url}/api/chat",
                {"message": "/rule R-VOLTA Always compile native sm_72 FP16 kernels on Xavier"},
            )
            self.assertTrue(cmd_res["ok"])
            self.assertTrue(cmd_res["result"]["is_command"])

            # Normal chat turn that accidentally includes an inline password
            accidental_pwd = "AccidentalInlineSecret9911"
            turn1 = _http_post_json(
                f"{srv.url}/api/chat",
                {"message": f"Check Volta kernel config with password={accidental_pwd}"},
            )
            self.assertTrue(turn1["ok"])
            self.assertTrue(turn1["result"]["secret_redacted"])
            self.assertIn("VAULT GATE", turn1["result"]["reply"])
            # Ensure raw secret never reached the Executive prompt or session history!
            self.assertTrue(all(accidental_pwd not in p for p in captured_prompts))
            self.assertNotIn(accidental_pwd, json.dumps(controller.session.history))

            # Conversational correction triggers real-time plasticity (<5 ms)
            turn2 = _http_post_json(
                f"{srv.url}/api/chat",
                {"message": "No, use q8_0 KV cache quantization instead of f16 KV cache for 32K context."},
            )
            self.assertTrue(turn2["ok"])
            self.assertTrue(turn2["result"]["trained_realtime"])
            self.assertIsNotNone(turn2["result"]["correction_node_id"])

            # Live Chrono-Scope Recall Probe increments retrieval hits
            probe = _http_post_json(
                f"{srv.url}/api/recall",
                {"query": "q8_0 KV cache quantization", "max_slots": 4},
            )
            self.assertTrue(probe["ok"])
            self.assertGreaterEqual(len(probe["result"]["recalls"]), 1)

            tel = _http_get_json(f"{srv.url}/api/telemetry")["telemetry"]
            self.assertGreaterEqual(tel["retrievals"]["total_recall_hits"], 1)
            self.assertGreaterEqual(tel["retrievals"]["frames_published"], 2)

            # Seed sample Steward/Executive log lines (including a synthetic leaked token) and verify /api/logs
            os.makedirs(self.cfg.log_dir, exist_ok=True)
            fake_log_token = "ghp_" + ("Z" * 28)
            with open(os.path.join(self.cfg.log_dir, "steward_server.log"), "w", encoding="utf-8") as sfh:
                sfh.write(f"Steward E4B ready on :8091 | token={fake_log_token}\n")
            with open(os.path.join(self.cfg.log_dir, "executive_server.log"), "w", encoding="utf-8") as efh:
                efh.write("Executive 26B-A4B MoE ready on :8090\n")

            all_logs = _http_get_json(f"{srv.url}/api/logs?source=all&lines=40")
            self.assertTrue(all_logs["ok"])
            joined = "\n".join(all_logs["logs"]["lines"])
            self.assertIn("[DASH]", joined)
            self.assertIn("[STEWARD]", joined)
            self.assertIn("[EXEC]", joined)
            self.assertNotIn(fake_log_token, joined)
            self.assertNotIn(accidental_pwd, joined)

            exec_only = _http_get_json(f"{srv.url}/api/logs?source=executive&lines=20")
            self.assertTrue(exec_only["ok"])
            self.assertEqual(len(exec_only["logs"]["lines"]), 1)
            self.assertIn("Executive 26B-A4B", exec_only["logs"]["lines"][0])
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
