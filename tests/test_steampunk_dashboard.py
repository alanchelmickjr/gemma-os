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

            # 1b. Verify iPhone 16e / iPhone SE mobile cockpit layout & CSS cascade priority
            self.assertIn("viewport-fit=cover", html)
            self.assertIn('data-mview="chat"', html)
            self.assertIn('class="mobile-dock"', html)
            self.assertIn('class="mobile-ticker"', html)
            self.assertIn("function setMobileView(", html)
            self.assertIn("function syncMobileViewportHeight(", html)
            self.assertIn("function autoResizeChatInput(", html)
            self.assertIn("line-height: 20px !important;", html)
            self.assertIn("font-size: 16px !important;", html)
            self.assertIn("height: var(--vvh, 100dvh);", html)
            self.assertIn("flex-shrink: 0;", html)
            self.assertIn("overflow-wrap: anywhere;", html)
            self.assertIn(".msg-card.agy {", html)
            self.assertIn(".msg-card.gemma-to-agy {", html)
            self.assertIn("function syncRecentChatStream(", html)
            self.assertIn('"GEMMA_TO_AGY"', html)
            base_binnacle_pos = html.index(".gauge-binnacle {")
            base_right_stack_pos = html.index(".right-stack {")
            mobile_media_pos = html.index("@media (max-width: 819px)")
            self.assertGreater(
                mobile_media_pos,
                max(base_binnacle_pos, base_right_stack_pos),
                "Mobile @media (max-width: 819px) must appear after base .gauge-binnacle/.right-stack rules",
            )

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

    def test_nonblocking_telemetry_during_inference_and_single_frame_per_turn(self) -> None:
        import threading
        import time
        from gemma_os.mcp_server import GemmaOSMcpServer
        from gemma_os.socket_bridge import BridgeClient, GemmaOSService, UnixSocketDaemon

        # 1. Verify MCP requires a source and cannot set memory priority
        mcp = GemmaOSMcpServer(self.cfg)
        tools_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert tools_resp is not None
        store_tool = [t for t in tools_resp["result"]["tools"] if t["name"] == "gemma_store_memory"][0]
        self.assertIn("source_ref", store_tool["inputSchema"]["required"])
        self.assertNotIn("priority", store_tool["inputSchema"]["properties"])

        # 2. Verify UnixSocketDaemon serves graph_telemetry non-blockingly while consult_architect is active
        svc = GemmaOSService(self.cfg)
        started_exec = threading.Event()

        def _slow_post(**kwargs: Any) -> Dict[str, Any]:
            if kwargs.get("port") == self.cfg.executive_port:
                started_exec.set()
                time.sleep(0.55)
                return {"choices": [{"message": {"content": "Simulated Volta 26B-A4B reply"}}]}
            return {"choices": [{"message": {"content": '{"scene_summary":"test","should_store":false}'}}]}

        svc.coordinator._post_chat_completion = _slow_post  # type: ignore[method-assign]
        daemon = UnixSocketDaemon(self.cfg, service=svc)
        daemon.start_in_background()
        client = BridgeClient(self.cfg, allow_direct_fallback=False)
        try:
            chat_out: Dict[str, Any] = {}

            def _run_chat() -> None:
                from gemma_os.chat_session import ConversationalSession

                sess = ConversationalSession(self.cfg, client=client)
                chat_out.update(sess.process_turn("Explain single-bus GPU heartbeat arbitration."))

            worker = threading.Thread(target=_run_chat)
            worker.start()
            self.assertTrue(started_exec.wait(timeout=3.0))

            # Poll telemetry WHILE Executive turn is still sleeping inside _slow_post
            t0 = time.monotonic()
            tel = client.call("graph_telemetry")
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.25, "graph_telemetry blocked on active consult_architect!")

            worker.join(timeout=3.0)
            self.assertEqual(chat_out["reply"], "Simulated Volta 26B-A4B reply")
            # Exactly ONE AttentionFrame should have been published for the turn (no duplicate build!)
            tel_after = client.call("graph_telemetry")
            self.assertEqual(tel_after["frames_published"], 1)
        finally:
            daemon.shutdown()

    def test_voice_mute_controls_and_sysfs_mute_led_sync(self) -> None:
        from gemma_os.duplex_audio import PowerConfLedController, VoiceDaemonManager

        fake_hidraw = os.path.join(self.test_root, "fake_hidraw6")
        fake_mute_brightness = os.path.join(self.test_root, "fake_mute_brightness")
        with open(fake_hidraw, "wb") as fh:
            fh.write(b"")
        with open(fake_mute_brightness, "w", encoding="utf-8") as fh:
            fh.write("0")

        hid_writes = []
        pa_mutes = []
        leds = PowerConfLedController(
            self.cfg,
            hidraw_path=fake_hidraw,
            mute_brightness_path=fake_mute_brightness,
            write_report_fn=lambda path, payload: (hid_writes.append(payload) or len(payload)),
        )
        controller = DashboardStateController(self.cfg)
        controller.voice_mgr = VoiceDaemonManager(
            self.cfg,
            led_controller=leds,
            set_pa_mute_fn=lambda src, m: pa_mutes.append((src, m)),
        )
        # Simulate an active voice daemon PID using our own test PID
        with open(controller.voice_mgr.pid_file, "w", encoding="utf-8") as pfh:
            pfh.write(f"{os.getpid()}\n")
        with open(controller.voice_mgr.state_file, "w", encoding="utf-8") as sfh:
            json.dump({"phase": "LISTENING", "muted": False, "turn_seq": 0, "recent_turns": []}, sfh)
        with open(controller.voice_mgr.log_file, "w", encoding="utf-8") as lfh:
            lfh.write("[VOICE] Anker PowerConf 48kHz capture active\n")

        srv = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=controller)
        srv.start_in_background()
        try:
            with urllib.request.urlopen(f"{srv.url}/", timeout=5.0) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("VOICE OFF", html)
            self.assertIn("btnVoiceToggle", html)
            self.assertIn("btnVoiceMute", html)

            m_res = _http_post_json(f"{srv.url}/api/voice", {"action": "mute"})
            self.assertTrue(m_res["ok"])
            self.assertTrue(m_res["result"]["muted"])
            self.assertEqual(m_res["result"]["phase"], "MUTED")
            # Crucial: when hidraw succeeds, sysfs MUST NOT be touched (prevents kernel hidinput_led_worker hangup!)
            with open(fake_mute_brightness, "r", encoding="utf-8") as bfh:
                self.assertEqual(bfh.read().strip(), "0")
            self.assertEqual(hid_writes[-1], b"\x02\x03\x00")
            self.assertTrue(pa_mutes[-1][0].startswith("alsa_input."))
            self.assertIs(pa_mutes[-1][1], True)

            u_res = _http_post_json(f"{srv.url}/api/voice", {"action": "unmute"})
            self.assertTrue(u_res["ok"])
            self.assertFalse(u_res["result"]["muted"])
            self.assertEqual(u_res["result"]["phase"], "LISTENING")
            self.assertEqual(hid_writes[-1], b"\x02\x11\x00")
            self.assertTrue(pa_mutes[-1][0].startswith("alsa_input."))
            self.assertIs(pa_mutes[-1][1], False)

            # Even when voice daemon is OFF (no PID), clicking MUTE turns both Anker (0x03) and Dashboard RED,
            # and unmuting while OFF returns cleanly to OFF (0x00), NEVER LISTENING!
            os.remove(controller.voice_mgr.pid_file)
            idle_mute = _http_post_json(f"{srv.url}/api/voice", {"action": "toggle_mute"})
            self.assertFalse(idle_mute["result"]["running"])
            self.assertTrue(idle_mute["result"]["muted"])
            self.assertEqual(idle_mute["result"]["phase"], "MUTED")
            self.assertEqual(hid_writes[-1], b"\x02\x03\x00")

            idle_unmute = _http_post_json(f"{srv.url}/api/voice", {"action": "toggle_mute"})
            self.assertFalse(idle_unmute["result"]["running"])
            self.assertFalse(idle_unmute["result"]["muted"])
            self.assertEqual(idle_unmute["result"]["phase"], "OFF")
            self.assertEqual(hid_writes[-1], b"\x02\x00\x00")

            self.assertIn("VOICE: OFF", html)
            self.assertIn("VOICE: ON", html)
            self.assertIn("WAKE: ON", html)
            self.assertIn("WAKE: OFF", html)
            self.assertIn("WAKE: GEMMA-PRIME", html)
            self.assertIn("MUTE: OFF", html)
            self.assertIn("MUTE: ON", html)

            w_off = _http_post_json(f"{srv.url}/api/voice", {"action": "toggle_wake"})
            self.assertTrue(w_off["ok"])
            self.assertFalse(w_off["result"]["wakeword_enabled"])
            self.assertEqual(w_off["result"]["wakeword_phrase"], "Hello Gemma-Prime")
            w_on = _http_post_json(f"{srv.url}/api/voice", {"action": "toggle_wake"})
            self.assertTrue(w_on["result"]["wakeword_enabled"])

            # Verify a dead/zombie child PID in pid_file is reaped immediately and NEVER reported as LISTENING
            import subprocess
            import time

            dead_child = subprocess.Popen(["/bin/true"])
            time.sleep(0.05)  # dead_child is now an unreaped zombie until waitpid/poll!
            with open(controller.voice_mgr.pid_file, "w", encoding="utf-8") as pfh:
                pfh.write(f"{dead_child.pid}\n")
            with open(controller.voice_mgr.state_file, "w", encoding="utf-8") as sfh:
                json.dump({"phase": "LISTENING", "muted": False}, sfh)
            z_status = controller.voice_mgr.get_status()
            dead_child.wait()
            self.assertFalse(z_status["running"])
            self.assertEqual(z_status["phase"], "OFF")

            # And if hidraw is unavailable, sysfs fallback still works
            fallback_leds = PowerConfLedController(
                self.cfg,
                hidraw_path=None,
                mute_brightness_path=fake_mute_brightness,
                write_report_fn=lambda _p, _b: (_ for _ in ()).throw(OSError("no hidraw")),
            )
            fallback_leds._explicit_path = "/nonexistent/hidraw"
            self.assertTrue(fallback_leds.set_state("MUTED"))
            with open(fake_mute_brightness, "r", encoding="utf-8") as bfh:
                self.assertEqual(bfh.read().strip(), "1")

            vlog = _http_get_json(f"{srv.url}/api/logs?source=voice&lines=10")
            self.assertTrue(vlog["ok"])
            self.assertIn("48kHz capture active", "\n".join(vlog["logs"]["lines"]))
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
