"""Tests for Bidirectional White House Red Phone, Coffee-Shop Security Guards, and 3-Stage Attention Tuning."""

import dataclasses
import json
import os
import shutil
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple

from gemma_os.config import GemmaOSConfig
from gemma_os.coordinator import classify_operator_intent, deterministic_signal_heuristics
from gemma_os.dashboard import DashboardStateController, GemmaOSDashboardServer, is_trusted_dashboard_host
from gemma_os.gates import GateViolationError
from gemma_os.mcp_server import GemmaOSMcpServer
from gemma_os.proprioception import ProprioceptiveSnapshot
from gemma_os.salience import SalienceSignals, compute_recall_score, unpack_f32
from gemma_os.sandbox import HerdrOrchestrationBridge, SandboxNetworkClient
from gemma_os.socket_bridge import GemmaOSService

_VERIFIED_SSD_TMP = "/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f/dexter-work-20260912/tmp"


class RedPhoneSecurityAndAttentionTuningTest(unittest.TestCase):
    def setUp(self) -> None:
        base_tmp = os.environ.get("GEMMA_OS_TMP_DIR") or _VERIFIED_SSD_TMP
        self.assertTrue(os.path.realpath(base_tmp).startswith(os.path.dirname(_VERIFIED_SSD_TMP) + os.sep))
        self.assertTrue(base_tmp and os.path.isdir(base_tmp), "Verified SSD TMPDIR must exist")
        self.test_root = os.path.join(base_tmp, f"gos_rp_sec_attn_{os.getpid()}_{id(self)}")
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

    def test_coffee_shop_dashboard_csrf_dns_rebinding_csp_and_sandbox_ssrf_guards(self) -> None:
        # 1. Host allowlist accepts loopback & Tailscale IPs/MagicDNS, blocks DNS-rebinding domains
        self.assertTrue(is_trusted_dashboard_host("127.0.0.1:8095"))
        self.assertTrue(is_trusted_dashboard_host("100.103.220.108:8095"))
        self.assertTrue(is_trusted_dashboard_host("[fd7a:115c:a1e0::823a:dc6d]:8095"))
        self.assertTrue(is_trusted_dashboard_host("robot.tailf8ae79.ts.net:8095"))
        self.assertFalse(is_trusted_dashboard_host("evil-coffee-rebind.attacker.com:8095"))

        ctrl = DashboardStateController(self.cfg, reply_fn=lambda _p, _f: "OK")
        srv = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=ctrl)
        srv.start_in_background()
        try:
            # 2. Root HTML includes CSP & clickjacking protection
            with urllib.request.urlopen(f"{srv.url}/", timeout=5.0) as resp:
                self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
                self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertIn("connect-src 'self'", resp.headers.get("Content-Security-Policy", ""))

            # 3. DNS-rebinding GET /api/telemetry with untrusted Host -> 403 Forbidden
            rebind_req = urllib.request.Request(
                f"{srv.url}/api/telemetry",
                headers={"Host": "rebind.evil-cafe.net:8095"},
                method="GET",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_host:
                urllib.request.urlopen(rebind_req, timeout=5.0)
            self.assertEqual(ctx_host.exception.code, 403)

            # 4. Coffee-shop cross-tab CSRF POSTs (Sec-Fetch-Site: cross-site, untrusted Origin, text/plain) -> rejected
            csrf_site_req = urllib.request.Request(
                f"{srv.url}/api/chat",
                data=b'{"message":"hi"}',
                headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_sec:
                urllib.request.urlopen(csrf_site_req, timeout=5.0)
            self.assertEqual(ctx_sec.exception.code, 403)

            csrf_orig_req = urllib.request.Request(
                f"{srv.url}/api/chat",
                data=b'{"message":"hi"}',
                headers={"Content-Type": "application/json", "Origin": "http://captive-portal.cafe.local"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_orig:
                urllib.request.urlopen(csrf_orig_req, timeout=5.0)
            self.assertEqual(ctx_orig.exception.code, 403)

            simple_cors_bypass = urllib.request.Request(
                f"{srv.url}/api/chat",
                data=b'{"message":"hi"}',
                headers={"Content-Type": "text/plain"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_ct:
                urllib.request.urlopen(simple_cors_bypass, timeout=5.0)
            self.assertEqual(ctx_ct.exception.code, 415)

            # 5. Same-origin Tailnet POST with Content-Type: application/json succeeds cleanly
            good_req = urllib.request.Request(
                f"{srv.url}/api/chat",
                data=b'{"message":"Status check"}',
                headers={
                    "Content-Type": "application/json",
                    "Origin": "http://robot.tailf8ae79.ts.net:8095",
                    "Sec-Fetch-Site": "same-origin",
                },
                method="POST",
            )
            with urllib.request.urlopen(good_req, timeout=5.0) as ok_resp:
                body = json.loads(ok_resp.read().decode("utf-8"))
            self.assertTrue(body["ok"])
        finally:
            srv.shutdown()

        # 6. SandboxNetworkClient SSRF guard blocks cloud metadata & local control-plane mutation
        net = SandboxNetworkClient(self.cfg)
        with self.assertRaises(GateViolationError):
            net.net_fetch("http://169.254.169.254/latest/meta-data/")
        with self.assertRaises(GateViolationError):
            net.net_fetch(f"http://127.0.0.1:{self.cfg.dashboard_port}/api/orchestrator", method="POST", body='{"action":"down"}')
        with self.assertRaises(GateViolationError):
            net.net_fetch(f"http://100.103.220.108:{self.cfg.dashboard_port}/api/vault/seal", method="POST", body="{}")

    def test_bidirectional_white_house_red_phone_always_answers_and_spools_when_busy(self) -> None:
        fake_home = os.path.join(self.test_root, "fake_home")
        os.makedirs(os.path.join(fake_home, ".local", "bin"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".config", "herdr"), exist_ok=True)
        herdr_bin = os.path.join(fake_home, ".local", "bin", "herdr")
        herdr_sock = os.path.join(fake_home, ".config", "herdr", "herdr.sock")
        with open(herdr_bin, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(herdr_bin, 0o755)
        with open(herdr_sock, "w", encoding="utf-8") as fh:
            fh.write("")

        hb = HerdrOrchestrationBridge(self.cfg, host_home_dir=fake_home)
        hb._allow_regular_file_socket_for_tests = True
        agent_state = {"status": "done", "prompts": []}

        def _fake_run_herdr(sub_args: List[str], *, timeout_sec: float = 10.0) -> Tuple[int, str, str]:
            if sub_args[:2] == ["status", "client"]:
                return 0, "Version: 0.9.5", ""
            if sub_args[:2] == ["tab", "list"]:
                return 0, '{"result":{"tabs":[{"tab_id":"w7:t4","label":"agy"}]}}', ""
            if sub_args[:2] == ["agent", "list"]:
                payload = {
                    "result": {
                        "agents": [
                            {"agent": "agy", "pane_id": "w7:p5", "tab_id": "w7:t4", "agent_status": agent_state["status"], "focused": True}
                        ]
                    }
                }
                return 0, json.dumps(payload), ""
            if sub_args[:2] in (["workspace", "list"], ["pane", "list"]):
                return 0, '{"result":{}}', ""
            if sub_args[:2] == ["agent", "prompt"]:
                agent_state["prompts"].append(sub_args[3])
                return 0, '{"result":{"ok":true}}', ""
            if sub_args[:2] == ["agent", "read"]:
                return 0, json.dumps({"result": {"text": "AGY RED PHONE ANSWER: Security & attention audit ready."}}), ""
            return 0, "{}", ""

        hb._run_herdr = _fake_run_herdr  # type: ignore[method-assign]

        # 1. Gemma -> Agy immediate answer in a single tool call
        res_idle = hb.call_red_phone("Run coffee-shop security check.", target="agy", wait_for_reply=True, timeout_sec=10.0)
        self.assertTrue(res_idle["ok"])
        self.assertTrue(res_idle["answered"])
        self.assertEqual(res_idle["delivery"], "ANSWERED")
        self.assertIn("AGY RED PHONE ANSWER", res_idle["reply_pane_tail"])
        self.assertEqual(len(agent_state["prompts"]), 1)

        # 2. Gemma -> Agy while Agy is busy ('working'): spools automatically and delivers once idle!
        agent_state["status"] = "working"
        res_busy = hb.call_red_phone("Follow-up memory tuning task.", target="agy", wait_for_reply=False, timeout_sec=6.0)
        self.assertTrue(res_busy["ok"])
        self.assertFalse(res_busy["answered"])
        self.assertTrue(res_busy["queued"])
        self.assertEqual(res_busy["delivery"], "AUTO_QUEUED_RINGS_ON_IDLE")
        # Flip mock agent to idle and confirm background auto-dialer delivers the spooled call
        agent_state["status"] = "done"
        hb._spool_queue.join()
        self.assertEqual(len(agent_state["prompts"]), 2)
        self.assertIn("Follow-up memory tuning task.", agent_state["prompts"][1])

        # 3. Agy -> Gemma via GemmaOSService ('red_phone_to_gemma') & MCP ('gemma_red_phone')
        svc = GemmaOSService(self.cfg)
        svc.coordinator.tool_harness.herdr_bridge = hb
        captured_user_prompts: List[str] = []

        def _mock_exec_post(**kwargs: Any) -> Dict[str, Any]:
            if kwargs.get("port") == self.cfg.executive_port:
                captured_user_prompts.append(kwargs["messages"][-1]["content"])
                return {"choices": [{"message": {"content": "Gemma-Prime on Red Phone: Loud and clear, proceeding without stall."}}]}
            return {"choices": [{"message": {"content": '{"should_store":false}'}}]}

        svc.coordinator._post_chat_completion = _mock_exec_post  # type: ignore[method-assign]
        try:
            inbound = svc.handle(
                "red_phone_to_gemma",
                {"message": "Attention tuning & security guards deployed.", "caller": "AGY@HERDR", "async_steward_digest": False},
            )
            self.assertTrue(inbound["ok"])
            self.assertTrue(inbound["answered"])
            self.assertIn("Loud and clear", inbound["reply"])
            # Scene header MUST explicitly advertise red_phone=ONLINE(agy,codex,claude) so Gemma never forgets!
            self.assertIn("red_phone=ONLINE(agy", captured_user_prompts[-1])

            hist = svc.handle("chat_history", {"limit": 5})["turns"]
            self.assertEqual(hist[-1]["channel"], "RED_PHONE")

            rp_log = svc.handle("red_phone_history", {"limit": 10})
            self.assertTrue(rp_log["ok"])
            self.assertGreaterEqual(len(rp_log["calls"]), 3)

            mcp = GemmaOSMcpServer(self.cfg)
            tools = {t["name"] for t in mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
            self.assertIn("gemma_red_phone", tools)
            self.assertIn("gemma_attention_audit", tools)
        finally:
            svc.close()

    def _spool_bridge(self, states):
        hb = HerdrOrchestrationBridge(self.cfg)
        hb.is_available = lambda: True
        sent = []
        observed = {state: threading.Event() for state in ("blocked", "working", "unknown", "done")}

        def resolve(target):
            state = states[target]
            if state in observed:
                observed[state].set()
            return "pane-" + target, {"agent_status": state}

        def run(args, **_kwargs):
            self.assertEqual(args[:2], ["agent", "prompt"])
            self.assertIn(states[args[2][5:]], ("idle", "done"))
            sent.append(args)
            return 0, "{}", ""

        hb.resolve_target = resolve
        hb.read_output = lambda *_args, **_kwargs: {"output": "Waiting for permission"}
        hb._run_herdr = run

        def finish():
            for target in states:
                states[target] = "done"
            worker = hb._spool_worker
            if worker:
                worker.join(timeout=10)
                self.assertFalse(worker.is_alive(), "Spool worker did not drain/retire")

        self.addCleanup(shutil.rmtree, self.test_root, True)
        self.addCleanup(finish)
        return hb, sent, observed

    def test_blocked_call_waits_for_approval_and_unknown_state_without_losing_message(self) -> None:
        states = {"agy": "blocked"}
        hb, sent, observed = self._spool_bridge(states)
        delivered = threading.Event()
        callbacks = []

        def on_delivered(pane, call_id):
            callbacks.append((pane, call_id))
            delivered.set()

        # Failure to scrape the approval prompt must not discard the queued call.
        with mock.patch.object(hb, "_ensure_spool_worker"), mock.patch.object(
            hb, "read_output", side_effect=OSError("temporary terminal read failure")
        ):
            result = hb.call_red_phone("Finish Cyber Wave scan", target="agy", on_delivered_cb=on_delivered)
        self.assertTrue(result["ok"])
        self.assertTrue(result["queued"])
        self.assertFalse(result["answered"])
        self.assertEqual(result["delivery"], "AUTO_QUEUED_WAITING_APPROVAL")
        self.assertEqual(sent, [])
        # Even after the normal busy deadline, an approval-blocked item is retained.
        hb._spool_queue.queue[0]["deadline"] = time.monotonic() - 1
        observed["blocked"].clear()
        hb._ensure_spool_worker()
        self.assertTrue(observed["blocked"].wait(3))
        states["agy"] = "unknown"
        self.assertTrue(observed["unknown"].wait(4))
        self.assertEqual(sent, [])
        states["agy"] = "done"
        self.assertTrue(delivered.wait(4))
        self.assertEqual(len(sent), 1)
        self.assertIn("Finish Cyber Wave scan", sent[0][3])
        self.assertEqual(callbacks, [("pane-agy", result["call_id"])])
        self.assertEqual(hb.list_red_phone_history()[-1]["status"], "DELIVERED_FROM_SPOOL")

    def test_blocked_target_does_not_starve_another_agent_or_lose_calls_on_discovery_error(self) -> None:
        states = {"agy": "blocked", "codex": "blocked"}
        hb, sent, _observed = self._spool_bridge(states)
        done = threading.Event()
        with mock.patch.object(hb, "_ensure_spool_worker"):
            hb.call_red_phone("Wait for agy", target="agy")
            hb.call_red_phone("Finish email scan", target="codex", on_delivered_cb=lambda *_: done.set())
        states["codex"] = "done"
        resolve = hb.resolve_target
        fail_once = [True]

        def temporary_failure(target):
            if fail_once:
                fail_once.pop()
                raise OSError("temporary Herdr discovery failure")
            return resolve(target)

        hb.resolve_target = temporary_failure
        hb._ensure_spool_worker()
        self.assertTrue(done.wait(4))
        self.assertEqual([x[2] for x in sent], ["pane-codex"])
        states["agy"] = "done"

    def test_spool_does_not_replay_an_uncertain_delivery(self) -> None:
        states = {"claude": "blocked"}
        hb, sent, _observed = self._spool_bridge(states)
        with mock.patch.object(hb, "_ensure_spool_worker"):
            hb.call_red_phone("Review findings", target="claude")
        attempts = []

        def timeout_after_send(args, **_kwargs):
            attempts.append(args)
            return 1, "", "timeout after prompt was sent"

        hb._run_herdr = timeout_after_send
        states["claude"] = "done"
        hb._ensure_spool_worker()
        hb._spool_worker.join(timeout=5)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(hb.list_red_phone_history()[-1]["status"], "SPOOL_DELIVERY_UNCONFIRMED")

    def test_restart_restores_queued_watcher_and_never_replays_uncertain_send(self):
        states = {"codex": "blocked"}
        first, sent, _ = self._spool_bridge(states)
        with mock.patch.object(first, "_ensure_spool_worker"):
            queued = first.call_red_phone("check this decision", target="codex", on_delivered_cb=lambda *_: None)
            cid = queued["call_id"]
        second, delivered, _ = self._spool_bridge(states)
        duplicate = second.call_red_phone("check this decision", target="codex")
        self.assertEqual(duplicate["coalesced_into"], cid)
        self.assertEqual(sent, [])
        states["codex"] = "done"
        resumed = []
        second.resume_spool(lambda row, pane, call: resumed.append((pane, call)))
        second._spool_worker.join(5)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(resumed, [("pane-codex", cid)])
        second.journal.finish(cid, "UNCERTAIN")
        third, retried, _ = self._spool_bridge(states)
        third.resume_spool(lambda row, pane, call: resumed.append((pane, call)))
        self.assertEqual(len(resumed), 2)
        self.assertEqual(retried, [])
        self.assertIn(cid, third.get_spool_summary()["uncertain_call_ids"])
        third.journal.finish(cid, "CLOSED")
        self.assertFalse(third.journal.pending())

    def test_long_running_agent_keeps_queued_call_past_retry_deadline(self) -> None:
        states = {"claude": "working"}
        hb, sent, observed = self._spool_bridge(states)
        done = threading.Event()
        with mock.patch.object(hb, "_ensure_spool_worker"):
            hb.call_red_phone("Finish long task", target="claude", wait_for_reply=False,
                              on_delivered_cb=lambda *_: done.set())
        hb._spool_queue.queue[0]["deadline"] = time.monotonic() - 1
        observed["working"].clear()
        hb._ensure_spool_worker()
        self.assertTrue(observed["working"].wait(3))
        self.assertEqual(sent, [])
        states["claude"] = "done"
        self.assertTrue(done.wait(4))
        self.assertEqual(len(sent), 1)

    def test_unrelated_red_phone_reply_does_not_suppress_queued_task_reply(self) -> None:
        svc = GemmaOSService(self.cfg)
        hb = HerdrOrchestrationBridge(self.cfg)
        hb._allow_regular_file_socket_for_tests = True
        waits = [(1, "", "agent wait timeout"), (0, "{}", ""), (0, "{}", "")]
        hb._run_herdr = lambda *_args, **_kwargs: waits.pop(0)
        snapshots = [{"output": "Previous task finished."}, {
            "output": "[RED PHONE RP-QUEUED-TEST FROM ALAN] finish task\nCYBERWAVE_TASK_COMPLETE: verified deadline."
        }]
        hb.read_output = lambda *_args, **_kwargs: snapshots.pop(0)
        svc.coordinator.tool_harness.herdr_bridge = hb
        dispatch_epoch = time.time() - 1
        svc.graph.append_dialogue_turn(user_text="Unrelated agent update", reply_text="OK", channel="RED_PHONE")
        try:
            svc._spawn_agent_reply_stream_watcher(pane_id="test-pane", target="claude",
                call_id="RP-QUEUED-TEST", clean_msg="finish task", dispatch_epoch=dispatch_epoch)
            deadline = time.monotonic() + 4
            replies = []
            while time.monotonic() < deadline:
                replies = [t for t in svc.graph.list_dialogue_turns(limit=10) if t["channel"] == "AGY_TO_GEMMA"]
                if replies:
                    break
                time.sleep(0.02)
            self.assertEqual(len(replies), 1)
            self.assertIn("CYBERWAVE_TASK_COMPLETE", replies[0]["user_text"])
            self.assertEqual(waits, [], "A long task must remain watched after wait timeout")
        finally:
            svc.close()

    def test_wrapped_request_is_not_mistaken_for_its_answer(self) -> None:
        message = "Complete the Cyberwave task and return its verified requirements " * 8
        wrapped = "\n".join(message[i:i+30] for i in range(0, len(message), 30))
        raw = "[RED PHONE RP-WRAPPED FROM ALAN] " + wrapped
        extract = GemmaOSService._extract_agent_reply_after_call_id
        self.assertEqual(extract(raw, "RP-WRAPPED", message), "")
        self.assertEqual(extract(raw + "\nVerified task result.", "RP-WRAPPED", message), "Verified task result.")

    def test_attention_tuning_relevance_gate_2hop_anti_drift_and_fidelity_audit(self) -> None:
        # 1. Negative cosine no longer spikes above zero, and high recall_count zero-overlap ghost loses to topical match
        s_neg = compute_recall_score(
            is_active=True,
            salience_init=1.0,
            decay_lambda_per_hour=0.0,
            elapsed_seconds=3600.0,
            recall_count=120,
            semantic_cosine=-0.10,
            proprio_match=1.0,
            cfg=self.cfg,
        )
        s_topical = compute_recall_score(
            is_active=True,
            salience_init=0.55,
            decay_lambda_per_hour=0.004,
            elapsed_seconds=3600.0,
            recall_count=1,
            semantic_cosine=0.28,
            proprio_match=0.8,
            cfg=self.cfg,
        )
        self.assertLess(s_neg, 0.02)
        self.assertGreater(s_topical, s_neg * 5.0)

        # 2. Figurative "we need to take the blinders off" does NOT create a false-positive OPEN_LOOP
        h_fig = deterministic_signal_heuristics("we need to take the blinders off the horse before pulling the cart")
        self.assertFalse(h_fig["should_store"])
        self.assertEqual(h_fig["kind"], "EPISODE")
        h_real = deterministic_signal_heuristics("Remember to order the 1TB NVMe SSD drive tomorrow")
        self.assertTrue(h_real["should_store"])
        self.assertEqual(h_real["kind"], "OPEN_LOOP")
        self.assertEqual(classify_operator_intent("Discuss security typing from a coffee shop"), "SECURITY_AUDIT")
        self.assertEqual(classify_operator_intent("Communicate with agy in herdr"), "RED_PHONE_SYNC")

        # 3. Verify 2-hop causal spreading, VAULT_REF slot protection, Steward embedding re-index, and Stage-1/2 audit
        svc = GemmaOSService(self.cfg)
        try:
            snap = ProprioceptiveSnapshot(
                created_at_epoch=1_798_400_000.0,
                repo_root=self.test_root,
                git_branch="main",
                last_exit_code=0,
            )
            svc.graph.register_vault_pointer("host_sudo_password", "Host sudo capability")
            ghost_id = svc.graph.ingest_node(
                kind="EPISODE",
                summary="Humanoid robotics market news roundup from three days ago",
                signals=SalienceSignals(prediction_error=0.9, consequence=0.9, user_correction=0.9),
                priority="OPERATIONAL_HIGH",
                snapshot=snap,
            )
            with svc.graph._lock:
                svc.graph._conn.execute("UPDATE memory_nodes SET recall_count = 95 WHERE node_id = ?", (ghost_id,))
                svc.graph._conn.commit()

            hop2_id = svc.graph.ingest_node(
                kind="DECISION",
                summary="Mount incoming 1TB drive purely as dedicated weights and KV cache volume",
                signals=SalienceSignals(consequence=0.85, user_correction=0.8),
                snapshot=snap,
            )
            hop1_id = svc.graph.ingest_node(
                kind="DECISION",
                summary="Storage expansion bus layout on Xavier PCIe slot",
                signals=SalienceSignals(consequence=0.8),
                edges=[("DERIVED_FROM", hop2_id, 1.0, "2-hop storage decision")],
                snapshot=snap,
            )
            seed_id = svc.graph.ingest_node(
                kind="CONCEPT",
                summary=" benchmark Xavier NVMe storage latency under q8_0 prefill",
                signals=SalienceSignals(consequence=0.8),
                edges=[("CAUSED", hop1_id, 1.0, "1-hop link")],
                snapshot=snap,
            )

            frame = svc.coordinator.curate_pre_turn_frame("NVMe storage latency benchmark", use_live_steward_if_up=False)
            rec_ids = [r["node_id"] for r in frame["causal_recalls"]]
            self.assertIn(seed_id, rec_ids)
            self.assertIn(hop1_id, rec_ids)
            self.assertIn(hop2_id, rec_ids)
            # Unrelated VAULT_REF and robotics news ghost MUST NOT hijack slots!
            self.assertNotIn("VAULT_REF:host_sudo_password", rec_ids)
            self.assertNotIn(ghost_id, rec_ids)

            # Verify Steward summary refinement re-indexes embedding_f32 and writes attention_audit.jsonl
            pre_id = svc.graph.ingest_node(
                kind="OPEN_LOOP",
                summary="raw noisy user draft text",
                signals=SalienceSignals(commitment_loop=0.95),
            )
            old_emb = unpack_f32(
                svc.graph._conn.execute("SELECT embedding_f32 FROM memory_nodes WHERE node_id = ?", (pre_id,)).fetchone()[0]
            )
            svc.coordinator._post_chat_completion = lambda **_kw: {  # type: ignore[method-assign]
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "should_store": True,
                                    "kind": "OPEN_LOOP",
                                    "priority": "OPERATIONAL_HIGH",
                                    "memory_summary": "Verify Tailnet ACL isolation for coffee-shop port 8095",
                                    "commitment_loop": 0.95,
                                }
                            )
                        }
                    }
                ]
            }
            dig = svc.coordinator.digest_completed_turn(
                {"turn_id": 1, "user_text": "Remember to verify Tailnet ACL isolation for coffee-shop port 8095 tomorrow.", "reply_text": "Will do."},
                pre_ingested_node_id=pre_id,
            )
            self.assertEqual(dig["delta_action"], "REFINE_AND_REINDEX")
            self.assertTrue(dig["embedding_reindexed"])
            new_emb = unpack_f32(
                svc.graph._conn.execute("SELECT embedding_f32 FROM memory_nodes WHERE node_id = ?", (pre_id,)).fetchone()[0]
            )
            self.assertNotEqual(old_emb, new_emb)

            audit = svc.handle("attention_audit", {"query": "NVMe storage latency benchmark"})
            self.assertEqual(audit["ghost_context_count"], 0)
            self.assertGreaterEqual(audit["fidelity_score"], 0.75)
            self.assertTrue(os.path.isfile(audit["audit_log_path"]))
        finally:
            svc.close()

    def test_slash_agents_operator_relay_queues_and_restores_status_and_reply(self) -> None:
        from gemma_os.socket_bridge import UnixSocketDaemon
        import time

        fake_home = os.path.join(self.test_root, "fh_relay")
        os.makedirs(os.path.join(fake_home, ".local", "bin"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".config", "herdr"), exist_ok=True)
        hbin = os.path.join(fake_home, ".local", "bin", "herdr")
        with open(hbin, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(hbin, 0o755)
        with open(os.path.join(fake_home, ".config", "herdr", "herdr.sock"), "w", encoding="utf-8") as fh:
            fh.write("")

        hb = HerdrOrchestrationBridge(self.cfg, host_home_dir=fake_home)
        hb._allow_regular_file_socket_for_tests = True
        sent_prompts: List[str] = []
        targets = {"agy": ("w7:p5", "w7:t4"), "codex": ("w7:p1", "w7:t1"), "claude": ("w7:p7", "w7:t6")}
        states = {name: "idle" for name in targets}

        def _fake_herdr_relay(sub_args: List[str], *, timeout_sec: float = 10.0) -> Tuple[int, str, str]:
            if sub_args[:2] == ["tab", "list"]:
                return 0, json.dumps({"result": {"tabs": [{"tab_id": ids[1], "label": name} for name, ids in targets.items()]}}), ""
            if sub_args[:2] == ["agent", "list"]:
                return 0, json.dumps({"result": {"agents": [{"agent": name, "pane_id": ids[0], "tab_id": ids[1], "agent_status": states[name]} for name, ids in targets.items()]}}), ""
            if sub_args[:2] == ["agent", "prompt"]:
                sent_prompts.append(sub_args[3])
                return 0, '{"result":{"ok":true}}', ""
            if sub_args[:2] == ["agent", "wait"]:
                return 0, '{"result":{"agent":{"agent_status":"done"}}}', ""
            if sub_args[:2] == ["agent", "read"]:
                last_p = sent_prompts[-1] if sent_prompts else ""
                pane_out = f"{last_p}\nSSD verified: 44G free on sda1; git tree clean.\n────\n❯\n"
                return 0, json.dumps({"result": {"text": pane_out}}), ""
            return 0, '{"result":{}}', ""

        hb._run_herdr = _fake_herdr_relay  # type: ignore[method-assign]
        svc = GemmaOSService(self.cfg)
        svc.coordinator.tool_harness.herdr_bridge = hb
        daemon = UnixSocketDaemon(self.cfg, service=svc)
        daemon.start_in_background()
        ctrl = DashboardStateController(self.cfg)
        srv = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=ctrl)
        srv.start_in_background()
        try:
            for index, (target, ids) in enumerate(targets.items()):
                with self.subTest(target=target):
                    states[target] = "blocked" if target == "codex" else "idle"
                    req = urllib.request.Request(
                        f"{srv.url}/api/chat",
                        data=json.dumps({"message": f"/{target} check SSD free space and git tree"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(payload["ok"])
                    res = payload["result"]
                    self.assertTrue(res["is_agent_relay"])
                    self.assertEqual(res["target"], target)
                    self.assertEqual(res["pane_id"], ids[0])
                    self.assertFalse(res["answered"], "Async dispatch must not claim an agent answer")
                    if target == "codex":
                        self.assertTrue(res["queued"])
                        self.assertFalse(res["answered"])
                        self.assertEqual(len(sent_prompts), index)
                        # A page reload while blocked must recover the honest queued status.
                        with urllib.request.urlopen(f"{srv.url}/api/chat/history?limit=10", timeout=5.0) as resp:
                            history = json.load(resp)["history"]["turns"]
                        dispatch = next(t for t in history if t["turn_id"] == res["turn_id"])
                        self.assertIn("not yet delivered or answered", dispatch["reply_text"])
                    states[target] = "done"

                    deadline = time.monotonic() + 4.0
                    turns = []
                    while time.monotonic() < deadline:
                        turns = svc.handle("chat_history", {"limit": 10})["turns"]
                        if len(turns) >= (index + 1) * 2:
                            break
                        time.sleep(0.05)
                    self.assertEqual(len(sent_prompts), index + 1)
                    self.assertIn("FROM ALAN VIA GEMMA-PRIME] check SSD free space and git tree", sent_prompts[-1])
                    self.assertEqual(len(turns), (index + 1) * 2)
                    self.assertEqual(turns[-2]["channel"], "GEMMA_TO_AGY")
                    self.assertIn(f"[ALAN VIA GEMMA -> {target.upper()}", turns[-2]["user_text"])
                    self.assertEqual(turns[-1]["channel"], "AGY_TO_GEMMA")
                    self.assertIn("SSD verified: 44G free on sda1", turns[-1]["user_text"])
                    self.assertNotIn("────", turns[-1]["user_text"])

            with urllib.request.urlopen(f"{srv.url}/", timeout=5.0) as hresp:
                html = hresp.read().decode("utf-8")
            self.assertIn("prefillAgentSlash('/agy ')", html)
            self.assertIn("ALAN VIA GEMMA", html)
            self.assertIn("btnCommFilter", html)
        finally:
            for target in states:
                states[target] = "done"
            if hb._spool_worker:
                hb._spool_worker.join(timeout=10)
            srv.shutdown()
            daemon.shutdown()
            svc.close()

    def test_quoted_call_id_reply_extraction_tui_stripping_and_spooled_retry_coalescing(self) -> None:
        import time

        # 1. Quoted call_id inside the agent's answer MUST NOT truncate the reply, and TUI footer chrome is stripped
        cid = "RP-1798414999-007"
        prompt_txt = "Summarize Gmail unread status"
        raw_pane = (
            "Old scrollback line that must never leak into #chatLog\n"
            f"[RED PHONE {cid} FROM GEMMA-PRIME] {prompt_txt}\n"
            f"Confirmed for {cid}: 1 priority deadline email from Cyberwave (4 days left).\n"
            "Action node promoted to SalienceMemoryGraph.\n"
            "GPT-6 Astra max · 61% context left · ~/gemma-os\n"
            "────\n"
            "› Ask Codex to do anything\n"
        )
        extracted = HerdrOrchestrationBridge.extract_clean_agent_reply_after_call_id(raw_pane, cid, prompt_txt)
        self.assertIn(f"Confirmed for {cid}: 1 priority deadline email", extracted)
        self.assertIn("Action node promoted to SalienceMemoryGraph.", extracted)
        self.assertNotIn("Old scrollback line", extracted)
        self.assertNotIn("GPT-6 Astra max", extracted)
        self.assertNotIn("Ask Codex", extracted)

        # 2. Repeated GEMMA-PRIME red_phone calls to a working pane coalesce cleanly without 6x spam cards or TUI dumps
        fake_home = os.path.join(self.test_root, "fh_coal")
        os.makedirs(os.path.join(fake_home, ".local", "bin"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".config", "herdr"), exist_ok=True)
        hbin = os.path.join(fake_home, ".local", "bin", "herdr")
        with open(hbin, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(hbin, 0o755)
        with open(os.path.join(fake_home, ".config", "herdr", "herdr.sock"), "w", encoding="utf-8") as fh:
            fh.write("")

        hb = HerdrOrchestrationBridge(self.cfg, host_home_dir=fake_home)
        hb._allow_regular_file_socket_for_tests = True
        pane_state = {"status": "working"}
        delivered: List[str] = []

        def _fake_herdr_coal(sub_args: List[str], *, timeout_sec: float = 10.0) -> Tuple[int, str, str]:
            if sub_args[:2] == ["tab", "list"]:
                return 0, json.dumps({"result": {"tabs": [{"tab_id": "w7:t1", "label": "codex"}]}}), ""
            if sub_args[:2] == ["agent", "list"]:
                return 0, json.dumps({
                    "result": {
                        "agents": [
                            {"agent": "codex", "pane_id": "w7:p1", "tab_id": "w7:t1", "agent_status": pane_state["status"]}
                        ]
                    }
                }), ""
            if sub_args[:2] == ["agent", "read"]:
                return 0, json.dumps({"result": {"text": "RAW TUI GARBAGE SCROLLBACK LINE 1\nGPT-6 Astra max · ~/gemma-os"}}), ""
            if sub_args[:2] == ["agent", "prompt"]:
                delivered.append(sub_args[3])
                return 0, '{"result":{"ok":true}}', ""
            return 0, '{"result":{}}', ""

        hb._run_herdr = _fake_herdr_coal  # type: ignore[method-assign]
        svc = GemmaOSService(self.cfg)
        svc.coordinator.tool_harness.herdr_bridge = hb
        try:
            r1 = svc.coordinator.tool_harness.execute_tool(
                "red_phone",
                {"target": "codex", "message": "Check Gmail inbox now", "wait_for_reply": False},
            )
            r2 = svc.coordinator.tool_harness.execute_tool(
                "red_phone",
                {"target": "codex", "message": "  check gmail   inbox now ", "wait_for_reply": False},
            )
            r3 = svc.coordinator.tool_harness.execute_tool(
                "red_phone",
                {"target": "codex", "message": "Perform CyberWave Track 2 gap analysis", "wait_for_reply": False},
            )
            self.assertTrue(r1["queued"])
            self.assertTrue(r2["queued"])
            self.assertTrue(r3["queued"])
            self.assertEqual(r2.get("coalesced_into"), r1["call_id"])
            self.assertIsNone(r3.get("coalesced_into"), "Distinct GEMMA-PRIME request must never be dropped!")

            turns = svc.graph.list_dialogue_turns(limit=10)
            self.assertEqual(len(turns), 2, "Identical retry coalesces; distinct request emits its own card")
            self.assertNotIn("RAW TUI GARBAGE", turns[0]["reply_text"])
            self.assertIn("queued", turns[0]["reply_text"].lower())

            pane_state["status"] = "idle"
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and len(delivered) < 2:
                time.sleep(0.05)
            self.assertEqual(len(delivered), 2, "Both distinct queued prompts must deliver once idle")
        finally:
            pane_state["status"] = "done"
            if hb._spool_worker:
                hb._spool_worker.join(timeout=6)
            svc.close()

    def test_async_red_phone_event_trigger_wakes_gemma_to_process_reply(self) -> None:
        import time

        fake_home = os.path.join(self.test_root, "fh_evt")
        os.makedirs(os.path.join(fake_home, ".local", "bin"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".config", "herdr"), exist_ok=True)
        hbin = os.path.join(fake_home, ".local", "bin", "herdr")
        with open(hbin, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(hbin, 0o755)
        with open(os.path.join(fake_home, ".config", "herdr", "herdr.sock"), "w", encoding="utf-8") as fh:
            fh.write("")

        hb = HerdrOrchestrationBridge(self.cfg, host_home_dir=fake_home)
        hb._allow_regular_file_socket_for_tests = True
        sent_prompts: List[str] = []

        def _fake_herdr_evt(sub_args: List[str], *, timeout_sec: float = 10.0) -> Tuple[int, str, str]:
            if sub_args[:2] == ["tab", "list"]:
                return 0, json.dumps({"result": {"tabs": [{"tab_id": "w7:t1", "label": "codex"}]}}), ""
            if sub_args[:2] == ["agent", "list"]:
                return 0, json.dumps({
                    "result": {
                        "agents": [
                            {"agent": "codex", "pane_id": "w7:p1", "tab_id": "w7:t1", "agent_status": "idle"}
                        ]
                    }
                }), ""
            if sub_args[:2] == ["agent", "prompt"]:
                sent_prompts.append(sub_args[3])
                # Simulate >timeout long Codex run -> DELIVERED_AGENT_WORKING!
                return 1, "", "Timed out waiting for agent turn"
            if sub_args[:2] == ["agent", "wait"]:
                return 0, '{"result":{"agent":{"agent_status":"done"}}}', ""
            if sub_args[:2] == ["agent", "read"]:
                last_p = sent_prompts[-1] if sent_prompts else ""
                return 0, json.dumps({
                    "result": {
                        "text": (
                            f"{last_p}\n"
                            "Track 2 pillars: Bounded Tool Contracts, Stateful Task Lifecycle, Call Correlation.\n"
                            "GPT-6 Astra max · 59% context left · ~/gemma-os\n"
                        )
                    }
                }), ""
            return 0, '{"result":{}}', ""

        hb._run_herdr = _fake_herdr_evt  # type: ignore[method-assign]
        svc = GemmaOSService(self.cfg)
        svc.coordinator.tool_harness.herdr_bridge = hb
        svc.coordinator._post_chat_completion = lambda **_kw: {  # type: ignore[method-assign]
            "choices": [
                {
                    "message": {
                        "content": "Processed Codex Track 2 synthesis: locking Bounded Contracts, Lifecycle State Machine, and Call Correlation into our roadmap."
                    }
                }
            ]
        }
        try:
            rp_out = svc.coordinator.tool_harness.execute_tool(
                "red_phone",
                {"target": "codex", "message": "Analyze Track 2 orchestration pillars", "wait_for_reply": True},
            )
            self.assertTrue(rp_out["ok"])
            self.assertEqual(rp_out["delivery"], "DELIVERED_AGENT_WORKING")
            self.assertTrue(rp_out.get("completion_trigger_armed"))

            deadline = time.monotonic() + 4.0
            processed_turns = []
            while time.monotonic() < deadline:
                turns = svc.graph.list_dialogue_turns(limit=10)
                processed_turns = [t for t in turns if t["channel"] == "RED_PHONE" and "Processed Codex Track 2 synthesis" in t["reply_text"]]
                if processed_turns:
                    break
                time.sleep(0.05)

            self.assertEqual(len(processed_turns), 1)
            self.assertIn("CODEX@HERDR REPLY", processed_turns[0]["user_text"])
            self.assertIn("Bounded Tool Contracts", processed_turns[0]["user_text"])
            self.assertNotIn("GPT-6 Astra max", processed_turns[0]["user_text"])
            self.assertIn("Processed Codex Track 2 synthesis", processed_turns[0]["reply_text"])
        finally:
            svc.close()

    def test_zero_ms_outbound_purple_dispatch_before_wait_and_live_inside_action_cards(self) -> None:
        fake_home = os.path.join(self.test_root, "fh_live")
        os.makedirs(os.path.join(fake_home, ".local", "bin"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".config", "herdr"), exist_ok=True)
        hbin = os.path.join(fake_home, ".local", "bin", "herdr")
        with open(hbin, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(hbin, 0o755)
        with open(os.path.join(fake_home, ".config", "herdr", "herdr.sock"), "w", encoding="utf-8") as fh:
            fh.write("")

        hb = HerdrOrchestrationBridge(self.cfg, host_home_dir=fake_home)
        hb._allow_regular_file_socket_for_tests = True
        svc = GemmaOSService(self.cfg)
        svc.coordinator.tool_harness.herdr_bridge = hb
        turns_seen_during_wait: List[Dict[str, Any]] = []
        sent_prompts: List[str] = []

        def _fake_herdr_live(sub_args: List[str], *, timeout_sec: float = 10.0) -> Tuple[int, str, str]:
            if sub_args[:2] == ["tab", "list"]:
                return 0, json.dumps({"result": {"tabs": [{"tab_id": "w7:t1", "label": "codex"}]}}), ""
            if sub_args[:2] == ["agent", "list"]:
                return 0, json.dumps({
                    "result": {
                        "agents": [
                            {"agent": "codex", "pane_id": "w7:p1", "tab_id": "w7:t1", "agent_status": "idle"}
                        ]
                    }
                }), ""
            if sub_args[:2] == ["agent", "prompt"]:
                sent_prompts.append(sub_args[3])
                # Inspect SQLite WHILE `agent prompt --wait` is still blocked in flight!
                turns_seen_during_wait.extend(svc.graph.list_dialogue_turns(limit=10))
                return 0, '{"result":{"ok":true}}', ""
            if sub_args[:2] == ["agent", "read"]:
                last_p = sent_prompts[-1] if sent_prompts else ""
                return 0, json.dumps({"result": {"text": f"{last_p}\nInline Codex answer ready.\n────\n"}}), ""
            return 0, '{"result":{}}', ""

        hb._run_herdr = _fake_herdr_live  # type: ignore[method-assign]
        try:
            rp_res = svc.coordinator.tool_harness.execute_tool(
                "red_phone",
                {"target": "codex", "message": "Verify lease-fence invariant", "wait_for_reply": True},
                emit_to_stream=True,
            )
            self.assertTrue(rp_res["ok"])
            # 1. Purple GEMMA_TO_AGY card MUST already be in SQLite DURING `--wait` (before call_red_phone returns)!
            self.assertEqual(len(turns_seen_during_wait), 1)
            self.assertEqual(turns_seen_during_wait[0]["channel"], "GEMMA_TO_AGY")
            self.assertIn("Verify lease-fence invariant", turns_seen_during_wait[0]["user_text"])

            # 2. Inline reply appends clean AGY_TO_GEMMA emerald card right after!
            after_turns = svc.graph.list_dialogue_turns(limit=10)
            self.assertEqual(len(after_turns), 2)
            self.assertEqual(after_turns[1]["channel"], "AGY_TO_GEMMA")
            self.assertIn("Inline Codex answer ready.", after_turns[1]["user_text"])

            # 3. Inside actions (herdr_read, task_create) emit live action cards when emit_to_stream=True!
            svc.coordinator.tool_harness.execute_tool(
                "herdr_read", {"target": "codex", "lines": 20}, emit_to_stream=True
            )
            svc.coordinator.tool_harness.execute_tool(
                "task_create", {"title": "Implement lease-fence check"}, emit_to_stream=True
            )
            all_turns = svc.graph.list_dialogue_turns(limit=10)
            self.assertEqual(len(all_turns), 4)
            self.assertIn("GEMMA ACTION • HERDR_READ", all_turns[2]["user_text"])
            self.assertIn("GEMMA ACTION • SPINE TASK CREATED", all_turns[3]["user_text"])
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
