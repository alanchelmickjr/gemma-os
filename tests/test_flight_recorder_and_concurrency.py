"""Tests for cross-process flight recorder, byte-stable KV epochs, deferred Steward FIFO, and stream barge-in abort.

All temporary SQLite WAL files, UNIX sockets, and telemetry JSONL logs live strictly
under GEMMA_OS_TMP_DIR on the verified external SSD.
"""

import dataclasses
import json
import os
import shutil
import threading
import time
import unittest
from typing import Any, Dict, List

from gemma_os.config import GemmaOSConfig
from gemma_os.coordinator import StreamAbortedByClientError
from gemma_os.flight_recorder import ProcessFlightRecorder, analyze_recent_telemetry
from gemma_os.gates import GateViolationError
from gemma_os.memory_graph import SalienceMemoryGraph
from gemma_os.ram_context import FreeRamContextManager
from gemma_os.sandbox import GemmaBubblewrapSandbox, GemmaToolHarness, HerdrOrchestrationBridge
from gemma_os.socket_bridge import BridgeClient, GemmaOSService, UnixSocketDaemon


class FlightRecorderAndConcurrencyTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_flight_test_{os.getpid()}_{id(self)}")
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)
        os.makedirs(self.test_root, exist_ok=True)
        data_dir = os.path.join(self.test_root, "data")
        log_dir = os.path.join(self.test_root, "logs")
        tmp_dir = os.path.join(self.test_root, "tmp")
        self.cfg = dataclasses.replace(
            base_cfg,
            storage_root=self.test_root,
            data_dir=data_dir,
            log_dir=log_dir,
            tmp_dir=tmp_dir,
            memory_graph_db_path=os.path.join(data_dir, "flight_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(data_dir, "lora_jsonl"),
            socket_path=os.path.join(data_dir, "gos_flight.sock"),
            sandbox_home_dir=os.path.join(data_dir, "gemma_sandbox_home"),
            sandbox_tmp_dir=os.path.join(tmp_dir, "gemma_sandbox_tmp"),
        )
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(tmp_dir, exist_ok=True)

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)

    def test_flight_recorder_ssd_gate_and_overlap_anomaly_detection(self) -> None:
        bad_cfg = dataclasses.replace(self.cfg, log_dir="/tmp/forbidden_gemma_logs")
        with self.assertRaises(GateViolationError):
            ProcessFlightRecorder(bad_cfg, proc_name="bad")

        rec = ProcessFlightRecorder(self.cfg, proc_name="test_proc")
        now = time.time()
        # Simulate Steward overlapping Parakeet STT + high RTF + GPU lock contention + guarded stale callback
        rec.emit(
            "COORD.STEWARD",
            "steward_gpu_eval",
            turn_id=59,
            start_epoch=now - 10.0,
            end_epoch=now - 2.0,
            duration_ms=8000.0,
        )
        rec.emit(
            "VOICE.EARS",
            "stt_decode",
            turn_id=60,
            start_epoch=now - 6.0,
            end_epoch=now - 1.0,
            duration_ms=5000.0,
            meta={"speech_audio_ms": 4000.0, "rtf": 1.25},
        )
        rec.emit(
            "COORD.EXECUTIVE",
            "executive_llm_step",
            turn_id=60,
            start_epoch=now - 1.0,
            end_epoch=now,
            duration_ms=1000.0,
            meta={
                "gpu_lock_wait_ms": 1830.0,
                "contended_with_phase": "PHASE_STEWARD_DIGEST",
                "cached_tokens": 5100,
                "eval_prompt_tokens": 200,
                "kv_hit_ratio": 0.962,
                "prefill_ms": 1400.0,
                "tokens_per_sec": 11.8,
            },
        )
        rec.emit("VOICE.DUPLEX", "stale_callback_guarded", meta={"expected_gen": 1, "current_gen": 2})

        report = analyze_recent_telemetry(self.cfg, window_seconds=120.0)
        self.assertEqual(report["events_analyzed"], 4)
        kinds = {a["kind"] for a in report["anomalies"]}
        self.assertIn("OVERLAP_STEWARD_VS_STT", kinds)
        self.assertIn("ANOMALY_STT_RTF_HIGH", kinds)
        self.assertIn("OVERLAP_GPU_LOCK_CONTENTION", kinds)
        self.assertIn("RACE_STALE_CALLBACK_GUARDED", kinds)

    def test_epoch_anchored_kv_prefix_stays_100_percent_append_only_across_turns(self) -> None:
        graph = SalienceMemoryGraph(self.cfg)
        try:
            mgr = FreeRamContextManager(self.cfg, graph, ram_probe_fn=lambda: (65536, 32768))
            t0 = 1_798_330_000.0
            # Seed 12 prior turns so verbatim history already exceeds epoch_seed_budget
            for idx in range(12):
                rec = graph.append_dialogue_turn(
                    user_text=f"Prior engineering discussion #{idx} on acoustic sensor arrays and mesh routing.",
                    reply_text=f"Analysis #{idx}: multi-modal micro-Doppler fusion improves perimeter SNR by 9 dB.",
                    channel="VOICE",
                    salience_score=0.55 if (idx % 3 == 0) else 0.25,
                    pinned_high_value=(idx % 3 == 0),
                    now_epoch=t0 + idx * 30.0,
                )
                mgr.record_turn(rec)

            # Simulate 7 live back-to-back voice turns: static_prefix_block MUST purely append byte-for-byte!
            prev_prefix = ""
            for live_idx in range(7):
                now_t = t0 + 500.0 + live_idx * 18.0
                ctx = mgr.compose_temporal_context(f"Live follow-up #{live_idx}", now_epoch=now_t)
                cur_prefix = ctx["static_prefix_block"]
                if prev_prefix:
                    self.assertTrue(
                        cur_prefix.startswith(prev_prefix),
                        f"KV prefix mutated earlier bytes on live turn #{live_idx}!",
                    )
                    self.assertFalse(ctx["kv_epoch_rolled"])
                prev_prefix = cur_prefix

                new_turn = graph.append_dialogue_turn(
                    user_text=f"Live follow-up #{live_idx}",
                    reply_text=f"Spoken reply #{live_idx} streamed cleanly without prefix shift.",
                    channel="VOICE",
                    salience_score=0.25,
                    pinned_high_value=False,
                    now_epoch=now_t,
                )
                mgr.record_turn(new_turn)

            # During an idle pause, rolling the KV epoch refreshes and compacts cleanly
            self.assertTrue(mgr.maybe_roll_kv_epoch_on_idle(force=True))
            rolled_ctx = mgr.compose_temporal_context("After quiet pause", now_epoch=t0 + 900.0)
            self.assertTrue(rolled_ctx["kv_epoch_rolled"])
        finally:
            graph.close()

    def test_deferred_steward_fifo_yields_during_active_voice_and_drains_in_order(self) -> None:
        cfg_fast = dataclasses.replace(self.cfg, steward_quiet_gap_seconds=0.35)
        voice_pid_path = os.path.join(cfg_fast.data_dir, "voice_daemon.pid")
        voice_state_path = os.path.join(cfg_fast.data_dir, "voice_state.json")
        with open(voice_pid_path, "w", encoding="utf-8") as pfh:
            pfh.write(f"{os.getpid()}\n")
        with open(voice_state_path, "w", encoding="utf-8") as sfh:
            json.dump({"pid": os.getpid(), "phase": "SPEAKING", "muted": False, "updated_at_epoch": time.time()}, sfh)

        svc = GemmaOSService(cfg_fast)
        digested_order: List[int] = []

        def _fake_post(**kwargs: Any) -> Dict[str, Any]:
            if kwargs.get("port") == cfg_fast.steward_port:
                blob = kwargs["messages"][-1]["content"]
                for tid_cand in (1, 2, 3):
                    if f"Voice turn #{tid_cand}" in blob:
                        digested_order.append(tid_cand)
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"should_store": True, "kind": "EPISODE", "memory_summary": "Digested cleanly"}
                                )
                            }
                        }
                    ]
                }
            return {
                "choices": [{"message": {"content": "Crisp reply."}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 4},
            }

        svc.coordinator._post_chat_completion = _fake_post  # type: ignore[method-assign]
        try:
            for idx in (1, 2, 3):
                svc.coordinator.run_executive_turn(
                    f"Voice turn #{idx}",
                    channel="VOICE",
                    enable_sandbox_tools=False,
                    async_steward_digest=True,
                )

            # While Voice is SPEAKING, Steward MUST NOT touch CUDA0!
            time.sleep(0.20)
            self.assertEqual(digested_order, [])
            self.assertEqual(svc.coordinator.get_diagnostics_snapshot()["steward_queue_depth"], 3)

            # Transition Voice to WAKE_STANDBY -> Steward drains [1, 2, 3] in strict FIFO order!
            with open(voice_state_path, "w", encoding="utf-8") as sfh:
                json.dump({"pid": os.getpid(), "phase": "WAKE_STANDBY", "muted": False, "updated_at_epoch": time.time()}, sfh)

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and len(digested_order) < 3:
                time.sleep(0.05)
            self.assertEqual(digested_order, [1, 2, 3])
        finally:
            svc.close()

    def test_mid_stream_barge_in_cancels_socket_rpc_and_propagates_abort(self) -> None:
        svc = GemmaOSService(self.cfg)
        aborted_seen = threading.Event()
        first_chunk_rx = threading.Event()

        def _slow_stream_turn(
            user_message: str,
            *,
            on_text_chunk: Any = None,
            should_abort: Any = None,
            **_kwargs: Any,
        ) -> Dict[str, Any]:
            if on_text_chunk is not None:
                on_text_chunk("First spoken clause.")
            for _ in range(80):
                if should_abort is not None and should_abort():
                    aborted_seen.set()
                    break
                time.sleep(0.02)
            return {"content": "First spoken clause.", "turn_id": 1}

        svc.coordinator.run_executive_turn = _slow_stream_turn  # type: ignore[method-assign]
        daemon = UnixSocketDaemon(self.cfg, service=svc)
        daemon.start_in_background()
        try:
            client = BridgeClient(self.cfg, allow_direct_fallback=False)
            cancel_ev = threading.Event()
            received: List[str] = []

            def _on_chunk(txt: str) -> None:
                received.append(txt)
                first_chunk_rx.set()

            err_box: List[BaseException] = []

            def _caller() -> None:
                try:
                    client.call(
                        "consult_architect",
                        {"question": "Stream test", "channel": "VOICE"},
                        on_stream_chunk=_on_chunk,
                        cancel_event=cancel_ev,
                    )
                except BaseException as exc:
                    err_box.append(exc)

            th = threading.Thread(target=_caller, daemon=True)
            th.start()
            self.assertTrue(first_chunk_rx.wait(timeout=2.0))
            t_cancel = time.monotonic()
            cancel_ev.set()
            th.join(timeout=1.5)
            cancel_latency_ms = (time.monotonic() - t_cancel) * 1000.0

            self.assertFalse(th.is_alive())
            self.assertLess(cancel_latency_ms, 250.0)
            self.assertEqual(len(err_box), 1)
            self.assertIsInstance(err_box[0], StreamAbortedByClientError)
            self.assertTrue(aborted_seen.wait(timeout=1.0), "Server should detect client socket EOF immediately")
        finally:
            daemon.shutdown()

    def test_bwrap_capability_drop_and_herdr_pm_bridge_isolation(self) -> None:
        fake_home = os.path.join(self.test_root, "herdr_fake_home")
        os.makedirs(os.path.join(fake_home, ".ssh"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".gemini"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".local", "bin"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, ".config", "herdr"), exist_ok=True)
        with open(os.path.join(fake_home, ".ssh", "id_rsa"), "w", encoding="utf-8") as fh:
            fh.write("SECRET_SSH")
        with open(os.path.join(fake_home, ".gemini", "token"), "w", encoding="utf-8") as fh:
            fh.write("SECRET_GEMINI")
        with open(os.path.join(fake_home, ".config", "herdr", "config.toml"), "w", encoding="utf-8") as fh:
            fh.write("# synthetic herdr config\n")
        with open(os.path.join(fake_home, ".config", "herdr", "herdr.sock"), "w", encoding="utf-8") as fh:
            fh.write("")

        fake_herdr = os.path.join(fake_home, ".local", "bin", "herdr")
        with open(fake_herdr, "w", encoding="utf-8") as fh:
            fh.write(
                "#!/bin/sh\n"
                'if [ "$1" = "status" ]; then echo "version: 0.9.5"; exit 0; fi\n'
                'if [ "$1" = "tab" ] && [ "$2" = "list" ]; then\n'
                '  echo \'{"result":{"tabs":[{"tab_id":"w7:t4","label":"agy"},{"tab_id":"w7:t1","label":"codex"}]}}\'\n'
                "  exit 0\n"
                "fi\n"
                'if [ "$1" = "agent" ] && [ "$2" = "list" ]; then\n'
                '  echo \'{"result":{"agents":[{"agent":"agy","agent_status":"working","focused":true,"pane_id":"w7:p5","tab_id":"w7:t4"},{"agent":"codex","agent_status":"idle","focused":false,"pane_id":"w7:p1","tab_id":"w7:t1"}]}}\'\n'
                "  exit 0\n"
                "fi\n"
                'if [ "$1" = "workspace" ] && [ "$2" = "list" ]; then echo \'{"result":{"workspaces":[{"workspace_id":"w7"}]}}\'; exit 0; fi\n'
                'if [ "$1" = "pane" ] && [ "$2" = "list" ]; then echo \'{"result":{"panes":[{"pane_id":"w7:p5","tab_id":"w7:t4"}]}}\'; exit 0; fi\n'
                'if [ "$1" = "agent" ] && [ "$2" = "read" ]; then echo \'{"result":{"text":"All 57 tests passed"}}\'; exit 0; fi\n'
                'if [ "$1" = "agent" ] && [ "$2" = "prompt" ]; then echo \'{"result":{"ok":true}}\'; exit 0; fi\n'
                "exit 0\n"
            )
        os.chmod(fake_herdr, 0o755)

        sb = GemmaBubblewrapSandbox(self.cfg, host_home_dir=fake_home)
        res = sb.exec_command(
            f"herdr status client && test ! -e {os.path.join(fake_home, '.ssh')} && "
            f"test ! -e {os.path.join(fake_home, '.gemini')} && echo DOTS_ISOLATED"
        )
        self.assertTrue(res["ok"], f"bwrap herdr bridge failed: {res}")
        self.assertIn("version: 0.9.5", res["stdout"])
        self.assertIn("DOTS_ISOLATED", res["stdout"])

        bridge = HerdrOrchestrationBridge(self.cfg, host_home_dir=fake_home)
        bridge._allow_regular_file_socket_for_tests = True
        harness = GemmaToolHarness(self.cfg, sandbox=sb, herdr_bridge=bridge)
        st = harness.execute_tool("herdr_status", {})
        self.assertTrue(st["ok"])
        self.assertEqual(len(st["agents"]), 2)

        # Resolve 'agy' -> 'w7:p5' and read unwrapped terminal output
        rd = harness.execute_tool("herdr_read", {"target": "agy", "lines": 50})
        self.assertTrue(rd["ok"])
        self.assertEqual(rd["pane_id"], "w7:p5")
        self.assertIn("All 57 tests passed", rd["output"])

        # Busy 'working' agent ('agy' on w7:p5) returns busy_working=True cleanly instead of colliding
        pr_busy = harness.execute_tool("herdr_prompt", {"target": "agy", "prompt": "Next task"})
        self.assertFalse(pr_busy["ok"])
        self.assertTrue(pr_busy.get("busy_working"))

        # Idle agent ('codex' on w7:p1) accepts direct prompt dispatch
        pr_idle = harness.execute_tool("herdr_prompt", {"target": "codex", "prompt": "Review diff"})
        self.assertTrue(pr_idle["ok"])
        self.assertEqual(pr_idle["pane_id"], "w7:p1")

        # Destructive `herdr server stop` is deterministically blocked
        with self.assertRaises(GateViolationError):
            bridge._run_herdr(["server", "stop"])


if __name__ == "__main__":
    unittest.main()
