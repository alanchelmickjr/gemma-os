"""Regression tests for full-repository code review hardening fixes."""

import dataclasses
import os
import shutil
import unittest
from typing import Any, Dict

from gemma_os.chat_session import ConversationalSession
from gemma_os.config import GemmaOSConfig
from gemma_os.coordinator import (
    append_pipeline_tts_stage,
    build_pipeline_waterfall,
    pop_streamable_speech_clause,
    strip_leading_envelope_echo,
)
from gemma_os.duplex_audio import (
    _KOKORO_VOICES,
    _atomic_write_json,
    _read_json_if_exists,
    _update_control_json_locked,
    should_extend_wake_window_after_tts,
    split_sentences_for_streaming,
)
from gemma_os.gates import ArchitectReadOnlyGate, GateViolationError, WriteLease
from gemma_os.memory_graph import SalienceMemoryGraph
from gemma_os.orchestrator import LongTermConsolidationWorker, _ActivityTrackingService
from gemma_os.ram_context import FreeRamContextManager
from gemma_os.salience import SalienceSignals
from gemma_os.socket_bridge import BridgeClient, GemmaOSService, UnixSocketDaemon
from gemma_os.wakeword import (
    apply_thread_or_process_affinity,
    compute_background_yield_cores,
    compute_non_safety_stt_cores,
    is_voice_precedence_active,
    list_online_host_cpus,
)


class CodeReviewHardeningTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_review_test_{os.getpid()}_{id(self)}")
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
            memory_graph_db_path=os.path.join(data_dir, "rev_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(data_dir, "consolidation_jsonl"),
            socket_path=os.path.join(data_dir, "gos.sock"),
            sandbox_home_dir=os.path.join(data_dir, "sb_home"),
            sandbox_tmp_dir=os.path.join(self.test_root, "tmp", "sb_tmp"),
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)

    def test_critical_locked_and_vault_nodes_survive_consolidation_and_conversational_no(self) -> None:
        client = BridgeClient(self.cfg)
        # 1. Seal vault secret & create CRITICAL_LOCKED posterity memory
        client.call("vault_set", {"key_name": "sudo_pw", "secret_value": "TopSecret!99", "description": "Host sudo"})
        crit_res = client.call(
            "store_memory",
            {
                "kind": "CONCEPT",
                "priority": "CRITICAL_LOCKED",
                "summary": "Posterity reflection: The Data I Did Not Collect",
            },
        )
        crit_id = crit_res["node_id"]

        # Register 7 rules (> old cap of 5) and verify list_active_rules returns all 7
        for i in range(1, 8):
            client.call("add_rule", {"rule_id": f"R-TEST-{i:02d}", "summary": f"Rule number {i}"})
        st = client.call("status")
        self.assertGreaterEqual(len(st["active_rules"]), 7)

        # Direct supersede_belief on CRITICAL_LOCKED or VAULT_REF must be blocked by GateViolationError
        with self.assertRaises(Exception):
            client.call(
                "supersede_belief",
                {"old_node_id": crit_id, "new_summary": "accidental overwrite", "rationale": "test"},
            )
        with self.assertRaises(Exception):
            client.call(
                "supersede_belief",
                {
                    "old_node_id": "VAULT_REF:sudo_pw",
                    "new_summary": "accidental overwrite",
                    "rationale": "test",
                },
            )

        # 2. ConversationalSession: Turn 1 recalls CRITICAL_LOCKED memory; Turn 2 starts with "No, ..."
        # Must store a new CORRECTION without retiring CRITICAL_LOCKED or VAULT_REF!
        def stub_reply(prompt: str, _frame: Dict[str, Any]) -> str:
            return f"Ack: {prompt[:40]}"

        sess = ConversationalSession(self.cfg, client=client, reply_fn=stub_reply)
        sess.process_turn("Tell me about The Data I Did Not Collect")
        self.assertIn(crit_id, sess.last_recalled_node_ids)

        turn2 = sess.process_turn("No, let's check the audio logs instead")
        self.assertTrue(turn2["trained_realtime"])
        self.assertIsNone(turn2["superseded_node_id"])
        self.assertIsNotNone(turn2["correction_node_id"])

        # Verify CRITICAL_LOCKED memory is still ACTIVE after consolidation!
        client.call("consolidate", {"export_jsonl": False})
        rec = client.call("recall", {"query": "The Data I Did Not Collect"})["recalls"]
        rec_ids = [r["node_id"] for r in rec]
        self.assertIn(crit_id, rec_ids)

    def test_write_lease_allows_dotenv_example_while_blocking_dotenv_and_tmp(self) -> None:
        repo_dir = os.path.join(self.test_root, "gemma-os")
        os.makedirs(repo_dir, exist_ok=True)
        gate = ArchitectReadOnlyGate(self.cfg)
        lease = WriteLease(
            lease_id="lease_env_check",
            repo_root=repo_dir,
            allowed_paths=[".env.example", "src/"],
            forbidden_paths=[".env", "/tmp"],
            granted=True,
        )
        # .env.example must be permitted even though .env is forbidden
        gate.assert_mutation_allowed(".env.example", lease=lease)
        with self.assertRaises(GateViolationError):
            gate.assert_mutation_allowed(".env", lease=lease)
        with self.assertRaises(GateViolationError):
            gate.assert_mutation_allowed("/tmp/leak.txt", lease=lease)

    def test_stop_sleep_interruption_and_standby_speak_aloud_do_not_reopen_mic(self) -> None:
        # 1. Interrupted TTS (e.g. STOP / SLEEP button clicked mid-sentence) MUST NOT re-open wake window
        self.assertFalse(
            should_extend_wake_window_after_tts(
                interrupted=True,
                closing_to_standby=False,
                wakeword_enabled=True,
                reengage_after_tts=True,
            )
        )
        # 2. Text-chat speak_aloud while voice was asleep in WAKE_STANDBY (reengage_after_tts=False) stays asleep
        self.assertFalse(
            should_extend_wake_window_after_tts(
                interrupted=False,
                closing_to_standby=False,
                wakeword_enabled=True,
                reengage_after_tts=False,
            )
        )
        # 3. Normal uninterrupted voice reply extends conversation window
        self.assertTrue(
            should_extend_wake_window_after_tts(
                interrupted=False,
                closing_to_standby=False,
                wakeword_enabled=True,
                reengage_after_tts=True,
            )
        )

        # 4. Cross-process flock control helper preserves sequence increments cleanly
        ctrl_path = os.path.join(self.cfg.data_dir, "voice_control.json")
        _update_control_json_locked(ctrl_path, lambda c: c.update({"shush_seq": 1, "speak_seq": 2}))
        _update_control_json_locked(
            ctrl_path, lambda c: c.update({"sleep_seq": int(c.get("sleep_seq", 0)) + 1})
        )
        loaded = _read_json_if_exists(ctrl_path)
        self.assertEqual(loaded["shush_seq"], 1)
        self.assertEqual(loaded["speak_seq"], 2)
        self.assertEqual(loaded["sleep_seq"], 1)

    def test_wakeword_and_stt_precedence_over_non_safety_cores_when_voice_on(self) -> None:
        # 1. Even if voice_stt_precedence_cores includes 0-7, safety cores (0,1) MUST be excluded!
        over_broad = dataclasses.replace(
            self.cfg,
            safety_reserved_cpu_cores="0,1",
            voice_stt_precedence_cores="0-7",
            voice_asr_cpu_cores="4,5",
        )
        stt_cores = compute_non_safety_stt_cores(over_broad)
        self.assertNotIn(0, stt_cores)
        self.assertNotIn(1, stt_cores)

        # 2. Background yield cores exclude BOTH safety cores (0,1) AND wakeword L2 cores (4,5)
        online = list_online_host_cpus()
        if len(online) >= 8:
            self.assertEqual(stt_cores, [2, 3, 4, 5, 6, 7])
            self.assertEqual(compute_background_yield_cores(over_broad), [2, 3, 6, 7])

        # 3. Verify apply_thread_or_process_affinity can expand from {4,5} -> {2,3,4,5,6,7} without narrowing trap
        if hasattr(os, "sched_getaffinity") and len(online) >= 8:
            orig = set(os.sched_getaffinity(0))
            try:
                self.assertEqual(apply_thread_or_process_affinity("4,5"), [4, 5])
                self.assertEqual(apply_thread_or_process_affinity("2,3,4,5,6,7"), [2, 3, 4, 5, 6, 7])
            finally:
                os.sched_setaffinity(0, orig)

        # 4. Verify LongTermConsolidationWorker defers background consolidation when Voice is actively LISTENING
        os.makedirs(self.cfg.data_dir, exist_ok=True)
        with open(os.path.join(self.cfg.data_dir, "voice_daemon.pid"), "w", encoding="utf-8") as pfh:
            pfh.write(f"{os.getpid()}\n")
        _atomic_write_json(
            os.path.join(self.cfg.data_dir, "voice_control.json"),
            {"voice_enabled": True, "muted": False},
        )
        _atomic_write_json(
            os.path.join(self.cfg.data_dir, "voice_state.json"),
            {"phase": "LISTENING", "muted": False},
        )
        active, phase = is_voice_precedence_active(self.cfg)
        self.assertTrue(active)
        self.assertEqual(phase, "LISTENING")

        svc = _ActivityTrackingService(self.cfg)
        try:
            svc.last_activity_monotonic -= 999.0
            worker = LongTermConsolidationWorker(self.cfg, svc)
            self.assertIsNone(worker.maybe_consolidate(force=False))

            # Once Voice returns to WAKE_STANDBY, idle consolidation is allowed again
            _atomic_write_json(
                os.path.join(self.cfg.data_dir, "voice_state.json"),
                {"phase": "WAKE_STANDBY", "muted": False},
            )
            self.assertIsNotNone(worker.maybe_consolidate(force=False))
        finally:
            svc.close()

    def test_female_kokoro_voice_ids_and_end_to_end_pipeline_waterfall_timings(self) -> None:
        # 1. Default voice is female af_heart (sid=3) and bf_emma maps to female sid=20 (never male sid=18!)
        self.assertEqual(self.cfg.tts_voice_name, "af_heart")
        self.assertEqual(_KOKORO_VOICES["af_heart"], 3)
        self.assertEqual(_KOKORO_VOICES["bf_emma"], 20)
        self.assertNotIn(18, _KOKORO_VOICES.values())

        # 2. Verify chronological voice-to-voice pipeline waterfall stages & SQLite persistence
        pt = build_pipeline_waterfall(
            channel="VOICE",
            memory_frame_ms=4.5,
            llm_prefill_ms=1420.0,
            llm_decode_ms=1610.0,
            tool_exec_ms=0.0,
            upstream_timings={
                "speech_audio_ms": 1800.0,
                "vad_endpoint_ms": 700.0,
                "wakeword_ms": 12.0,
                "stt_decode_ms": 530.0,
            },
        )
        self.assertEqual(len(pt["stages"]), 7)
        pt_full = append_pipeline_tts_stage(pt, 320.0)
        self.assertEqual(len(pt_full["stages"]), 8)
        self.assertEqual(pt_full["stages"][0]["id"], "speech_audio")
        self.assertEqual(pt_full["stages"][-1]["id"], "tts_first_out")
        self.assertAlmostEqual(pt_full["total_span_ms"], 6396.5, places=1)
        self.assertAlmostEqual(pt_full["response_after_speech_ms"], 4596.5, places=1)

        # Verify SQLite persistence and chat_update_timings roundtrip
        client = BridgeClient(self.cfg)
        sess = ConversationalSession(
            self.cfg,
            client=client,
            reply_fn=lambda _p, _f: "Four.",
        )
        t_res = sess.process_turn(
            "What is two plus two?",
            channel="VOICE",
            upstream_timings={
                "speech_audio_ms": 1200.0,
                "vad_endpoint_ms": 700.0,
                "wakeword_ms": 10.0,
                "stt_decode_ms": 480.0,
            },
        )
        self.assertIsNotNone(t_res["pipeline_timings"])
        tid = int(t_res["turn_id"])
        updated = append_pipeline_tts_stage(t_res["pipeline_timings"], 290.0)
        client.call("chat_update_timings", {"turn_id": tid, "pipeline_timings": updated})
        hist = client.call("chat_history", {"limit": 5})["turns"]
        self.assertEqual(hist[-1]["pipeline_timings"]["stages"][-1]["id"], "tts_first_out")
        self.assertAlmostEqual(hist[-1]["pipeline_timings"]["stages"][-1]["duration_ms"], 290.0, places=1)

    def test_kv_prefix_invariance_clause_streaming_and_orchestrator_diagnostics(self) -> None:
        # 1. Static KV prefix must stay 100% byte-for-byte identical across arbitrary user questions
        graph = SalienceMemoryGraph(self.cfg)
        try:
            tight_cfg = dataclasses.replace(self.cfg, ram_context_min_prompt_tokens=900, ram_context_max_prompt_tokens=1400)
            mgr = FreeRamContextManager(tight_cfg, graph, ram_probe_fn=lambda: (65536, 9000))
            base_t = 1_798_300_000.0
            for idx in range(14):
                tr = graph.append_dialogue_turn(
                    user_text=f"Important architecture decision #{idx} about topic_{idx} and module_{idx}",
                    reply_text=f"Locked architectural decision #{idx} into persistent memory.",
                    channel="VOICE",
                    salience_score=0.88 - (0.01 * (idx % 4)),
                    pinned_high_value=True,
                    now_epoch=base_t + idx * 90.0,
                )
                mgr.record_turn(tr)

            ctx_a = mgr.compose_temporal_context("Tell me about topic_1 and module_1", now_epoch=base_t + 3600.0)
            ctx_b = mgr.compose_temporal_context("Completely different question about weather", now_epoch=base_t + 3900.0)
            self.assertTrue(ctx_a["static_prefix_block"])
            self.assertEqual(ctx_a["static_prefix_block"], ctx_b["static_prefix_block"])
        finally:
            graph.close()

        # 2. Sub-sentence lead-in clause chunking breaks long colon/comma openers into a fast first chunk
        long_opener = (
            "The standout story today is a significant geopolitical development: "
            "the Taiwan Defense Ministry is actively studying AI Fusion to accelerate early warning systems."
        )
        chunks = split_sentences_for_streaming(long_opener, fast_first_clause=True)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].endswith(":"))
        self.assertLess(len(chunks[0]), 80)

        c0, rem = pop_streamable_speech_clause(long_opener, first_clause=True)
        self.assertIsNotNone(c0)
        self.assertTrue(str(c0).endswith(":"))
        self.assertIn("Taiwan Defense Ministry", rem)

        # 3. Live UNIX socket streaming + parallel overlapping Gantt TTS stage + orchestrator_diagnostics
        svc = GemmaOSService(self.cfg)
        svc.coordinator._post_chat_completion = lambda **_kw: {  # type: ignore[method-assign]
            "choices": [{"message": {"content": "Copy that, Alan: streaming pipeline online."}}],
            "usage": {"prompt_tokens": 3200, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 2960}},
            "timings": {"cache_n": 2960, "prompt_n": 240, "prompt_ms": 1350.0, "predicted_n": 9, "predicted_ms": 820.0},
        }
        daemon = UnixSocketDaemon(self.cfg, service=svc)
        daemon.start_in_background()
        try:
            client = BridgeClient(self.cfg, allow_direct_fallback=False)
            streamed: list = []
            res = client.call(
                "consult_architect",
                {"question": "Latency check", "channel": "VOICE", "async_steward_digest": False},
                on_stream_chunk=lambda c: streamed.append(c),
            )
            self.assertEqual(len(streamed), 1)
            self.assertIn("Copy that", streamed[0])
            self.assertGreaterEqual(res["kv_hit_ratio"], 0.90)

            overlapped = append_pipeline_tts_stage(res["pipeline_timings"], 850.0, tts_start_ms=1900.0)
            self.assertAlmostEqual(overlapped["speak_to_audio_ms"], 2750.0, places=1)

            diag = client.call("orchestrator_diagnostics")
            self.assertGreaterEqual(len(diag["executive_recent"]), 1)
            self.assertEqual(diag["executive_recent"][-1]["cached_tokens"], 2960)
            self.assertEqual(
                strip_leading_envelope_echo("[CHANNEL=VOICE]\nLoud and clear."),
                "Loud and clear.",
            )
        finally:
            daemon.shutdown()


if __name__ == "__main__":
    unittest.main()
