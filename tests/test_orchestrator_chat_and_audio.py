"""Tests for MasterOrchestrator, ConversationalSession real-time corrections, and PowerConf Duplex Audio.

All temporary SQLite WAL files, UNIX sockets, and LoRA manifests execute strictly
under GEMMA_OS_TMP_DIR on the verified SSD.
"""

import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from typing import Dict, List, Tuple

from gemma_os.chat_session import ConversationalSession, is_conversational_correction
from gemma_os.config import GemmaOSConfig
from gemma_os.duplex_audio import (
    discover_alsa_card_by_name,
    ensure_powerconf_pulseaudio_endpoints,
    split_sentences_for_streaming,
)
from gemma_os.orchestrator import MasterOrchestrator, inspect_orchestrator_status
from gemma_os.socket_bridge import BridgeClient


class OrchestratorChatAndDuplexAudioTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_sys_test_{os.getpid()}")
        os.makedirs(self.test_root, exist_ok=True)
        self.cfg = dataclasses.replace(
            base_cfg,
            data_dir=self.test_root,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(self.test_root, "sys_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(self.test_root, "lora_jsonl"),
            socket_path=os.path.join(self.test_root, "gos_sys.sock"),
            lora_crystallize_threshold=2,
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)

    def test_master_orchestrator_lifecycle_and_consolidation_lora_manifest(self) -> None:
        orch = MasterOrchestrator(self.cfg, spawn_models=False)
        orch.start()
        client = BridgeClient(self.cfg)
        try:
            ps_info = inspect_orchestrator_status(self.cfg)
            self.assertTrue(ps_info["running"])
            self.assertTrue(ps_info["socket_exists"])

            # Store two locked high-salience corrections to hit lora_crystallize_threshold=2
            for idx in range(2):
                res = client.call(
                    "store_memory",
                    {
                        "kind": "CORRECTION",
                        "summary": f"Critical Volta FP16 rule verification #{idx}",
                        "prediction_error": 1.0,
                        "consequence": 1.0,
                        "user_correction": 1.0,
                        "commitment_loop": 1.0,
                        "rule_touch": 1.0,
                    },
                )
                self.assertEqual(res["_transport"], "unix_socket")

            summary = orch.consolidator.maybe_consolidate(force=True)
            self.assertIsNotNone(summary)
            assert summary is not None
            self.assertEqual(summary["exported_lora_records"], 2)
            self.assertIsNotNone(summary["lora_manifest"])
            self.assertTrue(os.path.isfile(summary["lora_manifest"]))
            with open(summary["lora_manifest"], "r", encoding="utf-8") as mfh:
                manifest = json.load(mfh)
            self.assertEqual(manifest["lesson_count"], 2)
            self.assertEqual(manifest["precision_rule"], "FP16_ONLY_ON_VOLTA_SM72")
        finally:
            orch.shutdown()

        ps_after = inspect_orchestrator_status(self.cfg)
        self.assertFalse(ps_after["running"])
        self.assertFalse(ps_after["socket_exists"])

    def test_conversational_session_zero_flag_realtime_correction_and_supersede(self) -> None:
        self.assertTrue(is_conversational_correction("No, use FP16 instead of BF16 on Volta."))
        self.assertFalse(is_conversational_correction("Explain how the GPU bus arbiter works."))

        orch = MasterOrchestrator(self.cfg, spawn_models=False)
        orch.start()
        try:
            client = BridgeClient(self.cfg)
            seed = client.call(
                "store_memory",
                {
                    "kind": "DECISION",
                    "summary": "Vision projector uses emulated BF16 tensors on Xavier",
                    "consequence": 0.85,
                    "commitment_loop": 0.75,
                },
            )
            old_nid = seed["node_id"]

            seen_frames: List[Dict] = []

            def fake_reply(_prompt: str, frame: Dict) -> str:
                seen_frames.append(frame)
                recalls = [c["summary"] for c in frame.get("causal_recalls", [])]
                return " | ".join(recalls) if recalls else "ack"

            session = ConversationalSession(self.cfg, client=client, reply_fn=fake_reply)

            # Turn 1 recalls the initial BF16 belief
            t1 = session.process_turn("What precision does our vision projector use on Xavier?")
            self.assertFalse(t1["trained_realtime"])
            self.assertIn(old_nid, session.last_recalled_node_ids)

            # Turn 2: natural-language correction automatically supersedes old_nid and trains T1 metric!
            t2 = session.process_turn("No, never use emulated BF16 on Xavier; always use F16 vision projector.")
            self.assertTrue(t2["trained_realtime"])
            self.assertEqual(t2["superseded_node_id"], old_nid)
            self.assertIsNotNone(t2["correction_node_id"])

            # Verify T1 metric step count incremented and old_nid is absent from Turn 2's active frame!
            t_status = client.call("training_status")
            self.assertGreaterEqual(t_status["step_count"], 1)
            turn2_recall_ids = [c["node_id"] for c in seen_frames[-1]["causal_recalls"]]
            self.assertIn(t2["correction_node_id"], turn2_recall_ids)
            self.assertNotIn(old_nid, turn2_recall_ids)
        finally:
            orch.shutdown()

    def test_powerconf_named_card_discovery_pulseaudio_registration_and_tts_sentences(self) -> None:
        os.makedirs(self.cfg.tmp_dir, exist_ok=True)
        fake_cards = os.path.join(self.cfg.tmp_dir, "fake_asound_cards")
        with open(fake_cards, "w", encoding="utf-8") as fh:
            fh.write(
                " 0 [tegrahda       ]: tegra-hda - tegra-hda\n"
                "                      tegra-hda at 0x3518000 irq 59\n"
                " 2 [PowerConf      ]: USB-Audio - Anker PowerConf\n"
                "                      Anker Anker PowerConf at usb-3610000.xhci-1.4, full speed\n"
            )
        found = discover_alsa_card_by_name("PowerConf", cards_proc_path=fake_cards)
        self.assertEqual(found, (2, "PowerConf"))

        # Verify PulseAudio module-alsa-card registration & legacy raw hw: cleanup
        issued_cmds: List[List[str]] = []

        def fake_pactl(cmd: List[str]) -> Tuple[int, str]:
            issued_cmds.append(cmd)
            if cmd == ["pactl", "list", "short", "modules"]:
                return (
                    0,
                    "22\tmodule-alsa-sink\tdevice=hw:CARD=PowerConf,DEV=0 sink_name=gemma_powerconf_out\n"
                    "23\tmodule-alsa-source\tdevice=hw:CARD=PowerConf,DEV=0 source_name=gemma_powerconf_in\n",
                )
            if cmd[:3] == ["pactl", "list", "short"]:
                return 0, "0\tauto_null\tmodule-null-sink.c\ts16le 2ch 44100Hz\tIDLE\n"
            return 0, "25\n"

        src_name, sink_name = ensure_powerconf_pulseaudio_endpoints(
            self.cfg,
            run_cmd_fn=fake_pactl,
            cards_proc_path=fake_cards,
        )
        self.assertEqual(src_name, "alsa_input.2.mono-fallback")
        self.assertEqual(sink_name, "alsa_output.2.analog-stereo")
        flat_cmds = [" ".join(c) for c in issued_cmds]
        self.assertIn("pactl unload-module 22", flat_cmds)
        self.assertIn("pactl unload-module 23", flat_cmds)
        self.assertTrue(any("module-alsa-card device_id=2 name=2" in c for c in flat_cmds))
        self.assertTrue(any("output:analog-stereo+input:mono-fallback" in c for c in flat_cmds))

        chunks = split_sentences_for_streaming("**Mode:** `ARCHITECT_READ_ONLY`. Speak anytime! Ready?")
        self.assertEqual(len(chunks), 3)
        self.assertNotIn("*", chunks[0])
        self.assertNotIn("`", chunks[0])

        from gemma_os.duplex_audio import is_sleep_standby_command, match_wakeword_utterance

        self.assertEqual(match_wakeword_utterance("Hello Gemma-Prime"), (True, ""))
        self.assertEqual(
            match_wakeword_utterance("Hello, Jim a prime! Search robotics news today."),
            (True, "Search robotics news today."),
        )
        self.assertEqual(match_wakeword_utterance("Hello, Jema Prime."), (True, ""))
        self.assertEqual(
            match_wakeword_utterance("Oh hello Jemma-Prime, check git status."),
            (True, "check git status."),
        )
        self.assertEqual(match_wakeword_utterance("Hello everyone in the lab"), (False, ""))
        self.assertEqual(match_wakeword_utterance("Gemma is running fast on Volta"), (False, ""))
        self.assertEqual(match_wakeword_utterance("Check the prime numbers"), (False, ""))

        self.assertTrue(is_sleep_standby_command("Stand by, Gemma-Prime."))
        self.assertTrue(is_sleep_standby_command("Go to sleep"))
        self.assertFalse(is_sleep_standby_command("Do not stand by while running tests across all local repos"))

        from gemma_os.duplex_audio import PowerConfLedController, VoiceDaemonManager

        noop_leds = PowerConfLedController(
            self.cfg,
            hidraw_path=None,
            mute_brightness_path=None,
            write_report_fn=lambda _p, _b: 3,
        )
        vmgr = VoiceDaemonManager(self.cfg, led_controller=noop_leds, set_pa_mute_fn=lambda _s, _m: None)
        with open(vmgr.control_file, "w", encoding="utf-8") as cfh:
            json.dump({"voice_enabled": True, "muted": False, "wakeword_enabled": True}, cfh)
        vmgr.stop(preserve_autostart=True)
        with open(vmgr.control_file, "r", encoding="utf-8") as cfh:
            self.assertTrue(json.load(cfh)["voice_enabled"])
        vmgr.stop(preserve_autostart=False)
        with open(vmgr.control_file, "r", encoding="utf-8") as cfh:
            self.assertFalse(json.load(cfh)["voice_enabled"])

        repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        unit_path = os.path.join(repo_root, "deploy", "gemma-os.service")
        self.assertTrue(os.path.isfile(unit_path))
        with open(unit_path, "r", encoding="utf-8") as ufh:
            unit_txt = ufh.read()
        self.assertIn("RequiresMountsFor=/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f", unit_txt)


if __name__ == "__main__":
    unittest.main()
