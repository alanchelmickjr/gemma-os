"""Tests for microWakeWord MixConv streaming, Moonshine/Parakeet STT, 450ms pre-roll, and GPU/CPU pinning.

All temporary artifacts and SQLite databases live strictly under GEMMA_OS_TMP_DIR on the verified SSD.
"""

import dataclasses
import json
import os
import shutil
import unittest
from typing import Any, Dict, List

from gemma_os.config import GemmaOSConfig
from gemma_os.coordinator import CooperativeCoordinator
from gemma_os.duplex_audio import (
    is_sleep_standby_command,
    match_wakeword_utterance,
    resolve_wakeword_toggle_action,
)
from gemma_os.memory_graph import SalienceMemoryGraph
from gemma_os.wakeword import (
    HybridAcousticWakeWordEngine,
    MicroWakeWordDetector,
    apply_thread_or_process_affinity,
    build_wake_bpe_phrases,
    parse_cpu_core_set,
)


class MicroWakeWordAndSttPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_mww_test_{os.getpid()}")
        os.makedirs(self.test_root, exist_ok=True)
        self.cfg = dataclasses.replace(
            base_cfg,
            data_dir=self.test_root,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(self.test_root, "mww_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(self.test_root, "lora_jsonl"),
            socket_path=os.path.join(self.test_root, "gos_mww.sock"),
        )
        os.makedirs(self.cfg.tmp_dir, exist_ok=True)

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)

    def test_cpu_core_parsing_and_affinity_pinning(self) -> None:
        self.assertEqual(parse_cpu_core_set("0-3"), [0, 1, 2, 3])
        self.assertEqual(parse_cpu_core_set("4,5"), [4, 5])
        self.assertEqual(parse_cpu_core_set("6, 7, 0-1"), [0, 1, 6, 7])
        self.assertEqual(self.cfg.llm_cpu_range, "0-3")
        self.assertEqual(self.cfg.voice_asr_cpu_cores, "4,5")
        self.assertEqual(self.cfg.voice_tts_cpu_cores, "2,3,4,5,6,7")

        if hasattr(os, "sched_getaffinity"):
            orig_cores = sorted(os.sched_getaffinity(0))
            try:
                pinned = apply_thread_or_process_affinity("4,5")
                if 4 in orig_cores and 5 in orig_cores:
                    self.assertEqual(pinned, [4, 5])
            finally:
                os.sched_setaffinity(0, set(orig_cores))

    def test_widened_wakeword_phonetic_matcher_catches_clipped_variants(self) -> None:
        self.assertEqual(match_wakeword_utterance("Hello, Jimm prime."), (True, ""))
        self.assertEqual(match_wakeword_utterance("Hello, Jim of Prime."), (True, ""))
        self.assertEqual(match_wakeword_utterance("Hello, Jim up Prime."), (True, ""))
        self.assertEqual(match_wakeword_utterance("Hello Gma prime"), (True, ""))
        self.assertEqual(match_wakeword_utterance("Hello, Gemma Primeme."), (True, ""))
        self.assertEqual(
            match_wakeword_utterance("Hello Gemma Prime, status report."),
            (True, "status report."),
        )
        self.assertEqual(match_wakeword_utterance("Daatus report."), (False, ""))
        self.assertTrue(is_sleep_standby_command("Sleep"))
        self.assertTrue(is_sleep_standby_command("Goodnight Gemma-Prime"))

        # Same-phrase ("Hello Gemma-Prime") wake/sleep toggle semantics:
        # 1) Asleep -> wakes up ("WAKE_ACK")
        self.assertEqual(
            resolve_wakeword_toggle_action(
                wakeword_enabled=True,
                currently_engaged=False,
                wake_matched=True,
                wake_remainder="",
                seconds_since_engage=999.0,
            ),
            "WAKE_ACK",
        )
        # 2) Awake + standalone "Hello Gemma-Prime" -> toggles back to sleep ("TOGGLE_SLEEP")
        self.assertEqual(
            resolve_wakeword_toggle_action(
                wakeword_enabled=True,
                currently_engaged=True,
                wake_matched=True,
                wake_remainder="",
                seconds_since_engage=8.0,
            ),
            "TOGGLE_SLEEP",
        )
        # 3) Awake + "Hello Gemma-Prime, status report" -> executes command ("WAKE_AND_RUN")
        self.assertEqual(
            resolve_wakeword_toggle_action(
                wakeword_enabled=True,
                currently_engaged=True,
                wake_matched=True,
                wake_remainder="status report",
                seconds_since_engage=8.0,
            ),
            "WAKE_AND_RUN",
        )
        # 4) Debounce <2.5s right after wake -> ignores accidental double trigger
        self.assertEqual(
            resolve_wakeword_toggle_action(
                wakeword_enabled=True,
                currently_engaged=True,
                wake_matched=True,
                wake_remainder="",
                seconds_since_engage=0.8,
            ),
            "DEBOUNCE_NOOP",
        )
        self.assertEqual(
            build_wake_bpe_phrases("Hello Gemma-Prime"),
            [
                "HELLO GEMMA PRIME",
                "HELLO JEMMA PRIME",
                "HELLO JIMMA PRIME",
                "HELLO GEMA PRIME",
            ],
        )

    def test_sample_accurate_preroll_circular_ring_buffer_wraparound(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy only installed in mother conda env")

        from gemma_os.duplex_audio import AlwaysOpenPowerConfEars

        dummy = object.__new__(AlwaysOpenPowerConfEars)
        dummy.cfg = dataclasses.replace(self.cfg, asr_sample_rate_hz=100, audio_preroll_ms=400)
        dummy._ring_capacity = 120
        dummy._ring_buf = np.zeros(120, dtype=np.float32)
        dummy._total_samples_fed = 0

        # Feed 250 samples (0..249) wrapping around the 120-sample circular ring twice
        stream_vals = np.arange(250, dtype=np.float32)
        for off in range(0, 250, 10):
            idxs = np.arange(dummy._total_samples_fed, dummy._total_samples_fed + 10, dtype=np.int64) % 120
            dummy._ring_buf[idxs] = stream_vals[off : off + 10]
            dummy._total_samples_fed += 10

        # Suppose VAD triggered late at sample 210 (missing samples 170..209 of leading '/s/')
        seg_raw = stream_vals[210:240]
        restored = dummy._prepend_preroll(210, seg_raw)
        # 400 ms @ 100 Hz = 40 samples (170..209) prepended contiguously ahead of 210..239!
        np.testing.assert_array_equal(restored, np.arange(170, 240, dtype=np.float32))

    def test_default_voice_stt_error_tolerance_in_executive_prompt(self) -> None:
        graph = SalienceMemoryGraph(self.cfg)
        coord = CooperativeCoordinator(self.cfg, graph)
        captured_messages: List[List[Dict[str, str]]] = []

        def fake_post(
            *,
            host: str,
            port: int,
            messages: List[Dict[str, str]],
            enable_thinking: bool,
            max_tokens: int,
            temperature: float,
            timeout_sec: float,
        ) -> Dict[str, Any]:
            if port == self.cfg.executive_port:
                captured_messages.append(messages)
            return {
                "choices": [{"message": {"content": "System status is nominal."}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 6},
            }

        coord._post_chat_completion = fake_post  # type: ignore[assignment]
        try:
            coord.run_executive_turn(
                "Daatus report.",
                channel="VOICE",
                enable_sandbox_tools=False,
                async_steward_digest=False,
            )
            voice_sys = captured_messages[-1][0]["content"]
            voice_user = captured_messages[-1][-1]["content"]
            self.assertIn("DEFAULT STT-ERROR TOLERANCE", voice_sys)
            self.assertIn("'daatus report' -> 'status report'", voice_sys)
            self.assertIn("[CHANNEL=VOICE", voice_user)

            coord.run_executive_turn(
                "Status report.",
                channel="TEXT",
                enable_sandbox_tools=False,
                async_steward_digest=False,
            )
            text_sys = captured_messages[-1][0]["content"]
            text_user = captured_messages[-1][-1]["content"]
            # System prefix remains identical across VOICE and TEXT to preserve 26B KV cache!
            self.assertEqual(voice_sys.splitlines()[0], text_sys.splitlines()[0])
            self.assertIn("[CHANNEL=TEXT", text_user)
            self.assertNotIn("[CHANNEL=VOICE", text_user)

            # Verify thinking-budget exhaustion triggers enable_thinking=False synthesis recovery
            call_flags: List[bool] = []

            def fake_thinking_overflow(
                *,
                host: str,
                port: int,
                messages: List[Dict[str, str]],
                enable_thinking: bool,
                max_tokens: int,
                temperature: float,
                timeout_sec: float,
            ) -> Dict[str, Any]:
                if port != self.cfg.executive_port:
                    return {"choices": [{"message": {"content": "{\"should_store\": false}"}}]}
                call_flags.append(enable_thinking)
                if enable_thinking:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "reasoning_content": "Analyzed 4 web search results on Daubechies wavelets...",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 900, "completion_tokens": 2560},
                    }
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "Daubechies and Antonini biorthogonal wavelets preserve transient consonant edges.",
                                "reasoning_content": "",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 1100, "completion_tokens": 18},
                }

            coord._post_chat_completion = fake_thinking_overflow  # type: ignore[assignment]
            recovered = coord.run_executive_turn(
                "Research Daubechies and Antonini wavelets",
                enable_thinking=True,
                enable_sandbox_tools=False,
                async_steward_digest=False,
            )
            self.assertEqual(call_flags, [True, False])
            self.assertNotIn("Thinking trace reached token budget", recovered["content"])
            self.assertIn("biorthogonal wavelets", recovered["content"])
        finally:
            graph.close()

    def test_live_microwakeword_kws_and_moonshine_stt_when_runtime_present(self) -> None:
        try:
            import numpy as np
            import onnxruntime  # noqa: F401
            import pymicro_wakeword  # noqa: F401
            import sherpa_onnx
            from scipy.signal import resample_poly
        except ImportError:
            self.skipTest("Speech ML runtime only present in mother Python environment")

        from gemma_os.duplex_audio import _build_offline_recognizer

        rec, backend_name = _build_offline_recognizer(self.cfg)
        self.assertIn(backend_name, ("parakeet-tdt-0.6b-v2-int8", "moonshine-base-en-int8"))
        if os.path.isfile(os.path.join(self.cfg.parakeet_model_dir, "encoder.int8.onnx")):
            self.assertEqual(backend_name, "parakeet-tdt-0.6b-v2-int8")

        kdir = self.cfg.kokoro_model_dir
        lexicons = [
            os.path.join(kdir, name)
            for name in ("lexicon-gb-en.txt", "lexicon-us-en.txt")
            if os.path.isfile(os.path.join(kdir, name))
        ]
        tts = sherpa_onnx.OfflineTts(
            sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=os.path.join(kdir, "model.onnx"),
                        voices=os.path.join(kdir, "voices.bin"),
                        tokens=os.path.join(kdir, "tokens.txt"),
                        lexicon=",".join(lexicons),
                    ),
                    provider="cpu",
                    num_threads=2,
                )
            )
        )

        # Synthesize quiet "Status report." and verify Moonshine decodes cleanly without "Daatus"
        aud_status = tts.generate("Status report.", sid=18, speed=1.0)
        s16_status = np.concatenate(
            [
                np.zeros(4000, dtype=np.float32),
                resample_poly(np.array(aud_status.samples, dtype=np.float32) * 0.15, 2, 3).astype(np.float32),
                np.zeros(6000, dtype=np.float32),
            ]
        )
        st = rec.create_stream()
        st.accept_waveform(16000, s16_status)
        rec.decode_stream(st)
        self.assertIn("status report", st.result.text.strip().lower())

        # Verify HybridAcousticWakeWordEngine triggers on "Hello Gemma-Prime" and NOT on "Status report."
        engine = HybridAcousticWakeWordEngine(self.cfg)
        self.assertTrue(engine.has_acoustic_spotter)
        if os.path.isfile(self.cfg.microwakeword_model_path):
            self.assertTrue(
                any(b.startswith("microwakeword-") for b in engine.active_backends()),
                f"Expected microwakeword backend in {engine.active_backends()}",
            )
            mww_det = MicroWakeWordDetector(self.cfg.microwakeword_model_path)
            aud_wake = tts.generate("Hello Gemma-Prime.", sid=3, speed=1.0)
            s16_wake = np.concatenate(
                [
                    np.zeros(3200, dtype=np.float32),
                    resample_poly(np.array(aud_wake.samples, dtype=np.float32) * 0.5, 2, 3).astype(np.float32),
                    np.zeros(2400, dtype=np.float32),
                ]
            )
            pcm_wake = (np.clip(s16_wake, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            hit_wake, prob_wake = mww_det.process_pcm_s16le(pcm_wake)
            self.assertTrue(hit_wake, f"Expected microWakeWord hit, got peak prob={prob_wake}")

            mww_det.reset()
            pcm_neg = (np.clip(s16_status, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            hit_neg, prob_neg = mww_det.process_pcm_s16le(pcm_neg)
            self.assertFalse(hit_neg, f"Unexpected microWakeWord false accept on 'Status report': prob={prob_neg}")


if __name__ == "__main__":
    unittest.main()
