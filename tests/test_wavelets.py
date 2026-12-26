"""Tests for Daubechies & Antonini (`CDF 9/7` / `bior4.4`) Lifting Wavelets & Speaker Adapter."""

import dataclasses
import math
import os
import shutil
import unittest

import numpy as np

from gemma_os.config import GemmaOSConfig
from gemma_os.gates import GateViolationError
from gemma_os.wavelets import (
    PersonalSpeakerWaveletAdapter,
    cdf97_forward_1d,
    cdf97_inverse_1d,
    cdf97_multilevel_forward,
    cdf97_multilevel_inverse,
    wavelet_denoise_speech_16k,
)


class DaubechiesAntoniniWaveletTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_wavelet_test_{os.getpid()}_{id(self)}")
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
            memory_graph_db_path=os.path.join(data_dir, "wav_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(data_dir, "consolidation_jsonl"),
            socket_path=os.path.join(data_dir, "gos.sock"),
            sandbox_home_dir=os.path.join(data_dir, "sb_home"),
            sandbox_tmp_dir=os.path.join(self.test_root, "tmp", "sb_tmp"),
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)

    def test_exact_perfect_reconstruction_and_vanishing_moments_even_and_odd(self) -> None:
        rng = np.random.default_rng(42)

        # Constant signal -> detail subband vanishes to 0 and DC gain of approx is sqrt(2)
        const_sig = np.ones(256, dtype=np.float64)
        a1, d1 = cdf97_forward_1d(const_sig)
        self.assertLess(float(np.max(np.abs(d1))), 1e-12)
        self.assertTrue(np.allclose(a1, math.sqrt(2.0), atol=1e-12))
        rec_const = cdf97_inverse_1d(a1, d1)
        self.assertLess(float(np.max(np.abs(rec_const - const_sig))), 1e-12)

        # Arbitrary even and odd signal lengths through 4-level multiresolution cascade
        for length in (127, 512, 4099, 16000):
            sig = rng.standard_normal(length)
            approx, details = cdf97_multilevel_forward(sig, levels=4)
            reconstructed = cdf97_multilevel_inverse(approx, details)
            self.assertEqual(reconstructed.size, length)
            max_err = float(np.max(np.abs(reconstructed - sig)))
            self.assertLess(max_err, 1e-11, f"Failed perfect reconstruction at N={length}: err={max_err}")

    def test_garrote_bayesshrink_improves_snr_while_preserving_st_consonant_burst(self) -> None:
        sr = 16000
        n = sr  # 1.0 second @ 16 kHz
        t = np.arange(n, dtype=np.float64) / float(sr)
        rng = np.random.default_rng(7)

        # Synthetic "status": sharp 10ms /s/t/ high-frequency burst (5.2 kHz + 3.1 kHz) followed by voiced vowel (180 Hz + 720 Hz)
        clean = np.zeros(n, dtype=np.float64)
        burst_idx = slice(1600, 1780)  # 11.25 ms leading consonant burst
        tb = t[burst_idx] - t[1600]
        env_burst = np.sin(np.pi * np.arange(180) / 180.0) ** 2
        clean[burst_idx] = env_burst * (
            0.42 * np.sin(2.0 * np.pi * 5200.0 * tb) + 0.30 * np.sin(2.0 * np.pi * 3100.0 * tb)
        )
        vowel_idx = slice(1820, 7200)
        tv = t[vowel_idx] - t[1820]
        clean[vowel_idx] = 0.55 * np.sin(2.0 * np.pi * 165.0 * tv) + 0.25 * np.sin(2.0 * np.pi * 730.0 * tv)
        clean_f32 = clean.astype(np.float32)

        noise = (0.055 * rng.standard_normal(n)).astype(np.float32)
        noisy = np.clip(clean_f32 + noise, -1.0, 1.0)

        denoised = wavelet_denoise_speech_16k(noisy, levels=4)

        def _snr_db(ref: np.ndarray, est: np.ndarray) -> float:
            err = ref.astype(np.float64) - est.astype(np.float64)
            return 10.0 * math.log10(float(np.sum(ref.astype(np.float64) ** 2)) / float(np.sum(err ** 2)))

        snr_in = _snr_db(clean_f32, noisy)
        snr_out = _snr_db(clean_f32, denoised)
        self.assertGreater(snr_out - snr_in, 5.0, f"Expected >5 dB SNR gain, got {snr_out - snr_in:.2f} dB")

        # Verify sharp /s/t/ transient peak amplitude is preserved (>85% of clean burst RMS)
        clean_burst_rms = float(np.sqrt(np.mean(clean_f32[burst_idx] ** 2)))
        denoised_burst_rms = float(np.sqrt(np.mean(denoised[burst_idx] ** 2)))
        self.assertGreater(denoised_burst_rms / clean_burst_rms, 0.85)

    def test_personal_speaker_wavelet_adapter_discriminates_voice_and_persists_on_ssd(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float64) / float(sr)
        rng = np.random.default_rng(99)

        # Operator A: low baritone F0 (115 Hz) with muted sibilants and steady 4 Hz syllable cadence
        mod_a = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t)
        voice_a1 = (
            mod_a * (0.65 * np.sin(2.0 * np.pi * 115.0 * t) + 0.25 * np.sin(2.0 * np.pi * 620.0 * t))
            + 0.02 * rng.standard_normal(sr) * (np.sin(2.0 * np.pi * 4.0 * t) > 0.7)
        ).astype(np.float32)
        voice_a2 = (
            mod_a * (0.62 * np.sin(2.0 * np.pi * 118.0 * t + 0.4) + 0.26 * np.sin(2.0 * np.pi * 635.0 * t))
            + 0.022 * rng.standard_normal(sr) * (np.sin(2.0 * np.pi * 4.1 * t) > 0.7)
        ).astype(np.float32)

        # Speaker B: bright high-frequency sibilant-heavy voice with rapid 9 Hz modulation
        mod_b = 0.5 + 0.5 * np.sin(2.0 * np.pi * 9.0 * t)
        voice_b = (
            0.12 * np.sin(2.0 * np.pi * 340.0 * t)
            + mod_b * 0.55 * np.sin(2.0 * np.pi * 4800.0 * t)
            + 0.35 * np.sin(2.0 * np.pi * 2900.0 * t)
        ).astype(np.float32)

        adapter = PersonalSpeakerWaveletAdapter(self.cfg)
        enr = adapter.enroll_utterance(voice_a1)
        self.assertTrue(enr["enrolled"])
        self.assertEqual(enr["utterances"], 1)

        # Reload from SSD JSON to verify persistence
        reloaded = PersonalSpeakerWaveletAdapter(self.cfg)
        sim_same = reloaded.speaker_similarity(voice_a2)
        sim_other = reloaded.speaker_similarity(voice_b)
        self.assertGreater(sim_same, 0.92)
        self.assertLess(sim_other, sim_same - 0.25)

        # Because voice_a has muted high-frequency sibilants, d1 gain gently boosts (> 1.0) within [0.85, 1.45]
        gains = reloaded.adaptive_subband_gains()
        self.assertEqual(len(gains), 4)
        self.assertGreater(gains[0], 1.0)
        self.assertLessEqual(gains[0], 1.45)

        conditioned = reloaded.condition_speech_for_asr(voice_a2)
        self.assertEqual(conditioned.shape, voice_a2.shape)
        self.assertEqual(conditioned.dtype, np.float32)

        # Reject non-SSD /tmp profile path
        with self.assertRaises(GateViolationError):
            PersonalSpeakerWaveletAdapter(self.cfg, profile_path="/tmp/forbidden_speaker.json")


if __name__ == "__main__":
    unittest.main()
