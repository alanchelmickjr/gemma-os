"""Daubechies & Antonini (`CDF 9/7` / `bior4.4`) Lifting Wavelets for Speech & Speaker Adaptation.

Implements `docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md` (`TSK-010`):
- Exact $O(N)$ vectorized lifting-scheme **Cohen-Daubechies-Feauveau 9/7 (`bior4.4`)**
  forward & inverse 1D DWT with whole-sample symmetric boundary reflection (zero phase
  distortion, exact perfect reconstruction for any even or odd signal length $N$).
- Multiresolution `16 kHz` speech shrinkage (`wavelet_denoise_speech_16k`) combining
  MAD noise estimation, BayesShrink, and Gao's non-negative Garrote on `2-8 kHz`
  consonant bands (`d1`, `d2`) so `/s/` and `/t/` bursts stay sharp without Gibbs ringing.
- Compact 20-D dyadic cross-scale vocal signature & SSD-persisted online EMA
  `PersonalSpeakerWaveletAdapter` (zero GPU required).
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate

# Exact Daubechies-Sweldens (1998) / ISO-15444-1 CDF 9/7 (bior4.4) lifting constants
CDF97_ALPHA = -1.586134342059924
CDF97_BETA = -0.052980118572961
CDF97_GAMMA = 0.882911075530934
CDF97_DELTA = 0.443506852043971
CDF97_K = 1.149604398860241
CDF97_INV_K = 1.0 / CDF97_K

_MAD_TO_SIGMA = 0.6744897501960817
_EPS = 1e-12


def cdf97_forward_1d(signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Single-level $O(N)$ CDF 9/7 (`bior4.4`) forward lifting DWT with whole-sample symmetry.

    Returns `(approx, detail)` in float64 where `len(approx) == ceil(N/2)` and
    `len(detail) == floor(N/2)`.
    """
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 2:
        return x.copy(), np.zeros(0, dtype=np.float64)

    s = x[0::2].copy()
    d = x[1::2].copy()
    ne = s.size
    no = d.size

    # Step 1 (Predict alpha): right neighbor of s[n] is s[n+1], reflected at even right edge
    if ne == no:
        # Even N = 2M: right neighbor of x[2M-1] is x[2M] == x[2M-2] == s[M-1]
        s_right = np.empty_like(s)
        s_right[:-1] = s[1:]
        s_right[-1] = s[-1]
    else:
        # Odd N = 2M+1: ne == no + 1, so s[1:] has exact length no
        s_right = s[1:]
    d += CDF97_ALPHA * (s[:no] + s_right)

    # Step 2 (Update beta): left neighbor of d[0] is d[0] (reflected around x[0] = s[0])
    d_left = np.empty(ne, dtype=np.float64)
    d_left[0] = d[0]
    d_left[1:] = d[: ne - 1]
    if ne == no:
        d_curr = d
    else:
        # Odd N = 2M+1: right neighbor of x[2M] = s[M] is x[2M+1] == x[2M-1] == d[M-1]
        d_curr = np.empty(ne, dtype=np.float64)
        d_curr[:-1] = d
        d_curr[-1] = d[-1]
    s += CDF97_BETA * (d_left + d_curr)

    # Step 3 (Predict gamma)
    if ne == no:
        s_right[:-1] = s[1:]
        s_right[-1] = s[-1]
    else:
        s_right = s[1:]
    d += CDF97_GAMMA * (s[:no] + s_right)

    # Step 4 (Update delta)
    d_left[0] = d[0]
    d_left[1:] = d[: ne - 1]
    if ne == no:
        d_curr = d
    else:
        d_curr[:-1] = d
        d_curr[-1] = d[-1]
    s += CDF97_DELTA * (d_left + d_curr)

    # Step 5 (Dual scaling: DC gain of approx == sqrt(2))
    s *= CDF97_K
    d *= CDF97_INV_K
    return s, d


def cdf97_inverse_1d(approx: np.ndarray, detail: np.ndarray) -> np.ndarray:
    """Single-level $O(N)$ CDF 9/7 (`bior4.4`) inverse lifting IDWT (exact algebraic inverse)."""
    a = np.asarray(approx, dtype=np.float64).reshape(-1)
    d_in = np.asarray(detail, dtype=np.float64).reshape(-1)
    ne = a.size
    no = d_in.size
    if no == 0:
        return a.copy()
    if ne not in (no, no + 1):
        raise ValueError(f"Incompatible CDF 9/7 subband lengths: approx={ne}, detail={no}")

    # Undo Step 5
    s = a * CDF97_INV_K
    d = d_in * CDF97_K

    # Undo Step 4 (Update delta)
    d_left = np.empty(ne, dtype=np.float64)
    d_left[0] = d[0]
    d_left[1:] = d[: ne - 1]
    if ne == no:
        d_curr = d
    else:
        d_curr = np.empty(ne, dtype=np.float64)
        d_curr[:-1] = d
        d_curr[-1] = d[-1]
    s -= CDF97_DELTA * (d_left + d_curr)

    # Undo Step 3 (Predict gamma)
    if ne == no:
        s_right = np.empty_like(s)
        s_right[:-1] = s[1:]
        s_right[-1] = s[-1]
    else:
        s_right = s[1:]
    d -= CDF97_GAMMA * (s[:no] + s_right)

    # Undo Step 2 (Update beta)
    d_left[0] = d[0]
    d_left[1:] = d[: ne - 1]
    if ne == no:
        d_curr = d
    else:
        d_curr[:-1] = d
        d_curr[-1] = d[-1]
    s -= CDF97_BETA * (d_left + d_curr)

    # Undo Step 1 (Predict alpha)
    if ne == no:
        s_right[:-1] = s[1:]
        s_right[-1] = s[-1]
    else:
        s_right = s[1:]
    d -= CDF97_ALPHA * (s[:no] + s_right)

    out = np.empty(ne + no, dtype=np.float64)
    out[0::2] = s
    out[1::2] = d
    return out


def cdf97_multilevel_forward(
    signal: np.ndarray,
    levels: int = 4,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Decomposes 1D signal into `(a_J, [d_1, d_2, ..., d_J])` from finest `d_1` to coarsest `d_J`."""
    if levels < 1:
        raise ValueError("levels must be >= 1")
    cur = np.asarray(signal, dtype=np.float64).reshape(-1)
    details: List[np.ndarray] = []
    for _ in range(levels):
        if cur.size < 4:
            break
        cur, det = cdf97_forward_1d(cur)
        details.append(det)
    return cur, details


def cdf97_multilevel_inverse(
    approx_coarsest: np.ndarray,
    details_fine_to_coarse: Sequence[np.ndarray],
) -> np.ndarray:
    """Reconstructs 1D signal from `(a_J, [d_1, d_2, ..., d_J])`."""
    cur = np.asarray(approx_coarsest, dtype=np.float64).reshape(-1)
    for det in reversed(list(details_fine_to_coarse)):
        cur = cdf97_inverse_1d(cur, det)
    return cur


def _nonnegative_garrote(coeffs: np.ndarray, threshold: float) -> np.ndarray:
    """Gao (1998) continuous non-negative Garrote: unbiased on high-amplitude consonant spikes."""
    if threshold <= _EPS:
        return coeffs.copy()
    abs_c = np.abs(coeffs)
    out = np.zeros_like(coeffs)
    mask = abs_c > threshold
    if np.any(mask):
        w = coeffs[mask]
        out[mask] = w - (threshold * threshold) / w
    return out


def _soft_threshold(coeffs: np.ndarray, threshold: float) -> np.ndarray:
    if threshold <= _EPS:
        return coeffs.copy()
    return np.sign(coeffs) * np.maximum(np.abs(coeffs) - threshold, 0.0)


def _bayes_shrink_threshold(coeffs: np.ndarray, noise_floor_scale: float = 1.0) -> float:
    if coeffs.size < 4:
        return 0.0
    mad = float(np.median(np.abs(coeffs)))
    sigma_n = (mad / _MAD_TO_SIGMA) * float(noise_floor_scale)
    if sigma_n <= _EPS:
        return 0.0
    var_y = float(np.mean(coeffs * coeffs))
    sigma_s_sq = max(var_y - sigma_n * sigma_n, 0.0)
    if sigma_s_sq <= _EPS:
        return float(sigma_n * np.sqrt(2.0 * np.log(max(2, coeffs.size))))
    return float((sigma_n * sigma_n) / np.sqrt(sigma_s_sq))


def wavelet_denoise_speech_16k(
    samples_16k: np.ndarray,
    *,
    levels: int = 4,
    noise_scale: float = 1.0,
    subband_gains: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Multiresolution CDF 9/7 speech denoiser preserving `/s/t/` consonant bursts (`d1`, `d2`).

    - Leaves `a_4` (`0-500 Hz` fundamental pitch & voicing bar) unthresholded.
    - Uses non-negative Garrote BayesShrink on `d_1` (`4-8 kHz`) and `d_2` (`2-4 kHz`)
      for zero-bias plosive/sibilant peak preservation.
    - Uses soft BayesShrink on `d_3` (`1-2 kHz`) and `d_4` (`500-1000 Hz`).
    """
    orig = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
    if orig.size < 16:
        return orig.copy()

    approx, details = cdf97_multilevel_forward(orig, levels=levels)
    cleaned_details: List[np.ndarray] = []

    for idx, det in enumerate(details):
        level_num = idx + 1  # 1 = d1 (4-8kHz), 2 = d2 (2-4kHz), ...
        thresh = _bayes_shrink_threshold(det, noise_floor_scale=noise_scale)
        if level_num in (1, 2):
            shrunk = _nonnegative_garrote(det, thresh)
        else:
            shrunk = _soft_threshold(det, thresh)
        if subband_gains is not None and idx < len(subband_gains):
            gain = float(np.clip(subband_gains[idx], 0.5, 2.0))
            shrunk = shrunk * gain
        cleaned_details.append(shrunk)

    rec = cdf97_multilevel_inverse(approx, cleaned_details)
    if rec.size > orig.size:
        rec = rec[: orig.size]
    return np.clip(rec, -1.0, 1.0).astype(np.float32)


def extract_dyadic_speaker_signature(
    samples_16k: np.ndarray,
    *,
    levels: int = 4,
) -> np.ndarray:
    """Extracts a 20-D shift-invariant CDF 9/7 dyadic vocal signature on CPU in <0.5 ms.

    Dimensions (for 4 levels -> 5 bands `[a4, d4, d3, d2, d1]`):
      [0..4]  : Normalized log-energy distribution across `[a4, d4, d3, d2, d1]`
      [5..9]  : Log-kurtosis sparsity across `[a4, d4, d3, d2, d1]`
      [10..14]: Temporal envelope modulation ratio (std / mean of 16 ms frame RMS)
      [15..18]: Cross-scale parent-child magnitude persistence correlations
      [19]    : High-to-low consonant-to-vowel log-energy ratio `log((E_d1+E_d2)/(E_a4+E_d4))`
    """
    x = np.asarray(samples_16k, dtype=np.float64).reshape(-1)
    if x.size < 64:
        return np.zeros(20, dtype=np.float32)

    # Normalize overall utterance RMS so signature is microphone-distance invariant
    rms = float(np.sqrt(np.mean(x * x)) + _EPS)
    x_norm = x / rms

    approx, details_f2c = cdf97_multilevel_forward(x_norm, levels=levels)
    while len(details_f2c) < 4:
        details_f2c.append(np.zeros(4, dtype=np.float64))
    d1, d2, d3, d4 = details_f2c[:4]
    bands = [approx, d4, d3, d2, d1]

    energies = np.array([float(np.mean(b * b)) + _EPS for b in bands], dtype=np.float64)
    log_e = np.log(energies)
    rel_log_e = log_e - float(np.mean(log_e))

    kurt_feats: List[float] = []
    mod_feats: List[float] = []
    base_hop = max(1, 256 // (2 ** levels))  # ~16 ms at coarsest scale
    for b_idx, b in enumerate(bands):
        var_b = float(np.mean(b * b)) + _EPS
        fourth = float(np.mean((b * b) ** 2))
        kurt = max(1.0, fourth / (var_b * var_b))
        kurt_feats.append(float(np.log(kurt)))

        scale_mult = 1 if b_idx in (0, 1) else (2 ** (b_idx - 1))
        win = max(2, base_hop * scale_mult)
        n_frames = b.size // win
        if n_frames >= 2:
            framed = b[: n_frames * win].reshape(n_frames, win)
            env = np.sqrt(np.mean(framed * framed, axis=1) + _EPS)
            mod_feats.append(float(np.std(env) / (np.mean(env) + _EPS)))
        else:
            mod_feats.append(0.0)

    # Cross-scale parent-child magnitude persistence: (a4,d4), (d4,d3), (d3,d2), (d2,d1)
    pairs = [(approx, d4), (d4, d3), (d3, d2), (d2, d1)]
    corrs: List[float] = []
    for parent, child in pairs:
        p_abs = np.abs(parent)
        if child.size >= 2 * p_abs.size:
            c_pooled = 0.5 * (
                np.abs(child[0 : 2 * p_abs.size : 2]) + np.abs(child[1 : 2 * p_abs.size : 2])
            )
            m = min(p_abs.size, c_pooled.size)
        else:
            m = min(p_abs.size, child.size)
            c_pooled = np.abs(child[:m])
        if m >= 4:
            pa = p_abs[:m] - np.mean(p_abs[:m])
            ca = c_pooled[:m] - np.mean(c_pooled[:m])
            denom = float(np.linalg.norm(pa) * np.linalg.norm(ca))
            corrs.append(float(np.dot(pa, ca) / denom) if denom > _EPS else 0.0)
        else:
            corrs.append(0.0)

    cv_ratio = float(np.log((energies[3] + energies[4]) / (energies[0] + energies[1] + _EPS)))
    vec = np.concatenate(
        [
            rel_log_e,
            np.array(kurt_feats, dtype=np.float64),
            np.array(mod_feats, dtype=np.float64),
            np.array(corrs, dtype=np.float64),
            np.array([cv_ratio], dtype=np.float64),
        ]
    )
    norm = float(np.linalg.norm(vec))
    if norm > _EPS:
        vec = vec / norm
    return vec.astype(np.float32)


class PersonalSpeakerWaveletAdapter:
    """Lightweight SSD-persisted online personal speaker model using CDF 9/7 dyadic features."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        profile_path: Optional[str] = None,
        ema_alpha: float = 0.15,
    ) -> None:
        self.cfg = cfg
        self.gate = StorageBoundaryGate(cfg)
        os.makedirs(cfg.data_dir, exist_ok=True)
        self.profile_path = os.path.abspath(
            profile_path or os.path.join(cfg.data_dir, "speaker_wavelet_profile.json")
        )
        self.gate.assert_allowed_storage_path(
            self.profile_path, purpose="personal speaker wavelet profile"
        )
        self.ema_alpha = float(np.clip(ema_alpha, 0.01, 0.90))
        self._state = self._load()

    def _default_state(self) -> Dict[str, Any]:
        return {
            "speaker_name": "operator",
            "enrolled_utterances": 0,
            "centroid_20d": [0.0] * 20,
            "mean_band_log_energy": [0.0] * 5,  # [a4, d4, d3, d2, d1]
            "updated_at_epoch": time.time(),
        }

    def _load(self) -> Dict[str, Any]:
        if not os.path.isfile(self.profile_path):
            return self._default_state()
        try:
            with open(self.profile_path, "r", encoding="utf-8") as fh:
                obj = json.load(fh)
            base = self._default_state()
            if isinstance(obj, dict):
                base.update(obj)
            return base
        except (OSError, ValueError):
            return self._default_state()

    def _save(self) -> None:
        self._state["updated_at_epoch"] = time.time()
        self.gate.assert_allowed_storage_path(
            self.profile_path, purpose="write speaker_wavelet_profile.json"
        )
        tmp_p = f"{self.profile_path}.{os.getpid()}.tmp"
        with open(tmp_p, "w", encoding="utf-8") as fh:
            json.dump(self._state, fh, indent=2, sort_keys=True)
        os.replace(tmp_p, self.profile_path)

    def enroll_utterance(self, samples_16k: np.ndarray) -> Dict[str, Any]:
        """Updates the operator's dyadic vocal centroid and subband spectral tilt via EMA."""
        sig = extract_dyadic_speaker_signature(samples_16k)
        if float(np.linalg.norm(sig)) <= _EPS:
            return {"enrolled": False, "utterances": self._state["enrolled_utterances"]}

        x = np.asarray(samples_16k, dtype=np.float64).reshape(-1)
        rms = float(np.sqrt(np.mean(x * x)) + _EPS)
        approx, dets = cdf97_multilevel_forward(x / rms, levels=4)
        while len(dets) < 4:
            dets.append(np.zeros(4, dtype=np.float64))
        bands = [approx, dets[3], dets[2], dets[1], dets[0]]
        band_log_e = [float(np.log(float(np.mean(b * b)) + _EPS)) for b in bands]

        count = int(self._state.get("enrolled_utterances") or 0)
        if count == 0:
            new_cent = sig.astype(np.float64)
            new_band_e = band_log_e
        else:
            a = self.ema_alpha
            prev_c = np.array(self._state["centroid_20d"], dtype=np.float64)
            raw_c = (1.0 - a) * prev_c + a * sig.astype(np.float64)
            c_norm = float(np.linalg.norm(raw_c))
            new_cent = raw_c / c_norm if c_norm > _EPS else raw_c
            prev_be = self._state["mean_band_log_energy"]
            new_band_e = [
                (1.0 - a) * float(prev_be[i]) + a * band_log_e[i] for i in range(5)
            ]

        self._state["enrolled_utterances"] = count + 1
        self._state["centroid_20d"] = [round(float(v), 6) for v in new_cent]
        self._state["mean_band_log_energy"] = [round(float(v), 6) for v in new_band_e]
        self._save()
        return {
            "enrolled": True,
            "utterances": self._state["enrolled_utterances"],
            "adaptive_gains_d1_to_d4": self.adaptive_subband_gains(),
        }

    def speaker_similarity(self, samples_16k: np.ndarray) -> float:
        """Returns cosine similarity in [-1.0, 1.0] against the enrolled personal vocal centroid."""
        if int(self._state.get("enrolled_utterances") or 0) == 0:
            return 0.0
        sig = extract_dyadic_speaker_signature(samples_16k).astype(np.float64)
        cent = np.array(self._state["centroid_20d"], dtype=np.float64)
        denom = float(np.linalg.norm(sig) * np.linalg.norm(cent))
        if denom <= _EPS:
            return 0.0
        return float(np.clip(np.dot(sig, cent) / denom, -1.0, 1.0))

    def adaptive_subband_gains(self) -> List[float]:
        """Computes gentle `[g_d1, g_d2, g_d3, g_d4]` consonant clarity restoration gains in `[0.85, 1.45]`."""
        if int(self._state.get("enrolled_utterances") or 0) == 0:
            return [1.0, 1.0, 1.0, 1.0]
        # mean_band_log_energy order: [a4, d4, d3, d2, d1]
        be = self._state["mean_band_log_energy"]
        vowel_ref = 0.5 * (float(be[0]) + float(be[1]))
        # Target natural sibilant/plosive shelf relative to vowel core: d1 ~ -2.4, d2 ~ -1.8
        targets_d1_to_d4 = [-2.4, -1.8, -1.2, -0.6]
        actuals_d1_to_d4 = [
            float(be[4]) - vowel_ref,
            float(be[3]) - vowel_ref,
            float(be[2]) - vowel_ref,
            float(be[1]) - vowel_ref,
        ]
        gains: List[float] = []
        for target_rel, actual_rel in zip(targets_d1_to_d4, actuals_d1_to_d4):
            deficit = target_rel - actual_rel
            # Apply gentle quarter-slope compensation clamped strictly to [0.85, 1.45]
            g = float(np.clip(np.exp(0.25 * deficit), 0.85, 1.45))
            gains.append(round(g, 4))
        return gains

    def condition_speech_for_asr(self, samples_16k: np.ndarray) -> np.ndarray:
        """Applies CDF 9/7 Garrote BayesShrink + personalized consonant subband gains."""
        return wavelet_denoise_speech_16k(
            samples_16k,
            levels=4,
            subband_gains=self.adaptive_subband_gains(),
        )
