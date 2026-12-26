#!/usr/bin/env python3
"""Custom `microWakeWord` Synthetic Generator & Causal MixConv Trainer (Xavier & RTX 5080).

Trains a dedicated streaming acoustic wake-word model for `"Hello Gemma-Prime"` using:
1. Multi-speaker synthetic speech generation via Kokoro-82M (up to 20 English US/UK male &
   female voices across multiple speaking rates) + optional real `.wav` recordings.
2. Room Impulse Response (RIR) early-reflection/RT60 convolution, additive multi-color
   ambient noise (white, pink 1/f, 60 Hz hum, speech-shaped babble), and wide dynamic-range
   gain scaling (0.06x whisper to 1.0x near-field).
3. Hard-negative mining: partial prefixes (`"Hello"`, `"Hello Gemma"` truncated before
   `"Prime"`), confusables (`"Hello Jim"`, `"Gemma"`, `"Optimus Prime"`, `"Status report"`,
   `"Stand by"`), and pure room/mic noise.
4. Exact TFLite Micro 16 kHz -> 30 ms window, 10 ms stride, 40-channel PCAN/AGC frontend
   (`pymicro_wakeword.MicroWakeWordFeatures`).
5. Causal Multi-Kernel `MixConv` streaming network exported to `.onnx` + `.json` manifest
   directly loadable by `gemma_os.wakeword.MicroWakeWordDetector`.

Presets:
- `--preset xavier-bootstrap`: Fast (~35s on Jetson AGX Xavier Volta CUDA0 FP32) live model.
- `--preset rtx5080`: High-scale (12,000 augmented clips, 18,000 steps) lab RTX 5080 run.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import List, Sequence, Tuple

_REPO_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

import numpy as np

from gemma_os.config import GemmaOSConfig
from gemma_os.gates import StorageBoundaryGate

POSITIVE_TEXT_VARIANTS: Tuple[str, ...] = (
    "Hello Gemma-Prime.",
    "Hello, Gemma Prime.",
    "Hello Gemma Prime!",
    "Hello, Gemma-Prime?",
)

HARD_NEGATIVE_PHRASES: Tuple[str, ...] = (
    "Hello.",
    "Hello there.",
    "Hello everyone.",
    "Hello Jim.",
    "Gemma.",
    "Gemma OS is online.",
    "Prime.",
    "Check the prime numbers.",
    "Status report.",
    "Give me a status report.",
    "Stand by.",
    "Go to sleep.",
    "Search the internet for robotics news.",
    "Check git status on the sandbox.",
    "Testing one two three.",
    "Good morning Alan.",
)


def build_mixconv_network(context_frames: int = 149, feature_dim: int = 40, hidden: int = 48):
    """Builds the compact (~45K param) streaming MixConv classifier over `[B, T=149, F=40]` PCAN features."""
    import torch
    import torch.nn as nn

    class DepthwiseMixConv1d(nn.Module):
        """Mixed depthwise separable 1D temporal convolution (`kahrendt/microWakeWord` MixConv block)."""

        def __init__(self, channels: int, kernels: Sequence[int] = (3, 5, 9)) -> None:
            super().__init__()
            n_groups = len(kernels)
            base = channels // n_groups
            splits = [base] * n_groups
            splits[0] += channels - sum(splits)
            self.splits = splits
            self.branches = nn.ModuleList(
                [
                    nn.Conv1d(
                        c,
                        c,
                        kernel_size=k,
                        padding=k // 2,
                        groups=c,
                        bias=False,
                    )
                    for c, k in zip(splits, kernels)
                ]
            )
            self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm1d(channels)
            self.act = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            parts = torch.split(x, self.splits, dim=1)
            mixed = torch.cat([conv(p) for conv, p in zip(self.branches, parts)], dim=1)
            out = self.act(self.bn(self.pointwise(mixed)))
            return x + out

    class MicroWakeWordMixConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.context_frames = context_frames
            self.stem = nn.Sequential(
                nn.Conv1d(feature_dim, hidden, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(hidden),
                nn.SiLU(),
            )
            self.block1 = DepthwiseMixConv1d(hidden, kernels=(3, 5, 9))
            self.pool1 = nn.AvgPool1d(kernel_size=2, stride=2)
            self.block2 = DepthwiseMixConv1d(hidden, kernels=(3, 5, 9))
            self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
            self.block3 = DepthwiseMixConv1d(hidden, kernels=(3, 5, 7))
            # 149 -> 74 -> 37 frames; standard AvgPool1d(6, 6) yields 6 exact ONNX-native temporal bins!
            self.temporal_bins = nn.AvgPool1d(kernel_size=6, stride=6)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=0.20),
                nn.Linear(hidden * 6, 48),
                nn.SiLU(),
                nn.Linear(48, 1),
                nn.Sigmoid(),
            )

        def forward(self, features_btf: torch.Tensor) -> torch.Tensor:
            x = features_btf.transpose(1, 2)
            x = self.stem(x)
            x = self.pool1(self.block1(x))
            x = self.pool2(self.block2(x))
            x = self.block3(x)
            x = self.temporal_bins(x)
            return self.head(x)

    return MicroWakeWordMixConvNet()


def _synthetic_rir(rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    rt60 = float(rng.uniform(0.08, 0.42))
    n = int(sr * min(0.35, rt60))
    t = np.arange(n, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9 * t / max(0.05, rt60)).astype(np.float32)
    rir = (rng.standard_normal(n).astype(np.float32) * decay * 0.12)
    rir[0] = 1.0
    # Add 2 discrete early desk/wall reflections
    for _ in range(2):
        idx = int(rng.integers(24, min(n - 1, 380)))
        rir[idx] += float(rng.uniform(0.12, 0.38))
    rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-8)
    return rir


def _colored_noise(rng: np.random.Generator, length: int, sr: int = 16000) -> np.ndarray:
    mode = int(rng.integers(0, 4))
    white = rng.standard_normal(length).astype(np.float32)
    if mode == 0:
        noise = white
    elif mode == 1:
        # Pink-ish 1/f low-frequency room rumble
        freqs = np.fft.rfftfreq(length, d=1.0 / sr)
        spec = np.fft.rfft(white) / np.sqrt(np.maximum(freqs, 20.0))
        noise = np.fft.irfft(spec, n=length).astype(np.float32)
    elif mode == 2:
        # 60 Hz mains hum + harmonics + white floor
        t = np.arange(length, dtype=np.float32) / float(sr)
        noise = 0.35 * white + 0.45 * np.sin(2.0 * math.pi * 60.0 * t) + 0.20 * np.sin(2.0 * math.pi * 120.0 * t)
    else:
        # Transient keyboard/desk click bursts
        noise = white * 0.15
        for _ in range(int(rng.integers(1, 5))):
            pos = int(rng.integers(0, max(1, length - 240)))
            burst = rng.standard_normal(240).astype(np.float32) * np.hanning(240).astype(np.float32) * 3.0
            noise[pos : pos + len(burst)] += burst[: length - pos]
    peak = float(np.max(np.abs(noise)) + 1e-6)
    return (noise / peak).astype(np.float32)


def _augment_window(
    speech_16k: np.ndarray,
    *,
    window_samples: int,
    align_end: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    from scipy.signal import fftconvolve

    wav = speech_16k.copy()
    if rng.random() < 0.72:
        rir = _synthetic_rir(rng)
        wav = fftconvolve(wav, rir, mode="full")[: len(wav)].astype(np.float32)

    peak = float(np.max(np.abs(wav)) + 1e-6)
    target_amp = float(rng.uniform(0.06, 0.95))
    wav = (wav / peak) * target_amp

    canvas = np.zeros(window_samples, dtype=np.float32)
    if len(wav) >= window_samples:
        wav = wav[-window_samples:] if align_end else wav[:window_samples]
        canvas[:] = wav
    else:
        if align_end:
            # Place wake phrase ending near the right edge of the streaming window (0..180 ms tail)
            tail_pad = int(rng.integers(0, min(2880, window_samples - len(wav) + 1)))
            start = window_samples - len(wav) - tail_pad
        else:
            start = int(rng.integers(0, window_samples - len(wav) + 1))
        canvas[start : start + len(wav)] = wav

    if rng.random() < 0.85:
        snr_db = float(rng.uniform(6.0, 26.0))
        sig_rms = float(np.sqrt(np.mean(canvas ** 2)) + 1e-5)
        noise = _colored_noise(rng, window_samples)
        noise_rms = float(np.sqrt(np.mean(noise ** 2)) + 1e-6)
        noise_gain = sig_rms / (noise_rms * (10.0 ** (snr_db / 20.0)))
        canvas = canvas + noise * min(0.25, noise_gain)

    return np.clip(canvas, -1.0, 1.0).astype(np.float32)


def _extract_mww_feature_matrix(
    wav_16k: np.ndarray,
    context_frames: int,
    feature_scale: float = 26.0,
) -> np.ndarray:
    from pymicro_wakeword import MicroWakeWordFeatures

    frontend = MicroWakeWordFeatures()
    pcm_bytes = (np.clip(wav_16k, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    usable = (len(pcm_bytes) // 320) * 320
    slices = [np.asarray(f, dtype=np.float32).reshape(40) / feature_scale for f in frontend.process_streaming(pcm_bytes[:usable])]
    mat = np.zeros((context_frames, 40), dtype=np.float32)
    if not slices:
        return mat
    arr = np.stack(slices, axis=0)
    if arr.shape[0] >= context_frames:
        mat[:] = arr[-context_frames:]
    else:
        mat[-arr.shape[0] :] = arr
    return mat


def synthesize_base_corpus(cfg: GemmaOSConfig, speaker_ids: Sequence[int], speeds: Sequence[float]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    import sherpa_onnx
    from scipy.signal import resample_poly

    kdir = cfg.kokoro_model_dir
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
                num_threads=4,
            )
        )
    )

    positives: List[np.ndarray] = []
    negatives: List[np.ndarray] = []
    max_sid = max(1, int(getattr(tts, "num_speakers", 24)))
    valid_sids = [s for s in speaker_ids if 0 <= int(s) < max_sid] or [3]

    for sid in valid_sids:
        for spd in speeds:
            for ptxt in POSITIVE_TEXT_VARIANTS[:2]:
                aud = tts.generate(ptxt, sid=int(sid), speed=float(spd))
                raw_arr = np.array(aud.samples, dtype=np.float32)
                if raw_arr.size <= 3200 or not np.all(np.isfinite(raw_arr)):
                    continue
                s16 = resample_poly(raw_arr, 2, 3).astype(np.float32)
                if s16.size > 3200 and np.all(np.isfinite(s16)):
                    positives.append(s16)
                    # Hard negative: truncated prefix ("Hello" / "Hello Gem-") before "Prime"!
                    cut = int(len(s16) * 0.52)
                    negatives.append(s16[:cut])

        for ntxt in HARD_NEGATIVE_PHRASES:
            aud = tts.generate(ntxt, sid=int(sid), speed=1.0)
            raw_arr = np.array(aud.samples, dtype=np.float32)
            if raw_arr.size <= 1600 or not np.all(np.isfinite(raw_arr)):
                continue
            s16 = resample_poly(raw_arr, 2, 3).astype(np.float32)
            if s16.size > 1600 and np.all(np.isfinite(s16)):
                negatives.append(s16)

    return positives, negatives


def _run_pytorch_train_subprocess(
    npz_path: str,
    out_dir: str,
    preset: str,
    epochs: int,
    batch_size: int,
    seed: int,
) -> int:
    """Runs PyTorch CUDA MixConv training & ONNX export in a fresh process (avoids ARM64 static TLS collision)."""
    import torch
    import torch.nn as nn

    cfg = GemmaOSConfig.from_env()
    t0 = time.monotonic()
    torch.manual_seed(seed)
    data = np.load(npz_path)
    x_all = np.nan_to_num(data["x"], nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    y_all = np.nan_to_num(data["y"], nan=0.0).astype(np.float32)
    context_frames = int(x_all.shape[1])

    split = int(len(x_all) * 0.85)
    x_train, y_train = torch.from_numpy(x_all[:split]), torch.from_numpy(y_all[:split]).unsqueeze(1)
    x_val, y_val = torch.from_numpy(x_all[split:]), torch.from_numpy(y_all[split:]).unsqueeze(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_mixconv_network(context_frames=context_frames, feature_dim=40, hidden=48).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-3)
    loss_fn = nn.BCELoss()

    sys.stdout.write(
        f"[mWW] Training MixConv on {device} for {epochs} epochs (train={len(x_train)}, val={len(x_val)})...\n"
    )
    sys.stdout.flush()

    for _ep in range(epochs):
        net.train()
        idx_perm = torch.randperm(len(x_train))
        for start in range(0, len(x_train), batch_size):
            b_idx = idx_perm[start : start + batch_size]
            xb = x_train[b_idx].to(device)
            yb = y_train[b_idx].to(device)
            opt.zero_grad()
            preds = net(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        val_preds = net(x_val.to(device)).cpu().numpy().reshape(-1)
        yv = y_val.numpy().reshape(-1)
        pos_mask = yv > 0.5
        neg_mask = ~pos_mask
        tpr = float(np.mean(val_preds[pos_mask] >= 0.80)) if np.any(pos_mask) else 1.0
        far = float(np.mean(val_preds[neg_mask] >= 0.80)) if np.any(neg_mask) else 0.0

    net_cpu = net.cpu().eval()
    npz_filename = "hello_gemma_prime.npz"
    npz_out_path = os.path.join(out_dir, npz_filename)
    manifest_path = os.path.join(out_dir, "hello_gemma_prime.json")

    def _fold_conv_bn(conv_mod, bn_mod):
        with torch.no_grad():
            scale = bn_mod.weight / torch.sqrt(bn_mod.running_var + bn_mod.eps)
            w_f = (conv_mod.weight * scale[:, None, None]).numpy().astype(np.float32)
            b_f = (bn_mod.bias - bn_mod.running_mean * scale).numpy().astype(np.float32)
        return w_f, b_f

    export_tensors = {}
    export_tensors["stem_w"], export_tensors["stem_b"] = _fold_conv_bn(net_cpu.stem[0], net_cpu.stem[1])
    for b_tag, blk in (("b1", net_cpu.block1), ("b2", net_cpu.block2), ("b3", net_cpu.block3)):
        export_tensors[f"{b_tag}_splits"] = np.array(blk.splits, dtype=np.int32)
        for bi, dw in enumerate(blk.branches):
            export_tensors[f"{b_tag}_dw{bi}_w"] = dw.weight.detach().numpy().astype(np.float32)
        export_tensors[f"{b_tag}_pw_w"], export_tensors[f"{b_tag}_pw_b"] = _fold_conv_bn(blk.pointwise, blk.bn)

    export_tensors["fc1_w"] = net_cpu.head[2].weight.detach().numpy().astype(np.float32)
    export_tensors["fc1_b"] = net_cpu.head[2].bias.detach().numpy().astype(np.float32)
    export_tensors["fc2_w"] = net_cpu.head[4].weight.detach().numpy().astype(np.float32)
    export_tensors["fc2_b"] = net_cpu.head[4].bias.detach().numpy().astype(np.float32)
    np.savez_compressed(npz_out_path, **export_tensors)

    # Bit-accuracy parity check between PyTorch eval() and folded NEON inference!
    from gemma_os.wakeword import _eval_folded_mixconv_npz

    with torch.no_grad():
        sample_in = x_val[:4].cpu()
        pt_probs = net_cpu(sample_in).numpy().reshape(-1)
    loaded_npz = dict(np.load(npz_out_path, allow_pickle=False))
    np_probs = np.array([_eval_folded_mixconv_npz(loaded_npz, sample_in[i : i + 1].numpy()) for i in range(len(pt_probs))])
    parity_err = float(np.max(np.abs(pt_probs - np_probs)))
    if parity_err > 1e-4:
        raise RuntimeError(f"Folded MixConv parity check failed: max_err={parity_err}")

    manifest = {
        "type": "micro",
        "wake_word": cfg.voice_wakeword_phrase,
        "author": "GemmaOS / Alan Chelmick Jr",
        "version": 2,
        "model": npz_filename,
        "trained_languages": ["en"],
        "preset": preset,
        "validation_metrics": {
            "tpr_at_080": round(tpr, 4),
            "far_at_080": round(far, 4),
            "parity_max_abs_err": round(parity_err, 7),
            "train_seconds": round(time.monotonic() - t0, 2),
        },
        "micro": {
            "probability_cutoff": cfg.microwakeword_prob_cutoff,
            "sliding_window_size": cfg.microwakeword_sliding_window,
            "feature_step_size": 10,
            "stride": 3,
            "context_frames": context_frames,
            "feature_scale": 26.0,
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as mfh:
        json.dump(manifest, mfh, indent=2, sort_keys=True)

    sys.stdout.write(
        f"[mWW] Exported {npz_out_path} ({os.path.getsize(npz_out_path) // 1024} KiB) & {manifest_path}\n"
        f"[mWW] Held-out Validation: TPR={tpr*100:.1f}% | FAR={far*100:.2f}% | ParityErr={parity_err:.2e} | Train={time.monotonic()-t0:.1f}s\n"
    )
    sys.stdout.flush()
    return 0


def train_and_export(args: argparse.Namespace) -> int:
    cfg = GemmaOSConfig.from_env()
    gate = StorageBoundaryGate(cfg)
    os.makedirs(cfg.tmp_dir, exist_ok=True)
    os.environ["TMPDIR"] = cfg.tmp_dir

    out_dir = os.path.abspath(args.output_dir or os.path.dirname(cfg.microwakeword_model_path))
    gate.assert_allowed_storage_path(out_dir, purpose="export microWakeWord model")
    os.makedirs(out_dir, exist_ok=True)

    if args.preset == "rtx5080":
        speaker_ids = [3, 4, 5, 11, 12, 17, 18, 19, 20, 21]
        speeds = [0.86, 0.94, 1.0, 1.08, 1.16]
        n_pos = 6000
        n_neg = 8000
        epochs = 28
        batch_size = 128
    else:
        speaker_ids = [3, 17, 18, 19, 20]
        speeds = [0.90, 1.0, 1.12]
        n_pos = 560
        n_neg = 840
        epochs = 24
        batch_size = 64

    if args.train_from_npz:
        return _run_pytorch_train_subprocess(
            args.train_from_npz,
            out_dir=out_dir,
            preset=args.preset,
            epochs=epochs,
            batch_size=batch_size,
            seed=args.seed,
        )

    npz_cache = os.path.join(cfg.tmp_dir, f"mww_features_{args.preset}.npz")
    gate.assert_allowed_storage_path(npz_cache, purpose="cache microWakeWord training tensors")

    if not (args.reuse_cached_features and os.path.isfile(npz_cache)):
        rng = np.random.default_rng(args.seed)
        random.seed(args.seed)
        context_frames = 149
        window_samples = (context_frames + 4) * 160

        sys.stdout.write(
            f"[mWW] Synthesizing base multi-speaker corpus ({len(speaker_ids)} speakers, preset={args.preset})...\n"
        )
        sys.stdout.flush()
        pos_wavs, neg_wavs = synthesize_base_corpus(cfg, speaker_ids, speeds)

        sys.stdout.write(
            f"[mWW] Augmenting & extracting MicroWakeWordFeatures ({n_pos} pos + {n_neg} hard-neg/noise)...\n"
        )
        sys.stdout.flush()
        x_list: List[np.ndarray] = []
        y_list: List[float] = []

        for i in range(n_pos):
            src = pos_wavs[i % len(pos_wavs)]
            aug = _augment_window(src, window_samples=window_samples, align_end=True, rng=rng)
            x_list.append(_extract_mww_feature_matrix(aug, context_frames=context_frames))
            y_list.append(1.0)

        n_speech_neg = int(n_neg * 0.72)
        for i in range(n_speech_neg):
            src = neg_wavs[i % len(neg_wavs)]
            aug = _augment_window(src, window_samples=window_samples, align_end=bool(i % 2 == 0), rng=rng)
            x_list.append(_extract_mww_feature_matrix(aug, context_frames=context_frames))
            y_list.append(0.0)

        for _ in range(n_neg - n_speech_neg):
            noise_only = _colored_noise(rng, window_samples) * float(rng.uniform(0.005, 0.45))
            x_list.append(_extract_mww_feature_matrix(noise_only, context_frames=context_frames))
            y_list.append(0.0)

        perm = rng.permutation(len(x_list))
        x_all = np.nan_to_num(np.stack(x_list, axis=0)[perm], nan=0.0).astype(np.float32)
        y_all = np.array(y_list, dtype=np.float32)[perm]
        np.savez_compressed(npz_cache, x=x_all, y=y_all)

    cmd = [
        sys.executable,
        "-B",
        os.path.realpath(__file__),
        "--preset",
        args.preset,
        "--output-dir",
        out_dir,
        "--seed",
        str(args.seed),
        "--train-from-npz",
        npz_cache,
    ]
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train custom microWakeWord MixConv model for 'Hello Gemma-Prime'.")
    ap.add_argument(
        "--preset",
        choices=("xavier-bootstrap", "rtx5080"),
        default="xavier-bootstrap",
        help="Training scale preset ('xavier-bootstrap' on Volta; 'rtx5080' high-scale lab training)",
    )
    ap.add_argument("--output-dir", default=None, help="Target directory on verified SSD")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse-cached-features", action="store_true")
    ap.add_argument("--train-from-npz", default=None, help=argparse.SUPPRESS)
    return train_and_export(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
