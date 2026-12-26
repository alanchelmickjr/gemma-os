"""Streaming Acoustic Wakeword Engine (microWakeWord MixConv + Sherpa-ONNX Zipformer KWS).

Implements Section 2 of docs/MICROWAKEWORD_AND_STT_ARCHITECTURE.md:
- Tier 1 (`MicroWakeWordDetector`): Runs the exact TFLite Micro 40-channel 10 ms PCAN/AGC
  audio frontend (`pymicro_wakeword.MicroWakeWordFeatures`) into a streaming causal MixConv
  wake-word model (`.onnx` via `onnxruntime` on JetPack 5 ARM64, or `.tflite` via
  `pymicro_wakeword.MicroWakeWord` when native `libtensorflowlite_c` matches host arch),
  with sliding-window probability smoothing and refractory cooldown.
- Tier 2 (`SherpaZipformerKwsDetector`): Zero-training open-vocabulary streaming acoustic
  BPE keyword spotter (`sherpa-onnx-kws-zipformer-gigaspeech-3.3M`, FP32 stateless decoder +
  INT8 streaming encoder/joiner) encoding `"Hello Gemma-Prime"` and phonetic variants.
- `HybridAcousticWakeWordEngine`: Coordinates streaming frame-by-frame detection at <1.5%
  CPU on pinned real-time cores so background room chatter never triggers full ASR decoding.
"""

import collections
import json
import os
import re
import statistics
import time
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate


@dataclass(frozen=True)
class WakeDetectionEvent:
    backend: str
    phrase: str
    score: float
    timestamp_mono: float


def parse_cpu_core_set(spec: str) -> List[int]:
    """Parses a core list/range string like '4,5' or '0-3,6' into sorted unique core IDs."""
    cores = set()
    for raw_part in (spec or "").split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                lo, hi = hi, lo
            for c in range(lo, hi + 1):
                if c >= 0:
                    cores.add(c)
        else:
            c = int(part)
            if c >= 0:
                cores.add(c)
    return sorted(cores)


def list_online_host_cpus() -> List[int]:
    """Returns all online host CPU IDs (unaffected by narrowed current thread affinity)."""
    sysfs_online = "/sys/devices/system/cpu/online"
    if os.path.isfile(sysfs_online):
        try:
            with open(sysfs_online, "r", encoding="utf-8") as fh:
                parsed = parse_cpu_core_set(fh.read().strip())
            if parsed:
                return parsed
        except (OSError, ValueError):
            pass
    return list(range(max(1, os.cpu_count() or 8)))


def apply_thread_or_process_affinity(core_spec: str, *, pid_or_tid: int = 0) -> List[int]:
    """Pins a Linux PID or native thread TID (`threading.get_native_id()`) to `core_spec` best-effort."""
    if not hasattr(os, "sched_setaffinity"):
        return []
    cores = parse_cpu_core_set(core_spec)
    if not cores:
        return []
    try:
        online = set(list_online_host_cpus())
        valid = [c for c in cores if c in online] or cores
        os.sched_setaffinity(pid_or_tid, set(valid))
        return sorted(os.sched_getaffinity(pid_or_tid))
    except (OSError, ValueError):
        return []


def compute_non_safety_stt_cores(cfg: GemmaOSConfig) -> List[int]:
    """Returns non-safety cores eligible for high-priority STT precedence (never touching safety cores)."""
    safety = set(parse_cpu_core_set(cfg.safety_reserved_cpu_cores))
    online = set(list_online_host_cpus())
    wanted = [c for c in parse_cpu_core_set(cfg.voice_stt_precedence_cores) if c in online and c not in safety]
    if wanted:
        return wanted
    fallback = [c for c in parse_cpu_core_set(cfg.voice_asr_cpu_cores) if c in online and c not in safety]
    return fallback or sorted(online - safety) or sorted(online)


def compute_background_yield_cores(cfg: GemmaOSConfig) -> List[int]:
    """Returns background non-safety cores strictly excluding safety cores (0,1) AND wakeword L2 cores (4,5)."""
    safety = set(parse_cpu_core_set(cfg.safety_reserved_cpu_cores))
    wake_l2 = set(parse_cpu_core_set(cfg.voice_asr_cpu_cores))
    online = set(list_online_host_cpus())
    yield_cores = sorted(c for c in online if c not in safety and c not in wake_l2)
    if yield_cores:
        return yield_cores
    non_safety = sorted(c for c in online if c not in safety)
    return non_safety or sorted(online)


def is_voice_precedence_active(cfg: GemmaOSConfig) -> Tuple[bool, str]:
    """Fast (<0.1 ms) check returning `(voice_active_unmuted, phase)` from SSD IPC state."""
    pid_file = os.path.join(cfg.data_dir, "voice_daemon.pid")
    if not os.path.isfile(pid_file):
        return False, "OFF"
    try:
        with open(pid_file, "r", encoding="utf-8") as fh:
            pid = int(fh.read().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False, "OFF"

    muted = False
    ctrl_file = os.path.join(cfg.data_dir, "voice_control.json")
    if os.path.isfile(ctrl_file):
        try:
            with open(ctrl_file, "r", encoding="utf-8") as cfh:
                muted = bool(json.load(cfh).get("muted", False))
        except (OSError, ValueError):
            pass
    if muted:
        return False, "MUTED"

    phase = "WAKE_STANDBY"
    state_file = os.path.join(cfg.data_dir, "voice_state.json")
    if os.path.isfile(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as sfh:
                st = json.load(sfh)
            if bool(st.get("muted", False)):
                return False, "MUTED"
            phase = str(st.get("phase") or phase).upper()
        except (OSError, ValueError):
            pass
    if phase in ("OFF", "MUTED"):
        return False, phase
    return True, phase


def make_background_yield_preexec(cfg: GemmaOSConfig):
    """Returns a subprocess preexec_fn yielding wakeword & safety cores + lowering nice when Voice is ON."""
    if os.name != "posix":
        return None
    active, _ = is_voice_precedence_active(cfg)
    if not active:
        return None
    bg_cores = set(compute_background_yield_cores(cfg)) if cfg.cpu_pinning_enabled else set()
    target_nice = max(1, int(cfg.voice_background_nice))

    def _preexec() -> None:
        try:
            cur = os.nice(0)
            if cur < target_nice:
                os.nice(target_nice - cur)
        except OSError:
            pass
        if bg_cores and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, bg_cores)
            except OSError:
                pass

    return _preexec


def build_wake_bpe_phrases(wake_phrase: str) -> List[str]:
    """Expands wake_phrase into uppercase English BPE spellings including Gemma-Prime homophones."""
    words = [w.upper() for w in re.findall(r"[A-Za-z]+", wake_phrase or "")]
    if not words:
        return ["HELLO GEMMA PRIME"]
    canonical = " ".join(words)
    collapsed = "".join(words)
    if collapsed == "HELLOGEMMAPRIME":
        return [
            "HELLO GEMMA PRIME",
            "HELLO JEMMA PRIME",
            "HELLO JIMMA PRIME",
            "HELLO GEMA PRIME",
        ]
    return [canonical]


def _eval_folded_mixconv_npz(weights: Dict[str, Any], features_1tf: Any) -> float:
    """Evaluates folded causal MixConv wake-word weights (`allow_pickle=False` `.npz`) in <0.2 ms NEON."""
    import numpy as np

    def _silu(z: Any) -> Any:
        zc = np.clip(z, -30.0, 30.0)
        return z / (1.0 + np.exp(-zc))

    def _conv1d_full(x_ct: Any, w_oik: Any, b_o: Any) -> Any:
        k = w_oik.shape[2]
        pad = k // 2
        xp = np.pad(x_ct, ((0, 0), (pad, pad)), mode="constant") if pad > 0 else x_ct
        t_len = x_ct.shape[1]
        acc = b_o[:, None].copy() + np.zeros((w_oik.shape[0], t_len), dtype=np.float32)
        for di in range(k):
            acc += w_oik[:, :, di] @ xp[:, di : di + t_len]
        return acc

    def _depthwise_1d(x_ct: Any, w_c1k: Any) -> Any:
        k = w_c1k.shape[2]
        pad = k // 2
        xp = np.pad(x_ct, ((0, 0), (pad, pad)), mode="constant") if pad > 0 else x_ct
        t_len = x_ct.shape[1]
        acc = np.zeros_like(x_ct)
        for di in range(k):
            acc += w_c1k[:, 0, di : di + 1] * xp[:, di : di + t_len]
        return acc

    def _mixblock(x_ct: Any, prefix: str) -> Any:
        splits = [int(s) for s in weights[f"{prefix}_splits"]]
        parts = []
        off = 0
        for bi, sp_len in enumerate(splits):
            sub = x_ct[off : off + sp_len, :]
            parts.append(_depthwise_1d(sub, weights[f"{prefix}_dw{bi}_w"]))
            off += sp_len
        mixed = np.concatenate(parts, axis=0)
        pw = (weights[f"{prefix}_pw_w"][:, :, 0] @ mixed) + weights[f"{prefix}_pw_b"][:, None]
        return x_ct + _silu(pw)

    def _avgpool1d(x_ct: Any, k: int) -> Any:
        usable = (x_ct.shape[1] // k) * k
        return x_ct[:, :usable].reshape(x_ct.shape[0], usable // k, k).mean(axis=2)

    # features_1tf: [1, T=149, 40] -> [40, T]
    x = np.asarray(features_1tf[0], dtype=np.float32).T
    x = _silu(_conv1d_full(x, weights["stem_w"], weights["stem_b"]))
    x = _avgpool1d(_mixblock(x, "b1"), 2)
    x = _avgpool1d(_mixblock(x, "b2"), 2)
    x = _mixblock(x, "b3")
    x = _avgpool1d(x, 6)
    flat = x.reshape(-1)
    h = _silu(weights["fc1_w"] @ flat + weights["fc1_b"])
    logit = float((weights["fc2_w"] @ h + weights["fc2_b"]).reshape(-1)[0])
    logit_c = max(-30.0, min(30.0, logit))
    return float(1.0 / (1.0 + np.exp(-logit_c)))


class MicroWakeWordDetector:
    """Streaming `microWakeWord` detector using `MicroWakeWordFeatures` (10 ms 40-ch PCAN) + NPZ/ONNX/TFLite."""

    def __init__(
        self,
        manifest_or_model_path: str,
        *,
        probability_cutoff: Optional[float] = None,
        sliding_window_size: Optional[int] = None,
        refractory_seconds: float = 1.8,
    ) -> None:
        from pymicro_wakeword import MicroWakeWordFeatures

        self.manifest_path = manifest_or_model_path
        self.refractory_seconds = max(0.2, float(refractory_seconds))
        self._last_trigger_mono = -1e9

        manifest: Dict[str, Any] = {}
        base_dir = os.path.dirname(os.path.abspath(manifest_or_model_path))
        if manifest_or_model_path.endswith(".json"):
            with open(manifest_or_model_path, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
            micro_cfg = manifest.get("micro") or {}
            rel_model = str(manifest.get("onnx_model") or manifest.get("model") or "")
            model_file = os.path.join(base_dir, rel_model)
            default_cutoff = float(micro_cfg.get("probability_cutoff", 0.82))
            default_win = int(micro_cfg.get("sliding_window_size", 5))
            self.stride = max(1, int(micro_cfg.get("stride", 3)))
            self.context_frames = max(self.stride, int(micro_cfg.get("context_frames", 149)))
            self.feature_scale = float(micro_cfg.get("feature_scale", 26.0))
            self.wake_word = str(manifest.get("wake_word") or "Hello Gemma-Prime")
        else:
            model_file = manifest_or_model_path
            default_cutoff = 0.82
            default_win = 5
            self.stride = 3
            self.context_frames = 149
            self.feature_scale = 26.0
            self.wake_word = "Hello Gemma-Prime"

        if not os.path.isfile(model_file):
            raise FileNotFoundError(f"microWakeWord model weight file not found: {model_file}")

        self.model_file = model_file
        self.probability_cutoff = (
            float(probability_cutoff) if probability_cutoff is not None else default_cutoff
        )
        self.sliding_window_size = max(
            1, int(sliding_window_size) if sliding_window_size is not None else default_win
        )

        self._frontend = MicroWakeWordFeatures()
        self._pcm_remainder = bytearray()
        self._probs: Deque[float] = collections.deque(maxlen=self.sliding_window_size)
        self._steps_since_eval = 0
        self._onnx_session: Any = None
        self._npz_weights: Optional[Dict[str, Any]] = None
        self._tflite_mww: Any = None
        self._ring: Any = None

        if model_file.endswith(".npz"):
            import numpy as np

            with np.load(model_file, allow_pickle=False) as archive:
                self._npz_weights = {k: archive[k] for k in archive.files}
            self._ring = np.zeros((1, self.context_frames, 40), dtype=np.float32)
            self.runtime_kind = "microwakeword-mixconv"
        elif model_file.endswith(".onnx"):
            import numpy as np
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            self._onnx_session = ort.InferenceSession(
                model_file,
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            in_shape = self._onnx_session.get_inputs()[0].shape
            if len(in_shape) == 3 and isinstance(in_shape[1], int) and in_shape[1] > 0:
                self.context_frames = int(in_shape[1])
            self._input_name = self._onnx_session.get_inputs()[0].name
            self._ring = np.zeros((1, self.context_frames, 40), dtype=np.float32)
            self.runtime_kind = "microwakeword-onnx"
        elif model_file.endswith(".tflite"):
            from pymicro_wakeword import MicroWakeWord

            if manifest_or_model_path.endswith(".json"):
                self._tflite_mww = MicroWakeWord.from_config(manifest_or_model_path)
            else:
                raise ValueError("TFLite microWakeWord requires a .json manifest file")
            self._tflite_mww.probability_cutoff = self.probability_cutoff
            self.runtime_kind = "microwakeword-tflite"
        else:
            raise ValueError(f"Unsupported microWakeWord model extension: {model_file}")

    def reset(self) -> None:
        import numpy as np

        self._frontend.reset()
        self._pcm_remainder.clear()
        self._probs.clear()
        self._steps_since_eval = 0
        if self._ring is not None:
            self._ring = np.zeros((1, self.context_frames, 40), dtype=np.float32)
        if self._tflite_mww is not None:
            self._tflite_mww.reset()

    def process_pcm_s16le(self, pcm_bytes: bytes) -> Tuple[bool, float]:
        """Streams 16 kHz mono S16_LE bytes; returns `(triggered, peak_sliding_probability)`."""
        import numpy as np

        if not pcm_bytes:
            return False, 0.0
        self._pcm_remainder.extend(pcm_bytes)
        # MicroWakeWordFeatures operates on 10 ms slices (160 int16 samples = 320 bytes)
        usable = (len(self._pcm_remainder) // 320) * 320
        if usable == 0:
            return False, 0.0
        chunk = bytes(self._pcm_remainder[:usable])
        del self._pcm_remainder[:usable]

        peak_prob = 0.0
        triggered = False
        now_mono = time.monotonic()

        for feat in self._frontend.process_streaming(chunk):
            if self._tflite_mww is not None:
                prob = float(self._tflite_mww.process_streaming_prob(feat) or 0.0)
                peak_prob = max(peak_prob, prob)
                if prob > self.probability_cutoff and (now_mono - self._last_trigger_mono) >= self.refractory_seconds:
                    self._last_trigger_mono = now_mono
                    self._probs.clear()
                    triggered = True
                continue

            # Streaming causal MixConv path (folded NEON .npz or ONNXRuntime)
            slice_f32 = np.asarray(feat, dtype=np.float32).reshape(1, 40) / self.feature_scale
            self._ring[0, :-1, :] = self._ring[0, 1:, :]
            self._ring[0, -1:, :] = slice_f32
            self._steps_since_eval += 1
            if self._steps_since_eval < self.stride:
                continue
            self._steps_since_eval = 0

            if self._npz_weights is not None:
                raw_prob = _eval_folded_mixconv_npz(self._npz_weights, self._ring)
            else:
                out = self._onnx_session.run(None, {self._input_name: self._ring})[0]
                raw_val = float(np.asarray(out).reshape(-1)[0])
                if raw_val < 0.0 or raw_val > 1.0:
                    raw_prob = float(1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, raw_val)))))
                else:
                    raw_prob = raw_val

            self._probs.append(raw_prob)
            if len(self._probs) < self.sliding_window_size:
                continue
            mean_prob = float(statistics.mean(self._probs))
            peak_prob = max(peak_prob, mean_prob)
            if (
                mean_prob > self.probability_cutoff
                and (now_mono - self._last_trigger_mono) >= self.refractory_seconds
            ):
                self._last_trigger_mono = now_mono
                self._probs.clear()
                self._ring.fill(0.0)
                triggered = True

        return triggered, round(peak_prob, 4)


class SherpaZipformerKwsDetector:
    """Streaming open-vocabulary acoustic KeywordSpotter (`sherpa-onnx-kws-zipformer-gigaspeech-3.3M`)."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        *,
        refractory_seconds: float = 1.8,
    ) -> None:
        import sentencepiece as spm
        import sherpa_onnx

        self.cfg = cfg
        self.refractory_seconds = max(0.2, float(refractory_seconds))
        self._last_trigger_mono = -1e9

        kdir = cfg.kws_model_dir
        tokens_path = os.path.join(kdir, "tokens.txt")
        bpe_path = os.path.join(kdir, "bpe.model")
        encoder_path = os.path.join(kdir, "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
        # Transducer stateless embedding decoder MUST use FP32 `.onnx`, not `.int8.onnx`
        decoder_path = os.path.join(kdir, "decoder-epoch-12-avg-2-chunk-16-left-64.onnx")
        joiner_path = os.path.join(kdir, "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx")

        for req in (tokens_path, bpe_path, encoder_path, decoder_path, joiner_path):
            if not os.path.isfile(req):
                raise FileNotFoundError(f"Zipformer KWS artifact missing: {req}")

        valid_tokens = set()
        with open(tokens_path, "r", encoding="utf-8") as tfh:
            for ln in tfh:
                parts = ln.strip().split()
                if parts:
                    valid_tokens.add(parts[0])

        sp = spm.SentencePieceProcessor()
        sp.load(bpe_path)

        gate = StorageBoundaryGate(cfg)
        os.makedirs(cfg.tmp_dir, exist_ok=True)
        label = re.sub(r"[^A-Za-z0-9_]+", "_", cfg.voice_wakeword_phrase.strip().upper()).strip("_") or "WAKEWORD"
        kw_path = os.path.join(cfg.tmp_dir, f"gemma_kws_keywords_{label.lower()}.txt")
        tmp_kw_path = f"{kw_path}.{os.getpid()}.tmp"
        gate.assert_allowed_storage_path(kw_path, purpose="write KWS BPE keywords file")

        lines_written = 0
        with open(tmp_kw_path, "w", encoding="utf-8") as kfh:
            for variant in build_wake_bpe_phrases(cfg.voice_wakeword_phrase):
                pieces = sp.encode(variant, out_type=str)
                if pieces and all(p in valid_tokens for p in pieces):
                    bpe_seq = " ".join(pieces)
                    kfh.write(
                        f"{bpe_seq} :{cfg.kws_keywords_score:.2f} "
                        f"#{cfg.kws_keywords_threshold:.2f} @{label}\n"
                    )
                    lines_written += 1

        if lines_written == 0:
            if os.path.exists(tmp_kw_path):
                os.remove(tmp_kw_path)
            raise ValueError(f"Could not encode wake phrase '{cfg.voice_wakeword_phrase}' into KWS BPE tokens")
        os.replace(tmp_kw_path, kw_path)

        self.keywords_file = kw_path
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=tokens_path,
            encoder=encoder_path,
            decoder=decoder_path,
            joiner=joiner_path,
            keywords_file=kw_path,
            num_threads=1,
            sample_rate=cfg.asr_sample_rate_hz,
            provider="cpu",
        )
        self._stream = self._kws.create_stream()

    def reset(self) -> None:
        self._stream = self._kws.create_stream()

    def process_float32_16k(self, samples_16k: Sequence[float]) -> bool:
        """Feeds 16 kHz float32 [-1, 1] audio into streaming Zipformer KWS; returns True on hit."""
        self._stream.accept_waveform(self.cfg.asr_sample_rate_hz, samples_16k)
        triggered = False
        now_mono = time.monotonic()
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            res = self._kws.get_result(self._stream).strip()
            if res:
                self._kws.reset_stream(self._stream)
                if (now_mono - self._last_trigger_mono) >= self.refractory_seconds:
                    self._last_trigger_mono = now_mono
                    triggered = True
        return triggered

    def flush_tail_check(self) -> bool:
        """Flushes 0.48s zero tail-padding at VAD utterance end so fast wake-phrases decode immediately."""
        import numpy as np

        tail = np.zeros(int(self.cfg.asr_sample_rate_hz * 0.48), dtype=np.float32)
        hit = self.process_float32_16k(tail)
        self.reset()
        return hit


class HybridAcousticWakeWordEngine:
    """Combines custom `microWakeWord` MixConv + streaming `Zipformer KWS` with shared refractory gating."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        *,
        mww_detector: Optional[MicroWakeWordDetector] = None,
        kws_detector: Optional[SherpaZipformerKwsDetector] = None,
    ) -> None:
        self.cfg = cfg
        self.mww: Optional[MicroWakeWordDetector] = mww_detector
        self.kws: Optional[SherpaZipformerKwsDetector] = kws_detector
        self.refractory_seconds = 1.6
        self._last_event_mono = -1e9

        mode = cfg.wakeword_backend
        if mww_detector is None and mode in ("auto", "microwakeword"):
            if os.path.isfile(cfg.microwakeword_model_path):
                try:
                    self.mww = MicroWakeWordDetector(
                        cfg.microwakeword_model_path,
                        probability_cutoff=cfg.microwakeword_prob_cutoff,
                        sliding_window_size=cfg.microwakeword_sliding_window,
                    )
                except Exception:
                    if mode == "microwakeword":
                        raise

        if kws_detector is None and mode in ("auto", "kws"):
            if os.path.isdir(cfg.kws_model_dir):
                try:
                    self.kws = SherpaZipformerKwsDetector(cfg)
                except Exception:
                    if mode == "kws":
                        raise

    @property
    def has_acoustic_spotter(self) -> bool:
        return (self.mww is not None) or (self.kws is not None)

    def active_backends(self) -> List[str]:
        out: List[str] = []
        if self.mww is not None:
            out.append(self.mww.runtime_kind)
        if self.kws is not None:
            out.append("zipformer-kws-3.3m")
        if not out:
            out.append("asr-phonetic-fallback")
        return out

    def reset(self) -> None:
        if self.mww is not None:
            self.mww.reset()
        if self.kws is not None:
            self.kws.reset()

    def process_chunk(self, pcm_s16le_16k: bytes, samples_f32_16k: Any) -> Optional[WakeDetectionEvent]:
        """Feeds one streaming 16 kHz chunk to active acoustic wakeword detectors."""
        now_mono = time.monotonic()
        event: Optional[WakeDetectionEvent] = None

        if self.mww is not None:
            mww_hit, mww_prob = self.mww.process_pcm_s16le(pcm_s16le_16k)
            if mww_hit and (now_mono - self._last_event_mono) >= self.refractory_seconds:
                self._last_event_mono = now_mono
                event = WakeDetectionEvent(
                    backend=self.mww.runtime_kind,
                    phrase=self.cfg.voice_wakeword_phrase,
                    score=mww_prob,
                    timestamp_mono=now_mono,
                )

        if self.kws is not None:
            kws_hit = self.kws.process_float32_16k(samples_f32_16k)
            if kws_hit and event is None and (now_mono - self._last_event_mono) >= self.refractory_seconds:
                self._last_event_mono = now_mono
                event = WakeDetectionEvent(
                    backend="zipformer-kws-3.3m",
                    phrase=self.cfg.voice_wakeword_phrase,
                    score=1.0,
                    timestamp_mono=now_mono,
                )

        return event

    def flush_utterance_tail(self) -> Optional[WakeDetectionEvent]:
        """Flushes trailing silence padding at VAD segment closure to catch rapid wake phrases."""
        import numpy as np

        now_mono = time.monotonic()
        if (now_mono - self._last_event_mono) < self.refractory_seconds:
            self.reset()
            return None

        if self.mww is not None:
            pad_pcm = np.zeros(int(self.cfg.asr_sample_rate_hz * 0.18), dtype=np.int16).tobytes()
            mww_hit, mww_prob = self.mww.process_pcm_s16le(pad_pcm)
            self.mww.reset()
            if mww_hit:
                self._last_event_mono = now_mono
                if self.kws is not None:
                    self.kws.reset()
                return WakeDetectionEvent(
                    backend=self.mww.runtime_kind,
                    phrase=self.cfg.voice_wakeword_phrase,
                    score=mww_prob,
                    timestamp_mono=now_mono,
                )

        if self.kws is not None:
            if self.kws.flush_tail_check():
                self._last_event_mono = now_mono
                return WakeDetectionEvent(
                    backend="zipformer-kws-3.3m",
                    phrase=self.cfg.voice_wakeword_phrase,
                    score=1.0,
                    timestamp_mono=now_mono,
                )

        return None
