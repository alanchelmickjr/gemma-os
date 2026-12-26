"""Anker PowerConf Hardware-AEC Full-Duplex Voice Loop (SenseVoice + Silero VAD + Kokoro).

Implements Section 4 of docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md:
- Discovers Anker PowerConf dynamically by ALSA card name (/proc/asound/cards),
  never a fragile numeric index.
- Registers freeze-safe PulseAudio sink/source endpoints via pactl when hot-plugged
  (respecting ~/.config/pulse/default.pa with module-udev-detect disabled).
- Keeps persistent 48 kHz parec capture active so PowerConf LEDs & mic array stay awake.
- Relies 100% on PowerConf hardware AEC/NS/AGC (zero stacked software DSP).
- Full-duplex barge-in: continuous Silero VAD interrupts active Kokoro paplay
  sentence playback in <50 ms the moment the operator speaks.
"""

import os
import re
import signal
import subprocess
import sys
import threading
from typing import Callable, Dict, List, Optional, Tuple

from .chat_session import ConversationalSession
from .config import GemmaOSConfig

_KOKORO_VOICES: Dict[str, int] = {
    "af_heart": 3,
    "bf_alice": 17,
    "bf_emma": 18,
    "bf_isabella": 19,
    "bf_lily": 20,
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CARD_HEADER_RE = re.compile(r"^\s*(\d+)\s+\[([^\]]+)\]:")
_HID_ID_RE = re.compile(r"^HID_ID=[0-9A-Fa-f]+:([0-9A-Fa-f]+):([0-9A-Fa-f]+)\s*$")

POWERCONF_TELEPHONY_REPORT_ID = 0x02
POWERCONF_LED_MASKS: Dict[str, int] = {
    "OFF": 0x00,
    "LISTENING": 0x01,  # Off-Hook (Active Call + firmware Blue Ring DOA)
    "MUTED": 0x02,      # Mute (Red LED Ring)
    "STANDBY": 0x02,    # Standby alias -> Red LED Ring
    "THINKING": 0x05,   # Off-Hook | Ring (Blinking Call Indicator + Blue Ring)
    "SPEAKING": 0x11,   # Off-Hook | Microphone (Active Call + Barge-In Armed)
}


def discover_powerconf_hidraw(
    vendor_hex: str = "291a",
    product_hex: str = "3301",
    sysfs_hidraw_root: str = "/sys/class/hidraw",
    dev_root: str = "/dev",
) -> Optional[str]:
    """Discovers Anker PowerConf /dev/hidrawN node dynamically via sysfs uevent VID:PID."""
    if not os.path.isdir(sysfs_hidraw_root):
        return None
    want_vid = int(vendor_hex.strip(), 16)
    want_pid = int(product_hex.strip(), 16)

    for entry in sorted(os.listdir(sysfs_hidraw_root)):
        uevent_path = os.path.join(sysfs_hidraw_root, entry, "device", "uevent")
        if not os.path.isfile(uevent_path):
            continue
        try:
            with open(uevent_path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    match = _HID_ID_RE.match(line.strip())
                    if match:
                        got_vid = int(match.group(1), 16)
                        got_pid = int(match.group(2), 16)
                        if got_vid == want_vid and got_pid == want_pid:
                            dev_path = os.path.join(dev_root, entry)
                            if os.path.exists(dev_path):
                                return dev_path
        except (OSError, ValueError):
            continue
    return None


class PowerConfLedController:
    """Drives Anker PowerConf USB HID Telephony LEDs (Report ID 0x02, 3-byte Output Report)."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        hidraw_path: Optional[str] = None,
        write_report_fn: Optional[Callable[[str, bytes], int]] = None,
    ) -> None:
        self.cfg = cfg
        self._explicit_path = hidraw_path
        self.hidraw_path = hidraw_path or discover_powerconf_hidraw(
            vendor_hex=cfg.powerconf_usb_vendor_hex,
            product_hex=cfg.powerconf_usb_product_hex,
        )
        self._write_report_fn = write_report_fn or self._default_write_report
        self._lock = threading.Lock()
        self.current_state = "OFF"

    @staticmethod
    def _default_write_report(dev_path: str, payload: bytes) -> int:
        fd = os.open(dev_path, os.O_RDWR)
        try:
            return os.write(fd, payload)
        finally:
            os.close(fd)

    @staticmethod
    def build_report(state: str) -> bytes:
        key = state.strip().upper()
        if key not in POWERCONF_LED_MASKS:
            raise ValueError(
                f"Unknown PowerConf LED state '{state}'; expected one of {sorted(POWERCONF_LED_MASKS)}"
            )
        return bytes([POWERCONF_TELEPHONY_REPORT_ID, POWERCONF_LED_MASKS[key], 0x00])

    def _write_locked(self, canonical_state: str) -> bool:
        report = self.build_report(canonical_state)
        target = self.hidraw_path
        if target is None and self._explicit_path is None:
            target = discover_powerconf_hidraw(
                vendor_hex=self.cfg.powerconf_usb_vendor_hex,
                product_hex=self.cfg.powerconf_usb_product_hex,
            )
            self.hidraw_path = target
        if target is None:
            return False
        try:
            written = self._write_report_fn(target, report)
            if written == len(report):
                self.current_state = canonical_state
                return True
            return False
        except OSError:
            if self._explicit_path is None:
                self.hidraw_path = None
            return False

    def set_state(self, state: str) -> bool:
        """Sets PowerConf physical LED state; returns False gracefully if HID is unavailable."""
        key = state.strip().upper()
        self.build_report(key)
        with self._lock:
            return self._write_locked(key)

    def transition_if(self, expected_state: str, next_state: str) -> bool:
        """Atomically transitions to next_state only if current_state == expected_state."""
        exp = expected_state.strip().upper()
        nxt = next_state.strip().upper()
        self.build_report(nxt)
        with self._lock:
            if self.current_state != exp:
                return False
            return self._write_locked(nxt)

    def close(self) -> None:
        self.set_state("OFF")


def discover_alsa_card_by_name(
    target_name: str,
    cards_proc_path: str = "/proc/asound/cards",
) -> Optional[Tuple[int, str]]:
    """Finds (card_index, exact_alsa_id) matching target_name in /proc/asound/cards."""
    if not os.path.isfile(cards_proc_path):
        return None
    needle = target_name.strip().lower()
    with open(cards_proc_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            match = _CARD_HEADER_RE.match(line)
            if match:
                idx = int(match.group(1))
                alsa_id = match.group(2).strip()
                if needle in alsa_id.lower() or needle in line.lower():
                    return idx, alsa_id
    return None


def ensure_powerconf_pulseaudio_endpoints(
    cfg: GemmaOSConfig,
    run_cmd_fn: Optional[Callable[[List[str]], Tuple[int, str]]] = None,
) -> Tuple[str, str]:
    """Ensures PulseAudio source & sink exist for Anker PowerConf by ALSA card name."""

    def _default_run(cmd: List[str]) -> Tuple[int, str]:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5.0,
            check=False,
        )
        return int(p.returncode), p.stdout.decode("utf-8", errors="replace")

    runner = run_cmd_fn or _default_run
    found = discover_alsa_card_by_name(cfg.powerconf_card_name)
    if found is None:
        raise RuntimeError(
            f"Anker PowerConf ALSA card matching '{cfg.powerconf_card_name}' not found in /proc/asound/cards"
        )
    _, alsa_id = found

    _, sources_out = runner(["pactl", "list", "short", "sources"])
    _, sinks_out = runner(["pactl", "list", "short", "sinks"])

    source_name: Optional[str] = None
    for ln in sources_out.splitlines():
        cols = ln.split("\t")
        if len(cols) >= 2 and ".monitor" not in cols[1]:
            if alsa_id.lower() in ln.lower() or "gemma_powerconf_in" in cols[1]:
                source_name = cols[1].strip()
                break

    sink_name: Optional[str] = None
    for ln in sinks_out.splitlines():
        cols = ln.split("\t")
        if len(cols) >= 2:
            if alsa_id.lower() in ln.lower() or "gemma_powerconf_out" in cols[1]:
                sink_name = cols[1].strip()
                break

    alsa_dev = f"device=hw:CARD={alsa_id},DEV=0"
    if sink_name is None:
        rc, _ = runner(
            [
                "pactl",
                "load-module",
                "module-alsa-sink",
                alsa_dev,
                "sink_name=gemma_powerconf_out",
                f"rate={cfg.audio_sample_rate_hz}",
                "channels=1",
                "format=s16le",
            ]
        )
        if rc != 0:
            # Fallback without forcing single-channel hw params if PowerConf stereo endpoint prefers 2ch
            rc2, _ = runner(
                [
                    "pactl",
                    "load-module",
                    "module-alsa-sink",
                    alsa_dev,
                    "sink_name=gemma_powerconf_out",
                ]
            )
            if rc2 != 0:
                raise RuntimeError(f"Failed to register PulseAudio sink for {alsa_dev}")
        sink_name = "gemma_powerconf_out"

    if source_name is None:
        rc, _ = runner(
            [
                "pactl",
                "load-module",
                "module-alsa-source",
                alsa_dev,
                "source_name=gemma_powerconf_in",
                f"rate={cfg.audio_sample_rate_hz}",
                "channels=1",
                "format=s16le",
            ]
        )
        if rc != 0:
            rc2, _ = runner(
                [
                    "pactl",
                    "load-module",
                    "module-alsa-source",
                    alsa_dev,
                    "source_name=gemma_powerconf_in",
                ]
            )
            if rc2 != 0:
                raise RuntimeError(f"Failed to register PulseAudio source for {alsa_dev}")
        source_name = "gemma_powerconf_in"

    return source_name, sink_name


def split_sentences_for_streaming(text: str) -> List[str]:
    cleaned = re.sub(r"[`*_#>]+", " ", text).strip()
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    return parts


_ESPEAK_TO_KOKORO_IPA = (
    ("dʒ", "ʤ"),
    ("tʃ", "ʧ"),
    ("eɪ", "A"),
    ("aɪ", "I"),
    ("ɔɪ", "Y"),
    ("əʊ", "O"),
    ("oʊ", "O"),
    ("aʊ", "W"),
)


def espeak_to_kokoro_codepoints(text: str, voice_name: str) -> Optional[List[List[int]]]:
    """Converts text to Kokoro Misaki IPA codepoints via espeak-ng (zero OOV word skips)."""
    lang_flag = "en-gb" if voice_name.startswith("b") else "en-us"
    try:
        raw_ipa = subprocess.check_output(
            ["espeak-ng", "-v", lang_flag, "-q", "--ipa", text],
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        ).decode("utf-8", errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not raw_ipa:
        return None
    ipa = " ".join(raw_ipa.splitlines())
    for src, dst in _ESPEAK_TO_KOKORO_IPA:
        ipa = ipa.replace(src, dst)
    return [[ord(ch) for ch in ipa]]


class InterruptibleKokoroMouth:
    """Streams Kokoro-82M TTS at 48 kHz to PowerConf with <50 ms barge-in cutoff."""

    def __init__(self, cfg: GemmaOSConfig, pa_sink: str) -> None:
        import sherpa_onnx

        self.cfg = cfg
        self.pa_sink = pa_sink
        kdir = cfg.kokoro_model_dir
        model_path = os.path.join(kdir, "model.onnx")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Kokoro ONNX model not found at {model_path}")

        lexicons = [
            os.path.join(kdir, name)
            for name in ("lexicon-gb-en.txt", "lexicon-us-en.txt", "lexicon-zh.txt")
            if os.path.isfile(os.path.join(kdir, name))
        ]
        tts_cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=model_path,
                    voices=os.path.join(kdir, "voices.bin"),
                    tokens=os.path.join(kdir, "tokens.txt"),
                    lexicon=",".join(lexicons),
                ),
                provider="cpu",
                num_threads=4,
            ),
            max_num_sentences=1,
        )
        if not tts_cfg.validate():
            raise ValueError("Invalid Kokoro TTS configuration")

        self._sherpa = sherpa_onnx
        self.tts = sherpa_onnx.OfflineTts(tts_cfg)
        self.voice_sid = _KOKORO_VOICES.get(cfg.tts_voice_name, _KOKORO_VOICES["bf_emma"])

        self._lock = threading.Lock()
        self._barge_in = threading.Event()
        self._speaking = threading.Event()
        self._active_paplay: Optional[subprocess.Popen] = None
        self._worker: Optional[threading.Thread] = None

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def barge_in(self) -> bool:
        """Immediately aborts active playback and queued sentences. Returns True if interrupted."""
        was_speaking = self._speaking.is_set()
        self._barge_in.set()
        with self._lock:
            proc = self._active_paplay
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        return was_speaking

    def synthesize_sentence(self, sentence: str):
        import numpy as np

        gen_cfg = self._sherpa.GenerationConfig()
        gen_cfg.sid = self.voice_sid
        gen_cfg.speed = self.cfg.tts_speed
        codepoints = espeak_to_kokoro_codepoints(sentence, self.cfg.tts_voice_name)
        if codepoints is not None:
            gen_cfg.phoneme_codepoints = codepoints
        audio = self.tts.generate(sentence, gen_cfg)
        return np.array(audio.samples, dtype=np.float32), int(audio.sample_rate)

    def speak_async(
        self,
        text: str,
        on_complete: Optional[Callable[[bool], None]] = None,
    ) -> bool:
        """Interrupts any previous speech and begins streaming new sentences asynchronously."""
        self.barge_in()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)

        sentences = split_sentences_for_streaming(text)
        if not sentences:
            return False

        self._barge_in.clear()
        self._speaking.set()
        self._worker = threading.Thread(
            target=self._stream_sentences_worker,
            args=(sentences, on_complete),
            daemon=True,
        )
        self._worker.start()
        return True

    def _stream_sentences_worker(
        self,
        sentences: List[str],
        on_complete: Optional[Callable[[bool], None]] = None,
    ) -> None:
        import numpy as np
        from scipy.signal import resample_poly

        up_factor = self.cfg.audio_sample_rate_hz // self.cfg.kokoro_sample_rate_hz

        try:
            for sentence in sentences:
                if self._barge_in.is_set():
                    break
                samples, _ = self.synthesize_sentence(sentence)
                if self._barge_in.is_set():
                    break
                if samples.size == 0:
                    continue
                samples_48k = (
                    resample_poly(samples, up_factor, 1).astype(np.float32)
                    if up_factor > 1
                    else samples
                )
                pcm_s16 = (np.clip(samples_48k, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

                with self._lock:
                    if self._barge_in.is_set():
                        break
                    proc = subprocess.Popen(
                        [
                            "paplay",
                            "--raw",
                            f"--device={self.pa_sink}",
                            f"--rate={self.cfg.audio_sample_rate_hz}",
                            "--channels=1",
                            "--format=s16le",
                        ],
                        stdin=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                    )
                    self._active_paplay = proc

                try:
                    if proc.stdin is not None:
                        proc.stdin.write(pcm_s16)
                        proc.stdin.close()
                    proc.wait()
                except BrokenPipeError:
                    pass
                finally:
                    with self._lock:
                        self._active_paplay = None
        finally:
            was_interrupted = self._barge_in.is_set()
            self._speaking.clear()
            if on_complete is not None:
                on_complete(was_interrupted)


class AlwaysOpenPowerConfEars:
    """Continuous 48 kHz parec capture + Silero VAD + SenseVoice-Small ASR with barge-in hook."""

    def __init__(self, cfg: GemmaOSConfig, pa_source: str) -> None:
        import sherpa_onnx

        self.cfg = cfg
        self.pa_source = pa_source
        sv_model = os.path.join(cfg.sensevoice_model_dir, "model.int8.onnx")
        sv_tokens = os.path.join(cfg.sensevoice_model_dir, "tokens.txt")
        if not os.path.isfile(sv_model):
            raise FileNotFoundError(f"SenseVoice int8 ONNX not found at {sv_model}")
        if not os.path.isfile(cfg.silero_vad_model_path):
            raise FileNotFoundError(f"Silero VAD ONNX not found at {cfg.silero_vad_model_path}")

        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=sv_model,
            tokens=sv_tokens,
            language="auto",
            use_itn=True,
            num_threads=4,
            sample_rate=cfg.asr_sample_rate_hz,
            feature_dim=80,
            provider="cpu",
        )
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=cfg.silero_vad_model_path,
                threshold=cfg.vad_speech_threshold,
                min_silence_duration=cfg.vad_min_silence_seconds,
                min_speech_duration=cfg.vad_min_speech_seconds,
                max_speech_duration=cfg.vad_max_speech_seconds,
                window_size=512,
            ),
            sample_rate=cfg.asr_sample_rate_hz,
            num_threads=1,
            provider="cpu",
        )
        self.vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        self._stream_proc: Optional[subprocess.Popen] = None
        self._ensure_stream()

    def _ensure_stream(self) -> None:
        if self._stream_proc is not None and self._stream_proc.poll() is None:
            return
        self._stream_proc = subprocess.Popen(
            [
                "parec",
                f"--device={self.pa_source}",
                f"--rate={self.cfg.audio_sample_rate_hz}",
                "--channels=1",
                "--format=s16le",
                f"--latency-msec={self.cfg.audio_capture_latency_ms}",
                "--raw",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def poll_next_utterance(
        self,
        *,
        on_speech_onset: Optional[Callable[[], None]] = None,
    ) -> Optional[str]:
        """Streams continuously, triggers on_speech_onset immediately for barge-in, returns transcript."""
        import numpy as np
        from scipy.signal import resample_poly

        self._ensure_stream()
        down_factor = self.cfg.audio_sample_rate_hz // self.cfg.asr_sample_rate_hz
        vad_window = 512
        bytes_per_chunk = vad_window * down_factor * 2  # int16 = 2 bytes

        assert self._stream_proc is not None and self._stream_proc.stdout is not None
        raw = self._stream_proc.stdout.read(bytes_per_chunk)
        if not raw or len(raw) < bytes_per_chunk:
            self._ensure_stream()
            return None

        chunk_48k = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        chunk_16k = resample_poly(chunk_48k, 1, down_factor).astype(np.float32)
        self.vad.accept_waveform(chunk_16k.tolist())

        # Instantaneous barge-in trigger while operator is still mid-sentence!
        if on_speech_onset is not None and hasattr(self.vad, "is_speech_detected"):
            if self.vad.is_speech_detected():
                on_speech_onset()

        if not self.vad.empty():
            if on_speech_onset is not None:
                on_speech_onset()
            segment = self.vad.front
            samples_16k = np.array(segment.samples, dtype=np.float32)
            self.vad.pop()
            stream = self.recognizer.create_stream()
            stream.accept_waveform(self.cfg.asr_sample_rate_hz, samples_16k)
            self.recognizer.decode_stream(stream)
            return stream.result.text.strip()
        return None

    def close(self) -> None:
        if self._stream_proc is not None and self._stream_proc.poll() is None:
            self._stream_proc.send_signal(signal.SIGTERM)
            try:
                self._stream_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._stream_proc.kill()
        self._stream_proc = None


def run_full_duplex_voice_loop(cfg: GemmaOSConfig, *, probe_only: bool = False) -> int:
    """Runs Anker PowerConf full-duplex voice assistant (auto-reexecs into mother env if needed)."""
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        import sherpa_onnx  # noqa: F401
    except ImportError:
        if os.path.isfile(cfg.trainer_python_bin) and os.path.realpath(sys.executable) != os.path.realpath(
            cfg.trainer_python_bin
        ):
            src_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
            env["TMPDIR"] = cfg.tmp_dir
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            args = [cfg.trainer_python_bin, "-B", "-m", "gemma_os.cli", "voice"]
            if probe_only:
                args.append("--probe")
            os.execve(cfg.trainer_python_bin, args, env)
        raise

    pa_source, pa_sink = ensure_powerconf_pulseaudio_endpoints(cfg)
    ears = AlwaysOpenPowerConfEars(cfg, pa_source=pa_source)
    mouth = InterruptibleKokoroMouth(cfg, pa_sink=pa_sink)
    leds = PowerConfLedController(cfg)

    if probe_only:
        led_ok = leds.set_state("LISTENING")
        leds.close()
        sys.stdout.write(
            f"PowerConf Full-Duplex Probe OK | source={pa_source} | sink={pa_sink} | "
            f"hidraw={leds.hidraw_path or 'none'} | led_write={led_ok} | "
            f"rate={cfg.audio_sample_rate_hz}Hz | voice={cfg.tts_voice_name}\n"
        )
        ears.close()
        return 0

    session = ConversationalSession(cfg, enable_thinking=False)
    leds.set_state("LISTENING")
    sys.stdout.write(
        f"GemmaOS Full-Duplex Voice Active on Anker PowerConf ({pa_source} / {pa_sink} | "
        f"leds={leds.hidraw_path or 'auto'}).\n"
        "Hardware AEC enabled — speak anytime to barge in. Press Ctrl+C to stop.\n\n"
    )
    sys.stdout.flush()

    def _on_barge_in() -> None:
        if mouth.barge_in():
            leds.transition_if("SPEAKING", "LISTENING")
            sys.stdout.write("  [barge-in: interrupted TTS playback]\n")
            sys.stdout.flush()

    def _on_speech_complete(_interrupted: bool) -> None:
        leds.transition_if("SPEAKING", "LISTENING")

    try:
        while True:
            utterance = ears.poll_next_utterance(on_speech_onset=_on_barge_in)
            if not utterance:
                continue
            sys.stdout.write(f"you (voice)> {utterance}\n")
            sys.stdout.flush()
            leds.set_state("THINKING")
            turn = session.process_turn(utterance)
            if turn["trained_realtime"]:
                sys.stdout.write("  [real-time plasticity applied]\n")
            reply = turn["reply"]
            if reply:
                sys.stdout.write(f"gemma> {reply}\n\n")
                sys.stdout.flush()
                leds.set_state("SPEAKING")
                if not mouth.speak_async(reply, on_complete=_on_speech_complete):
                    leds.set_state("LISTENING")
            else:
                leds.set_state("LISTENING")
    except KeyboardInterrupt:
        sys.stdout.write("\nStopping PowerConf full-duplex voice.\n")
    finally:
        mouth.barge_in()
        leds.close()
        ears.close()
    return 0
