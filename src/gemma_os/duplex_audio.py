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

import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .chat_session import ConversationalSession
from .config import GemmaOSConfig
from .gates import StorageBoundaryGate
from .vault import scrub_potential_secrets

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
_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")

POWERCONF_TELEPHONY_REPORT_ID = 0x02
POWERCONF_CONSUMER_REPORT_ID = 0x01
POWERCONF_INPUT_MUTE_BIT = 0x04  # Report 0x01 Consumer Mute (0xE2) & Report 0x02 Phone Mute (0x2F)
POWERCONF_LED_MASKS: Dict[str, int] = {
    "OFF": 0x00,
    "LISTENING": 0x11,  # Off-Hook (0x01) | Microphone (0x10) -> Active Call + Blue 6-Mic DOA Ring
    "MUTED": 0x03,      # Off-Hook (0x01) | Mute (0x02) -> Active Call + Solid Red Top LED Ring
    "STANDBY": 0x03,    # Standby alias -> Off-Hook | Mute (Red Top LED Ring)
    "THINKING": 0x09,   # Off-Hook (0x01) | Hold (0x08) -> Active Call Hold
    "SPEAKING": 0x05,   # Off-Hook (0x01) | Ring (0x04) -> Active Call + Breathing Green Top Ring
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


def discover_powerconf_mute_sysfs(
    vendor_hex: str = "291a",
    product_hex: str = "3301",
    sysfs_leds_root: str = "/sys/class/leds",
) -> Optional[str]:
    """Discovers Anker PowerConf /sys/class/leds/input*::mute/brightness fallback node."""
    if not os.path.isdir(sysfs_leds_root):
        return None
    vid_token = f":{int(vendor_hex.strip(), 16):04X}:{int(product_hex.strip(), 16):04X}."
    for entry in sorted(os.listdir(sysfs_leds_root)):
        if "mute" not in entry.lower():
            continue
        entry_dir = os.path.join(sysfs_leds_root, entry)
        real_dir = os.path.realpath(entry_dir).upper()
        if vid_token in real_dir:
            b_path = os.path.join(entry_dir, "brightness")
            if os.path.isfile(b_path):
                return b_path
    return None


class PowerConfLedController:
    """Drives Anker PowerConf USB HID Telephony LEDs (Report ID 0x02) & polls physical Mute button.

    Hardware note (verified on 291a:3301 A3321):
    - Writing /sys/class/leds/input*::mute/brightness schedules Linux's asynchronous
      hidinput_led_worker, which only maps LED_MUTE and sends [0x02, 0x00, 0x00]
      (Off-Hook=0), immediately hanging up the speakerphone's active call state!
      Therefore /dev/hidrawN is used EXCLUSIVELY whenever available; sysfs mute
      brightness is used strictly as a fallback when hidraw is inaccessible.
    - Off-Hook (bit 0 = 0x01) MUST stay asserted during MUTED (0x03 = Off-Hook | Mute)
      for the firmware to light the Red Mute Ring instead of treating the call as ended.
    """

    def __init__(
        self,
        cfg: GemmaOSConfig,
        hidraw_path: Optional[str] = None,
        mute_brightness_path: Optional[str] = None,
        write_report_fn: Optional[Callable[[str, bytes], int]] = None,
        read_reports_fn: Optional[Callable[[str], List[bytes]]] = None,
    ) -> None:
        self.cfg = cfg
        self._explicit_path = hidraw_path
        self.hidraw_path = hidraw_path or discover_powerconf_hidraw(
            vendor_hex=cfg.powerconf_usb_vendor_hex,
            product_hex=cfg.powerconf_usb_product_hex,
        )
        self.mute_brightness_path = (
            mute_brightness_path
            if mute_brightness_path is not None
            else (
                discover_powerconf_mute_sysfs(
                    vendor_hex=cfg.powerconf_usb_vendor_hex,
                    product_hex=cfg.powerconf_usb_product_hex,
                )
                if hidraw_path is None
                else None
            )
        )
        self._custom_write_fn = write_report_fn
        self._custom_read_fn = read_reports_fn
        self._fd: Optional[int] = None
        self._lock = threading.Lock()
        self.current_state = "OFF"

    def _ensure_fd_locked(self, dev_path: str) -> int:
        if self._fd is not None:
            return self._fd
        self._fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
        return self._fd

    def _close_fd_locked(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def _write_hidraw_locked(self, dev_path: str, payload: bytes) -> int:
        if self._custom_write_fn is not None:
            return self._custom_write_fn(dev_path, payload)
        try:
            fd = self._ensure_fd_locked(dev_path)
            return os.write(fd, payload)
        except OSError:
            self._close_fd_locked()
            fd = self._ensure_fd_locked(dev_path)
            return os.write(fd, payload)

    @staticmethod
    def build_report(state: str) -> bytes:
        key = state.strip().upper()
        if key not in POWERCONF_LED_MASKS:
            raise ValueError(
                f"Unknown PowerConf LED state '{state}'; expected one of {sorted(POWERCONF_LED_MASKS)}"
            )
        return bytes([POWERCONF_TELEPHONY_REPORT_ID, POWERCONF_LED_MASKS[key], 0x00])

    def _sync_sysfs_mute_fallback_locked(self, canonical_state: str) -> bool:
        if not self.mute_brightness_path:
            return False
        val = "1" if canonical_state in ("MUTED", "STANDBY") else "0"
        try:
            with open(self.mute_brightness_path, "w", encoding="utf-8") as fh:
                fh.write(val)
            return True
        except OSError:
            return False

    def _write_locked(self, canonical_state: str) -> bool:
        report = self.build_report(canonical_state)
        target = self.hidraw_path
        if target is None and self._explicit_path is None:
            target = discover_powerconf_hidraw(
                vendor_hex=self.cfg.powerconf_usb_vendor_hex,
                product_hex=self.cfg.powerconf_usb_product_hex,
            )
            self.hidraw_path = target
        if target is not None:
            try:
                written = self._write_hidraw_locked(target, report)
                if written == len(report):
                    self.current_state = canonical_state
                    return True
            except OSError:
                self._close_fd_locked()
                if self._explicit_path is None:
                    self.hidraw_path = None

        # Fallback to sysfs LED brightness ONLY if hidraw was unavailable or failed
        sysfs_ok = self._sync_sysfs_mute_fallback_locked(canonical_state)
        if sysfs_ok:
            self.current_state = canonical_state
        return sysfs_ok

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

    def poll_mute_button_pressed(self) -> bool:
        """Non-blockingly drains HID input reports; returns True on odd number of physical Mute taps."""
        with self._lock:
            target = self.hidraw_path
            if target is None:
                return False
            packets: List[bytes] = []
            if self._custom_read_fn is not None:
                packets = list(self._custom_read_fn(target))
            else:
                try:
                    fd = self._ensure_fd_locked(target)
                    while True:
                        ready, _, _ = select.select([fd], [], [], 0.0)
                        if not ready:
                            break
                        pkt = os.read(fd, 64)
                        if not pkt:
                            break
                        packets.append(pkt)
                except BlockingIOError:
                    pass
                except OSError:
                    self._close_fd_locked()
                    return False

            toggles = 0
            for pkt in packets:
                if (
                    len(pkt) >= 2
                    and pkt[0] in (POWERCONF_CONSUMER_REPORT_ID, POWERCONF_TELEPHONY_REPORT_ID)
                    and (pkt[1] & POWERCONF_INPUT_MUTE_BIT) != 0
                ):
                    toggles += 1
            return (toggles % 2) == 1

    def close(self) -> None:
        self.set_state("OFF")
        with self._lock:
            self._close_fd_locked()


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

    if run_cmd_fn is None:
        # Keep Anker PowerConf USB Audio interface awake & ensure audible speaker playback level
        for amixer_cmd in (
            ["amixer", "-c", alsa_id, "cset", "name=Keep Interface", "on"],
            ["amixer", "-c", alsa_id, "cset", "name=PCM Playback Switch", "on"],
            ["amixer", "-c", alsa_id, "sset", "PCM", "80%"],
        ):
            try:
                subprocess.run(
                    amixer_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass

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
        """Immediately aborts active playback and queued sentences. Returns True once per utterance."""
        with self._lock:
            was_speaking = self._speaking.is_set()
            self._barge_in.set()
            self._speaking.clear()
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
            language=cfg.asr_language,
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
        muted: bool = False,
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

        if muted:
            while not self.vad.empty():
                self.vad.pop()
            if hasattr(self.vad, "reset"):
                self.vad.reset()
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
            text = stream.result.text.strip()
            if self.cfg.asr_language.lower().startswith("en"):
                text = re.sub(r"[\u3000-\u9fff\uf900-\ufaff]+", " ", text).strip()
                if len(re.findall(r"[A-Za-z0-9]", text)) < 2:
                    return None
            elif len(_WORD_CHAR_RE.findall(text)) < 2:
                return None
            return text
        return None

    def close(self) -> None:
        if self._stream_proc is not None and self._stream_proc.poll() is None:
            self._stream_proc.send_signal(signal.SIGTERM)
            try:
                self._stream_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._stream_proc.kill()
        self._stream_proc = None


def _atomic_write_json(target_path: str, payload: Dict[str, Any]) -> None:
    tmp_path = f"{target_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
    os.replace(tmp_path, target_path)


def _read_json_if_exists(target_path: str) -> Dict[str, Any]:
    if not os.path.isfile(target_path):
        return {}
    try:
        with open(target_path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def _set_pulseaudio_source_mute_best_effort(source_name: str, muted: bool) -> None:
    try:
        subprocess.run(
            ["pactl", "set-source-mute", source_name, "1" if muted else "0"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


class VoiceDaemonManager:
    """Supervises the detached Anker PowerConf full-duplex voice daemon & instant Mute/LED controls."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        led_controller: Optional[PowerConfLedController] = None,
        set_pa_mute_fn: Optional[Callable[[str, bool], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.gate = StorageBoundaryGate(cfg)
        self._leds = led_controller
        self._proc: Optional[subprocess.Popen] = None
        self._set_pa_mute = set_pa_mute_fn or _set_pulseaudio_source_mute_best_effort
        os.makedirs(cfg.data_dir, exist_ok=True)
        os.makedirs(cfg.log_dir, exist_ok=True)
        self.pid_file = os.path.join(cfg.data_dir, "voice_daemon.pid")
        self.state_file = os.path.join(cfg.data_dir, "voice_state.json")
        self.control_file = os.path.join(cfg.data_dir, "voice_control.json")
        self.log_file = os.path.join(cfg.log_dir, "voice_duplex.log")
        self.gate.assert_allowed_storage_path(self.state_file, purpose="voice state IPC")
        self.gate.assert_allowed_storage_path(self.log_file, purpose="voice duplex log")

    def _get_leds(self) -> PowerConfLedController:
        if self._leds is None:
            self._leds = PowerConfLedController(self.cfg)
        return self._leds

    @staticmethod
    def _is_linux_zombie(pid: int) -> bool:
        stat_path = f"/proc/{pid}/stat"
        if not os.path.isfile(stat_path):
            return False
        try:
            with open(stat_path, "r", encoding="utf-8", errors="replace") as fh:
                raw = fh.read()
            rparen = raw.rfind(")")
            if rparen != -1 and len(raw) > rparen + 2:
                state_ch = raw[rparen + 2]
                return state_ch in ("Z", "X")
        except OSError:
            return True
        return False

    def _cleanup_stale_pid_files(self) -> None:
        for fpath in (self.pid_file, self.state_file):
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass

    def _read_live_pid(self) -> Optional[int]:
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None
        if not os.path.isfile(self.pid_file):
            return None
        try:
            with open(self.pid_file, "r", encoding="utf-8") as fh:
                pid = int(fh.read().strip())
            try:
                wpid, _ = os.waitpid(pid, os.WNOHANG)
                if wpid == pid:
                    self._proc = None
                    self._cleanup_stale_pid_files()
                    return None
            except (ChildProcessError, OSError):
                pass
            if self._is_linux_zombie(pid):
                self._proc = None
                self._cleanup_stale_pid_files()
                return None
            os.kill(pid, 0)
            return pid
        except (OSError, ValueError):
            self._cleanup_stale_pid_files()
            return None

    def get_status(self) -> Dict[str, Any]:
        pid = self._read_live_pid()
        ctrl = _read_json_if_exists(self.control_file)
        muted = bool(ctrl.get("muted", False))
        if pid is None:
            return {
                "running": False,
                "pid": None,
                "phase": "MUTED" if muted else "OFF",
                "muted": muted,
                "turn_seq": 0,
                "recent_turns": [],
            }
        st = _read_json_if_exists(self.state_file)
        raw_phase = str(st.get("phase") or "STARTING").upper()
        if raw_phase == "OFF":
            raw_phase = "LISTENING"
        eff_phase = "MUTED" if muted else ("LISTENING" if raw_phase == "MUTED" else raw_phase)
        return {
            "running": True,
            "pid": pid,
            "phase": eff_phase,
            "muted": muted,
            "turn_seq": int(st.get("turn_seq", 0)),
            "recent_turns": list(st.get("recent_turns") or []),
            "updated_at_epoch": float(st.get("updated_at_epoch", 0.0)),
        }

    def start(self) -> Dict[str, Any]:
        existing = self._read_live_pid()
        if existing is not None:
            return self.set_mute(False)

        ctrl = {"muted": False, "shush_seq": 0, "updated_at_epoch": time.time()}
        _atomic_write_json(self.control_file, ctrl)
        _atomic_write_json(
            self.state_file,
            {
                "phase": "STARTING",
                "muted": False,
                "turn_seq": 0,
                "recent_turns": [],
                "updated_at_epoch": time.time(),
            },
        )
        # Immediately assert physical PowerConf LISTENING LED + unmute source
        self._get_leds().set_state("LISTENING")
        self._set_pa_mute("gemma_powerconf_in", False)

        py_bin = self.cfg.trainer_python_bin if os.path.isfile(self.cfg.trainer_python_bin) else sys.executable
        src_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["TMPDIR"] = self.cfg.tmp_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        with open(self.log_file, "a", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                [py_bin, "-B", "-m", "gemma_os.cli", "voice", "--managed"],
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
        self._proc = proc
        with open(self.pid_file, "w", encoding="utf-8") as pfh:
            pfh.write(f"{proc.pid}\n")
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        pid = self._read_live_pid()
        if pid is not None:
            try:
                os.kill(pid, signal.SIGTERM)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if self._proc is not None and self._proc.poll() is not None:
                        break
                    try:
                        wpid, _ = os.waitpid(pid, os.WNOHANG)
                        if wpid == pid:
                            break
                    except (ChildProcessError, OSError):
                        pass
                    if self._is_linux_zombie(pid):
                        break
                    try:
                        os.kill(pid, 0)
                        time.sleep(0.05)
                    except OSError:
                        break
                else:
                    os.kill(pid, signal.SIGKILL)
                    if self._proc is not None:
                        try:
                            self._proc.wait(timeout=0.5)
                        except subprocess.SubprocessError:
                            pass
            except OSError:
                pass
        self._proc = None
        self._cleanup_stale_pid_files()
        _atomic_write_json(self.control_file, {"muted": False, "shush_seq": 0, "updated_at_epoch": time.time()})
        self._set_pa_mute("gemma_powerconf_in", False)
        self._get_leds().close()
        return self.get_status()

    def set_mute(self, muted: bool) -> Dict[str, Any]:
        ctrl = _read_json_if_exists(self.control_file)
        ctrl["muted"] = bool(muted)
        ctrl["updated_at_epoch"] = time.time()
        if muted:
            ctrl["shush_seq"] = int(ctrl.get("shush_seq", 0)) + 1
        _atomic_write_json(self.control_file, ctrl)

        running = self._read_live_pid() is not None
        leds = self._get_leds()
        if muted:
            leds.set_state("MUTED")
            self._set_pa_mute("gemma_powerconf_in", True)
        else:
            leds.set_state("LISTENING" if running else "OFF")
            self._set_pa_mute("gemma_powerconf_in", False)
        return self.get_status()

    def shush(self) -> Dict[str, Any]:
        ctrl = _read_json_if_exists(self.control_file)
        ctrl["shush_seq"] = int(ctrl.get("shush_seq", 0)) + 1
        ctrl["updated_at_epoch"] = time.time()
        _atomic_write_json(self.control_file, ctrl)
        return self.get_status()


def _voice_log(msg: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    sys.stdout.write(f"[{stamp}] [VOICE] {scrub_potential_secrets(msg)}\n")
    sys.stdout.flush()


def run_full_duplex_voice_loop(
    cfg: GemmaOSConfig,
    *,
    probe_only: bool = False,
    managed: bool = False,
) -> int:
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
            if managed:
                args.append("--managed")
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
            f"hidraw={leds.hidraw_path or 'none'} | mute_sysfs={leds.mute_brightness_path or 'none'} | "
            f"led_write={led_ok} | rate={cfg.audio_sample_rate_hz}Hz | voice={cfg.tts_voice_name}\n"
        )
        ears.close()
        return 0

    stop_flag = threading.Event()
    if managed:
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            stop_flag.set()

        signal.signal(signal.SIGTERM, _on_sigterm)
        signal.signal(signal.SIGINT, _on_sigterm)

    state_path = os.path.join(cfg.data_dir, "voice_state.json")
    control_path = os.path.join(cfg.data_dir, "voice_control.json")
    recent_turns: List[Dict[str, Any]] = []
    turn_seq = 0
    is_muted = False
    seen_shush_seq = int(_read_json_if_exists(control_path).get("shush_seq", 0))
    last_ctrl_mtime = -1

    def _publish_state(phase: str) -> None:
        if not managed:
            return
        _atomic_write_json(
            state_path,
            {
                "pid": os.getpid(),
                "phase": phase,
                "muted": is_muted,
                "turn_seq": turn_seq,
                "recent_turns": recent_turns[-20:],
                "updated_at_epoch": time.time(),
            },
        )

    def _sync_control() -> None:
        nonlocal is_muted, seen_shush_seq, last_ctrl_mtime
        if not managed or not os.path.isfile(control_path):
            return
        try:
            mtime = os.stat(control_path).st_mtime_ns
        except OSError:
            return
        if mtime == last_ctrl_mtime:
            return
        last_ctrl_mtime = mtime
        ctrl = _read_json_if_exists(control_path)
        want_mute = bool(ctrl.get("muted", False))
        want_shush = int(ctrl.get("shush_seq", 0))

        if want_shush > seen_shush_seq:
            seen_shush_seq = want_shush
            if mouth.barge_in():
                _voice_log("Playback interrupted by operator SHUSH/MUTE control")
            leds.set_state("MUTED" if want_mute else "LISTENING")
            _publish_state("MUTED" if want_mute else "LISTENING")

        if want_mute != is_muted:
            is_muted = want_mute
            if is_muted:
                mouth.barge_in()
                leds.set_state("MUTED")
                _set_pulseaudio_source_mute_best_effort(pa_source, True)
                _voice_log("Microphone MUTED (Red LED Ring active)")
                _publish_state("MUTED")
            else:
                _set_pulseaudio_source_mute_best_effort(pa_source, False)
                leds.set_state("LISTENING")
                _voice_log("Microphone UNMUTED (Listening LED active)")
                _publish_state("LISTENING")

    session = ConversationalSession(cfg, enable_thinking=False)
    _set_pulseaudio_source_mute_best_effort(pa_source, False)
    leds.set_state("LISTENING")
    _sync_control()
    if not is_muted:
        _publish_state("LISTENING")

    _voice_log(
        f"Full-Duplex Voice Active on Anker PowerConf ({pa_source} / {pa_sink} | "
        f"hidraw={leds.hidraw_path or 'auto'} | mute_led={leds.mute_brightness_path or 'auto'})"
    )

    def _on_barge_in() -> None:
        if not is_muted and mouth.barge_in():
            leds.transition_if("SPEAKING", "LISTENING")
            _publish_state("LISTENING")
            _voice_log("Barge-in: interrupted active Kokoro TTS playback (<50ms)")

    def _on_speech_complete(_interrupted: bool) -> None:
        if is_muted:
            leds.set_state("MUTED")
            _publish_state("MUTED")
        elif leds.transition_if("SPEAKING", "LISTENING"):
            _publish_state("LISTENING")

    def _poll_hardware_mute() -> None:
        nonlocal is_muted, last_ctrl_mtime
        if not leds.poll_mute_button_pressed():
            return
        is_muted = not is_muted
        if managed:
            ctrl = _read_json_if_exists(control_path)
            ctrl["muted"] = is_muted
            ctrl["updated_at_epoch"] = time.time()
            _atomic_write_json(control_path, ctrl)
            try:
                last_ctrl_mtime = os.stat(control_path).st_mtime_ns
            except OSError:
                pass
        if is_muted:
            mouth.barge_in()
            leds.set_state("MUTED")
            _set_pulseaudio_source_mute_best_effort(pa_source, True)
            _voice_log("Physical PowerConf button -> Microphone MUTED (Red LED Ring active)")
            _publish_state("MUTED")
        else:
            _set_pulseaudio_source_mute_best_effort(pa_source, False)
            leds.set_state("LISTENING")
            _voice_log("Physical PowerConf button -> Microphone UNMUTED (Listening LED active)")
            _publish_state("LISTENING")

    try:
        while not stop_flag.is_set():
            _sync_control()
            _poll_hardware_mute()
            utterance = ears.poll_next_utterance(muted=is_muted, on_speech_onset=_on_barge_in)
            if not utterance or is_muted:
                continue
            safe_utt = scrub_potential_secrets(utterance)
            _voice_log(f"Operator (voice): {safe_utt}")
            leds.set_state("THINKING")
            _publish_state("THINKING")

            turn = session.process_turn(safe_utt, channel="VOICE")
            if turn.get("trained_realtime"):
                _voice_log("Real-time plasticity applied from voice correction")

            reply = str(turn.get("reply") or "").strip()
            turn_seq += 1
            recent_turns.append(
                {
                    "seq": turn_seq,
                    "turn_id": turn.get("turn_id", 0),
                    "timestamp_epoch": turn.get("created_at_epoch") or time.time(),
                    "user_text": safe_utt,
                    "reply_text": reply,
                    "frame_id": turn.get("frame_id"),
                    "recalled_count": turn.get("recalled_count", 0),
                    "completion_tokens": turn.get("completion_tokens", 0),
                    "elapsed_ms": turn.get("elapsed_ms", 0.0),
                    "tokens_per_sec": turn.get("tokens_per_sec", 0.0),
                    "tool_count": len(turn.get("tool_calls") or []),
                    "trained_realtime": bool(turn.get("trained_realtime")),
                    "superseded_node_id": turn.get("superseded_node_id"),
                    "correction_node_id": turn.get("correction_node_id"),
                }
            )
            if len(recent_turns) > 20:
                recent_turns = recent_turns[-20:]

            _sync_control()
            if is_muted or stop_flag.is_set():
                _publish_state("MUTED" if is_muted else "OFF")
                continue

            if reply:
                _voice_log(f"GemmaOS (voice): {reply[:160]}")
                leds.set_state("SPEAKING")
                _publish_state("SPEAKING")
                if not mouth.speak_async(reply, on_complete=_on_speech_complete):
                    leds.set_state("LISTENING")
                    _publish_state("LISTENING")
            else:
                leds.set_state("LISTENING")
                _publish_state("LISTENING")
    except KeyboardInterrupt:
        _voice_log("Stopping PowerConf full-duplex voice.")
    finally:
        mouth.barge_in()
        leds.close()
        ears.close()
        if managed and os.path.exists(state_path):
            try:
                os.remove(state_path)
            except OSError:
                pass
    return 0
