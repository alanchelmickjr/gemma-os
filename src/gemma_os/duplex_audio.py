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

import fcntl
import json
import os
import queue
import re

# Prevent OpenBLAS / MKL / NumExpr / OpenMP nested thread oversubscription on Carmel L2 clusters
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import collections
import select
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from .chat_session import ConversationalSession
from .config import GemmaOSConfig
from .coordinator import append_pipeline_tts_stage
from .flight_recorder import ProcessFlightRecorder
from .gates import StorageBoundaryGate
from .vault import scrub_potential_secrets
from .wakeword import (
    HybridAcousticWakeWordEngine,
    WakeDetectionEvent,
    apply_thread_or_process_affinity,
    compute_non_safety_stt_cores,
    parse_cpu_core_set,
)

# Verified against kokoro-multi-lang-v1_0/voices.bin (53 speakers: 0..10 af_*, 11..18 am_*, 19..22 bf_*, 23..26 bm_*)
_KOKORO_VOICES: Dict[str, int] = {
    "af_alloy": 0,
    "af_aoede": 1,
    "af_bella": 2,
    "af_heart": 3,
    "af_jessica": 4,
    "af_kore": 5,
    "af_nicole": 6,
    "af_nova": 7,
    "af_river": 8,
    "af_sarah": 9,
    "af_sky": 10,
    "bf_alice": 19,
    "bf_emma": 20,
    "bf_isabella": 21,
    "bf_lily": 22,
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
                if self.hidraw_path is None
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

    def _drain_packets_locked(self) -> List[bytes]:
        target = self.hidraw_path
        if target is None:
            return []
        if self._custom_read_fn is not None:
            return list(self._custom_read_fn(target))
        packets: List[bytes] = []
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
        return packets

    def drain_input_reports(self) -> List[bytes]:
        """Non-blockingly drains queued HID input reports (e.g. Off-Hook greeting echoes)."""
        with self._lock:
            return self._drain_packets_locked()

    def force_unmute_and_listen(self) -> bool:
        """Forces Anker firmware out of any latched standalone/call mute into LISTENING (0x03 -> 0x11)."""
        with self._lock:
            self._write_locked("MUTED")
            if self._custom_write_fn is None:
                time.sleep(0.025)
            ok = self._write_locked("LISTENING")
            if self._custom_write_fn is None:
                time.sleep(0.025)
            self._drain_packets_locked()
            return ok

    def poll_hardware_mute_state(self, current_muted: bool) -> Optional[bool]:
        """Synchronizes with Anker physical Mute button using absolute Telephony PhoneMute (0x02 bit 2).

        Hardware protocol (decoded from Anker PowerConf A3321 HID report descriptor):
        - Report 0x02 (Telephony): byte 1 bit 0 (0x01) is Hook Switch; bit 2 (0x04) is ABSOLUTE
          Phone Mute state (`02 07 00` = hardware muted, `02 03 00` = hardware unmuted).
          Evaluating bit 2 as absolute state handles BOTH physical Mute (`False -> True`) AND
          physical Unmute (`True -> False`) while naturally ignoring `[02 03 00]` Off-Hook echoes
          when already unmuted!
        - Report 0x01 (Consumer Control): byte 1 bit 2 (0x04) is momentary Consumer Mute press.
        """
        with self._lock:
            packets = self._drain_packets_locked()
        if not packets:
            return None
        desired = bool(current_muted)
        changed = False
        for pkt in packets:
            if len(pkt) < 2:
                continue
            rep_id = pkt[0]
            b1 = pkt[1]
            if rep_id == POWERCONF_TELEPHONY_REPORT_ID:
                if (b1 & 0x01) != 0:  # Active Off-Hook report
                    hw_muted = (b1 & POWERCONF_INPUT_MUTE_BIT) != 0
                    if hw_muted != desired:
                        desired = hw_muted
                        changed = True
                elif (b1 & POWERCONF_INPUT_MUTE_BIT) != 0:
                    if not desired:
                        desired = True
                        changed = True
            elif rep_id == POWERCONF_CONSUMER_REPORT_ID:
                if (b1 & POWERCONF_INPUT_MUTE_BIT) != 0:
                    desired = not desired
                    changed = True
        return desired if (changed and desired != bool(current_muted)) else None

    def poll_mute_button_pressed(self) -> bool:
        """Backward-compatible wrapper returning True when hardware mute transitions from False -> True."""
        res = self.poll_hardware_mute_state(False)
        return bool(res)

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


def _match_powerconf_endpoint_line(line: str, card_idx: int, alsa_id: str, prefix: str) -> Optional[str]:
    cols = line.split("\t")
    if len(cols) < 2:
        return None
    ep_name = cols[1].strip()
    if prefix == "alsa_input" and ".monitor" in ep_name:
        return None
    if ep_name in ("gemma_powerconf_in", "gemma_powerconf_out"):
        return None
    low = line.lower()
    if (
        ep_name.startswith(f"{prefix}.{card_idx}.")
        or alsa_id.lower() in low
        or "powerconf" in low
    ):
        return ep_name
    return None


def resolve_powerconf_pa_source(cfg: GemmaOSConfig) -> str:
    """Finds the live PulseAudio capture source name for PowerConf (e.g. alsa_input.0.mono-fallback)."""
    found = discover_alsa_card_by_name(cfg.powerconf_card_name)
    card_idx, alsa_id = found if found is not None else (0, cfg.powerconf_card_name)
    try:
        out = subprocess.check_output(
            ["pactl", "list", "short", "sources"],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
        ).decode("utf-8", errors="replace")
        for ln in out.splitlines():
            ep = _match_powerconf_endpoint_line(ln, card_idx, alsa_id, "alsa_input")
            if ep:
                return ep
    except (OSError, subprocess.SubprocessError):
        pass
    return f"alsa_input.{card_idx}.mono-fallback"


def sync_powerconf_capture_hardware_mute(
    cfg: GemmaOSConfig,
    source_name: str,
    *,
    muted: bool,
    sink_name: Optional[str] = None,
) -> None:
    """Synchronizes both PulseAudio source mute and Anker USB Audio Class Feature Unit (FU_MUTE).

    Crucial Anker PowerConf A3321 hardware quirk:
    - Direct ALSA `hw:` returns digital zeros, and USB Audio Class `Mic Capture Switch` (FU_MUTE)
      can stay latched muted in Anker DSP firmware across call hangup unless pulsed `off -> on`!
    - `Keep Interface` lives on `iface=CARD`, NOT default `iface=MIXER`.
    """
    found = discover_alsa_card_by_name(cfg.powerconf_card_name)
    alsa_id = found[1] if found is not None else cfg.powerconf_card_name

    cmds: List[List[str]] = []
    if muted:
        cmds.extend(
            [
                ["pactl", "set-source-mute", source_name, "1"],
                ["amixer", "-c", alsa_id, "cset", "name=Mic Capture Switch", "off"],
            ]
        )
    else:
        cmds.extend(
            [
                ["amixer", "-c", alsa_id, "cset", "iface=CARD,name=Keep Interface", "on"],
                ["amixer", "-c", alsa_id, "cset", "name=PCM Playback Switch", "on"],
                ["amixer", "-c", alsa_id, "sset", "PCM", "85%"],
                # Explicit off -> on USB Audio Class SET_CUR FU_MUTE=0 wake pulse to Anker DSP!
                ["amixer", "-c", alsa_id, "cset", "name=Mic Capture Switch", "off"],
                ["amixer", "-c", alsa_id, "cset", "name=Mic Capture Switch", "on"],
                ["amixer", "-c", alsa_id, "cset", "name=Mic Capture Volume", "7248"],
                ["pactl", "set-source-mute", source_name, "0"],
                ["pactl", "set-source-volume", source_name, "100%"],
            ]
        )
        if sink_name:
            cmds.append(["pactl", "set-sink-mute", sink_name, "0"])

    for cmd in cmds:
        try:
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def ensure_powerconf_pulseaudio_endpoints(
    cfg: GemmaOSConfig,
    run_cmd_fn: Optional[Callable[[List[str]], Tuple[int, str]]] = None,
    cards_proc_path: str = "/proc/asound/cards",
) -> Tuple[str, str]:
    """Registers Anker PowerConf via PulseAudio `module-alsa-card` (never silent raw `hw:`)."""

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
    found = discover_alsa_card_by_name(cfg.powerconf_card_name, cards_proc_path=cards_proc_path)
    if found is None:
        raise RuntimeError(
            f"Anker PowerConf ALSA card matching '{cfg.powerconf_card_name}' not found in {cards_proc_path}"
        )
    card_idx, alsa_id = found

    # Remove any legacy raw `hw:` module-alsa-source / module-alsa-sink (`gemma_powerconf_*`),
    # because raw ALSA `hw:` lacks HW_MUTE_CTRL and returns all-zero PCM on PowerConf A3321!
    _, mods_out = runner(["pactl", "list", "short", "modules"])
    for ln in mods_out.splitlines():
        if "gemma_powerconf_in" in ln or "gemma_powerconf_out" in ln:
            mod_id = ln.split("\t", 1)[0].strip()
            if mod_id.isdigit():
                runner(["pactl", "unload-module", mod_id])

    _, sources_out = runner(["pactl", "list", "short", "sources"])
    _, sinks_out = runner(["pactl", "list", "short", "sinks"])

    source_name: Optional[str] = None
    for ln in sources_out.splitlines():
        source_name = _match_powerconf_endpoint_line(ln, card_idx, alsa_id, "alsa_input")
        if source_name:
            break

    sink_name: Optional[str] = None
    for ln in sinks_out.splitlines():
        sink_name = _match_powerconf_endpoint_line(ln, card_idx, alsa_id, "alsa_output")
        if sink_name:
            break

    if source_name is None or sink_name is None:
        rc, _ = runner(
            [
                "pactl",
                "load-module",
                "module-alsa-card",
                f"device_id={card_idx}",
                f"name={card_idx}",
            ]
        )
        if rc != 0:
            rc2, _ = runner(
                [
                    "pactl",
                    "load-module",
                    "module-alsa-card",
                    f"device_id={alsa_id}",
                    f"name={card_idx}",
                ]
            )
            if rc2 != 0:
                raise RuntimeError(f"Failed to load PulseAudio module-alsa-card for PowerConf card {card_idx}")

        runner(
            [
                "pactl",
                "set-card-profile",
                f"alsa_card.{card_idx}",
                "output:analog-stereo+input:mono-fallback",
            ]
        )

        _, sources_out = runner(["pactl", "list", "short", "sources"])
        _, sinks_out = runner(["pactl", "list", "short", "sinks"])
        for ln in sources_out.splitlines():
            source_name = _match_powerconf_endpoint_line(ln, card_idx, alsa_id, "alsa_input")
            if source_name:
                break
        for ln in sinks_out.splitlines():
            sink_name = _match_powerconf_endpoint_line(ln, card_idx, alsa_id, "alsa_output")
            if sink_name:
                break

        if source_name is None:
            source_name = f"alsa_input.{card_idx}.mono-fallback"
        if sink_name is None:
            sink_name = f"alsa_output.{card_idx}.analog-stereo"

    if run_cmd_fn is None:
        sync_powerconf_capture_hardware_mute(
            cfg,
            source_name,
            muted=False,
            sink_name=sink_name,
        )

    return source_name, sink_name


_FIRST_CLAUSE_PROSODIC_RE = re.compile(r"([:;—\u2014]|,\s+|\s+-\s+)\s*")


def split_sentences_for_streaming(text: str, *, fast_first_clause: bool = True) -> List[str]:
    """Splits spoken text into streaming synthesis chunks, breaking a long opener at its first prosodic clause."""
    cleaned = re.sub(r"[`*_#>]+", " ", text).strip()
    raw_lines = [ln.strip() for ln in re.split(r"\n+", cleaned) if ln.strip()]
    parts: List[str] = []
    for ln in raw_lines:
        parts.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(ln) if s.strip())
    if fast_first_clause and parts and len(parts[0]) >= 46:
        first = parts[0]
        m = _FIRST_CLAUSE_PROSODIC_RE.search(first, 18)
        if m is not None and m.start(0) <= 88 and (len(first) - m.end()) >= 14:
            cut_end = m.start(0) + len(m.group(1).rstrip())
            head = first[:cut_end].strip()
            tail = first[m.end() :].strip()
            if head and tail:
                parts = [head, tail] + parts[1:]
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


_ESPEAK_IPA_CACHE: "collections.OrderedDict[Tuple[str, str], List[List[int]]]" = collections.OrderedDict()
_ESPEAK_CACHE_LOCK = threading.Lock()
_ESPEAK_CACHE_MAX = 512


def _reset_current_thread_nice_to_normal() -> None:
    """Ensures background TTS synthesis/playback threads run at NI=0 instead of inheriting Ears NI=-14."""
    try:
        cur = os.nice(0)
        if cur < 0:
            os.nice(-cur)
    except OSError:
        pass


def espeak_to_kokoro_codepoints(text: str, voice_name: str) -> Optional[List[List[int]]]:
    """Converts text to Kokoro Misaki IPA codepoints via espeak-ng (cached, zero OOV word skips)."""
    lang_flag = "en-gb" if voice_name.startswith("b") else "en-us"
    cache_key = (lang_flag, text)
    with _ESPEAK_CACHE_LOCK:
        hit = _ESPEAK_IPA_CACHE.get(cache_key)
        if hit is not None:
            _ESPEAK_IPA_CACHE.move_to_end(cache_key)
            return hit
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
    codepoints = [[ord(ch) for ch in ipa]]
    with _ESPEAK_CACHE_LOCK:
        _ESPEAK_IPA_CACHE[cache_key] = codepoints
        if len(_ESPEAK_IPA_CACHE) > _ESPEAK_CACHE_MAX:
            _ESPEAK_IPA_CACHE.popitem(last=False)
    return codepoints


class InterruptibleKokoroMouth:
    """Streams Kokoro-82M TTS at 48 kHz to PowerConf with <50 ms barge-in cutoff."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        pa_sink: str,
        recorder: Optional[ProcessFlightRecorder] = None,
    ) -> None:
        import sherpa_onnx

        self.cfg = cfg
        self.pa_sink = pa_sink
        self.recorder = recorder or ProcessFlightRecorder(cfg, proc_name="voice_daemon")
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
                num_threads=cfg.tts_num_threads,
            ),
            max_num_sentences=1,
        )
        if not tts_cfg.validate():
            raise ValueError("Invalid Kokoro TTS configuration")

        if cfg.cpu_pinning_enabled:
            safety_set = set(parse_cpu_core_set(cfg.safety_reserved_cpu_cores))
            tts_cores = [c for c in parse_cpu_core_set(cfg.voice_tts_cpu_cores) if c not in safety_set]
            self.tts_cores_spec = ",".join(str(c) for c in tts_cores) or cfg.voice_tts_cpu_cores
            apply_thread_or_process_affinity(self.tts_cores_spec, pid_or_tid=0)
        else:
            self.tts_cores_spec = cfg.voice_tts_cpu_cores

        self._sherpa = sherpa_onnx
        _reset_current_thread_nice_to_normal()
        self.tts = sherpa_onnx.OfflineTts(tts_cfg)
        self.voice_sid = _KOKORO_VOICES.get(cfg.tts_voice_name, _KOKORO_VOICES["af_heart"])

        self._synth_lock = threading.Lock()
        self._lock = threading.Lock()
        self._barge_in = threading.Event()
        self._speaking = threading.Event()
        self._active_paplay: Optional[subprocess.Popen] = None
        self._worker: Optional[threading.Thread] = None
        self._live_queue: Optional["queue.Queue[Optional[str]]"] = None
        self._live_stream_id = 0
        self._pcm_cache: Dict[str, bytes] = {}
        # Persistent NI=0 synthesis pool pinned strictly to VOICE_TTS_CPU_CORES (4,5,6,7)
        # so Kokoro NEVER inherits Ears NI=-14 or preempts llama-server on Cores 0-3!
        self._synth_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro-synth")
        self._synth_pool.submit(self._pin_tts_thread_normal_priority).result(timeout=3.0)

    def _pin_tts_thread_normal_priority(self) -> None:
        _reset_current_thread_nice_to_normal()
        if self.cfg.cpu_pinning_enabled:
            apply_thread_or_process_affinity(
                self.tts_cores_spec,
                pid_or_tid=threading.get_native_id(),
            )

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def barge_in(self) -> bool:
        """Immediately aborts active playback and queued sentences. Returns True once per utterance."""
        with self._lock:
            was_speaking = self._speaking.is_set()
            self._barge_in.set()
            self._speaking.clear()
            q = self._live_queue
            if q is not None:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            proc = self._active_paplay
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        return was_speaking

    def synthesize_sentence(self, sentence: str):
        import numpy as np

        with self._synth_lock:
            gen_cfg = self._sherpa.GenerationConfig()
            gen_cfg.sid = self.voice_sid
            gen_cfg.speed = self.cfg.tts_speed
            codepoints = espeak_to_kokoro_codepoints(sentence, self.cfg.tts_voice_name)
            if codepoints is not None:
                gen_cfg.phoneme_codepoints = codepoints
            audio = self.tts.generate(sentence, gen_cfg)
        return np.array(audio.samples, dtype=np.float32), int(audio.sample_rate)

    def _synthesize_48k_pcm(self, sentence: str, *, turn_id: int = 0) -> bytes:
        self._pin_tts_thread_normal_priority()
        cached = self._pcm_cache.get(sentence)
        if cached is not None:
            return cached
        import numpy as np
        from scipy.signal import resample_poly

        with self.recorder.span(
            "VOICE.KOKORO",
            "kokoro_clause_synth",
            turn_id=turn_id,
            meta={"chars": len(sentence)},
        ) as sp_meta:
            up_factor = self.cfg.audio_sample_rate_hz // self.cfg.kokoro_sample_rate_hz
            samples, _ = self.synthesize_sentence(sentence)
            if samples.size == 0:
                sp_meta["audio_ms"] = 0.0
                return b""
            sp_meta["audio_ms"] = round((float(samples.size) / max(1, self.cfg.kokoro_sample_rate_hz)) * 1000.0, 1)
            samples_48k = (
                resample_poly(samples, up_factor, 1).astype(np.float32)
                if up_factor > 1
                else samples
            )
            return (np.clip(samples_48k, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

    def warm_phrase_cache(self, phrases: List[str]) -> None:
        """Pre-synthesizes short wake/standby phrases in RAM for <15 ms instant response."""
        for phr in phrases:
            for sent in split_sentences_for_streaming(phr):
                if sent not in self._pcm_cache:
                    pcm = self._synthesize_48k_pcm(sent)
                    if pcm:
                        self._pcm_cache[sent] = pcm

    def speak_async(
        self,
        text: str,
        on_complete: Optional[Callable[[bool], None]] = None,
        on_first_audio: Optional[Callable[[float], None]] = None,
    ) -> bool:
        """Interrupts any previous speech and begins streaming new sentences asynchronously."""
        self.barge_in()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)

        sentences = split_sentences_for_streaming(text)
        if not sentences:
            return False

        t_req_mono = time.monotonic()
        self._barge_in.clear()
        self._speaking.set()
        self._worker = threading.Thread(
            target=self._stream_sentences_worker,
            args=(sentences, on_complete, on_first_audio, t_req_mono),
            daemon=True,
        )
        self._worker.start()
        return True

    def _stream_sentences_worker(
        self,
        sentences: List[str],
        on_complete: Optional[Callable[[bool], None]] = None,
        on_first_audio: Optional[Callable[[float], None]] = None,
        t_req_mono: Optional[float] = None,
    ) -> None:
        self._pin_tts_thread_normal_priority()

        t0_tts = t_req_mono if t_req_mono is not None else time.monotonic()
        reported_first = False

        try:
            next_future: Optional[Future] = self._synth_pool.submit(self._synthesize_48k_pcm, sentences[0])
            for idx in range(len(sentences)):
                if self._barge_in.is_set() or next_future is None:
                    break
                pcm_s16 = next_future.result()
                next_future = (
                    self._synth_pool.submit(self._synthesize_48k_pcm, sentences[idx + 1])
                    if (idx + 1 < len(sentences) and not self._barge_in.is_set())
                    else None
                )
                if self._barge_in.is_set() or not pcm_s16:
                    continue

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

                if not reported_first:
                    reported_first = True
                    first_ms = round(max(0.5, (time.monotonic() - t0_tts) * 1000.0), 1)
                    if on_first_audio is not None:
                        try:
                            on_first_audio(first_ms)
                        except Exception:
                            pass

                try:
                    with self.recorder.span("VOICE.KOKORO", "paplay_clause_out", meta={"clause_idx": idx}):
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

    def begin_streaming_utterance(
        self,
        *,
        on_complete: Optional[Callable[[bool], None]] = None,
        on_first_audio: Optional[Callable[[float], None]] = None,
        t_req_mono: Optional[float] = None,
    ) -> int:
        """Opens a live clause-streaming TTS session fed incrementally while 26B generates tokens."""
        self.barge_in()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)

        q: "queue.Queue[Optional[str]]" = queue.Queue()
        with self._lock:
            self._live_stream_id += 1
            sid = self._live_stream_id
            self._live_queue = q
            self._barge_in.clear()
            self._speaking.set()

        t0 = t_req_mono if t_req_mono is not None else time.monotonic()
        self._worker = threading.Thread(
            target=self._live_queue_worker,
            args=(sid, q, on_complete, on_first_audio, t0),
            daemon=True,
        )
        self._worker.start()
        return sid

    def feed_streaming_clause(self, stream_id: int, text_chunk: str, *, is_first: bool = False) -> int:
        """Pushes a streamed LLM clause into Kokoro synthesis immediately."""
        with self._lock:
            if stream_id != self._live_stream_id or self._live_queue is None or self._barge_in.is_set():
                return 0
            q = self._live_queue
        sub_clauses = split_sentences_for_streaming(text_chunk, fast_first_clause=is_first)
        fed = 0
        for sc in sub_clauses:
            if sc:
                q.put(sc)
                fed += 1
        return fed

    def end_streaming_utterance(self, stream_id: int) -> None:
        """Signals that the LLM token stream has completed so remaining queued audio finishes cleanly."""
        with self._lock:
            if stream_id == self._live_stream_id and self._live_queue is not None:
                self._live_queue.put(None)

    def _live_queue_worker(
        self,
        stream_id: int,
        q: "queue.Queue[Optional[str]]",
        on_complete: Optional[Callable[[bool], None]],
        on_first_audio: Optional[Callable[[float], None]],
        t0_tts: float,
    ) -> None:
        self._pin_tts_thread_normal_priority()

        reported_first = False
        clause_idx = 0
        try:
            pending_future: Optional[Future] = None
            while not self._barge_in.is_set():
                if pending_future is None:
                    try:
                        clause = q.get(timeout=45.0)
                    except queue.Empty:
                        break
                    if clause is None or self._barge_in.is_set():
                        break
                    pending_future = self._synth_pool.submit(self._synthesize_48k_pcm, clause)

                pcm_s16 = pending_future.result()
                pending_future = None

                # Opportunistically start prefetch-synthesizing the next already-arrived clause!
                if not self._barge_in.is_set():
                    try:
                        nxt = q.get_nowait()
                        if nxt is None:
                            q_done = True
                        else:
                            q_done = False
                            pending_future = self._synth_pool.submit(self._synthesize_48k_pcm, nxt)
                    except queue.Empty:
                        q_done = False
                else:
                    q_done = True

                if self._barge_in.is_set() or not pcm_s16:
                    if q_done:
                        break
                    continue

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

                if not reported_first:
                    reported_first = True
                    first_ms = round(max(0.5, (time.monotonic() - t0_tts) * 1000.0), 1)
                    if on_first_audio is not None:
                        try:
                            on_first_audio(first_ms)
                        except Exception:
                            pass

                try:
                    with self.recorder.span("VOICE.KOKORO", "paplay_clause_out", meta={"clause_idx": clause_idx}):
                        if proc.stdin is not None:
                            proc.stdin.write(pcm_s16)
                            proc.stdin.close()
                        proc.wait()
                    clause_idx += 1
                except BrokenPipeError:
                    pass
                finally:
                    with self._lock:
                        self._active_paplay = None

                if q_done:
                    break
        finally:
            was_interrupted = self._barge_in.is_set()
            with self._lock:
                if self._live_stream_id == stream_id:
                    self._live_queue = None
                    self._speaking.clear()
            if on_complete is not None:
                on_complete(was_interrupted)


def _build_offline_recognizer(cfg: GemmaOSConfig) -> Tuple[Any, str]:
    """Builds the configured non-LLM offline ASR recognizer (Moonshine -> Parakeet -> SenseVoice)."""
    import sherpa_onnx

    pref = cfg.asr_backend
    order: List[str]
    if pref == "moonshine":
        order = ["moonshine", "parakeet", "sensevoice"]
    elif pref == "parakeet":
        order = ["parakeet", "moonshine", "sensevoice"]
    elif pref == "sensevoice":
        order = ["sensevoice", "moonshine", "parakeet"]
    else:
        order = ["moonshine", "parakeet", "sensevoice"]

    for candidate in order:
        if candidate == "moonshine":
            mdir = cfg.moonshine_model_dir
            prep = os.path.join(mdir, "preprocess.onnx")
            enc = os.path.join(mdir, "encode.int8.onnx")
            unc = os.path.join(mdir, "uncached_decode.int8.onnx")
            cac = os.path.join(mdir, "cached_decode.int8.onnx")
            tok = os.path.join(mdir, "tokens.txt")
            if all(os.path.isfile(p) for p in (prep, enc, unc, cac, tok)):
                rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
                    preprocessor=prep,
                    encoder=enc,
                    uncached_decoder=unc,
                    cached_decoder=cac,
                    tokens=tok,
                    num_threads=cfg.asr_num_threads,
                    provider="cpu",
                )
                return rec, "moonshine-base-en-int8"
        elif candidate == "parakeet":
            pdir = cfg.parakeet_model_dir
            enc = os.path.join(pdir, "encoder.int8.onnx")
            dec = os.path.join(pdir, "decoder.int8.onnx")
            joi = os.path.join(pdir, "joiner.int8.onnx")
            tok = os.path.join(pdir, "tokens.txt")
            if all(os.path.isfile(p) for p in (enc, dec, joi, tok)):
                stt_cores = compute_non_safety_stt_cores(cfg)
                eff_threads = max(1, min(cfg.voice_stt_precedence_threads, len(stt_cores)))
                rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=enc,
                    decoder=dec,
                    joiner=joi,
                    tokens=tok,
                    num_threads=eff_threads,
                    sample_rate=cfg.asr_sample_rate_hz,
                    model_type="nemo_transducer",
                    provider="cpu",
                )
                return rec, "parakeet-tdt-0.6b-v2-int8"
        elif candidate == "sensevoice":
            sv_model = os.path.join(cfg.sensevoice_model_dir, "model.int8.onnx")
            sv_tokens = os.path.join(cfg.sensevoice_model_dir, "tokens.txt")
            if os.path.isfile(sv_model) and os.path.isfile(sv_tokens):
                rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=sv_model,
                    tokens=sv_tokens,
                    language=cfg.asr_language,
                    use_itn=True,
                    num_threads=cfg.asr_num_threads,
                    sample_rate=cfg.asr_sample_rate_hz,
                    feature_dim=80,
                    provider="cpu",
                )
                return rec, "sensevoice-small-int8"

    raise FileNotFoundError(
        f"No valid ASR model found across moonshine ({cfg.moonshine_model_dir}), "
        f"parakeet ({cfg.parakeet_model_dir}), or sensevoice ({cfg.sensevoice_model_dir})"
    )


class AlwaysOpenPowerConfEars:
    """Direct 16 kHz parec capture + 450 ms pre-roll ring + microWakeWord/KWS + Moonshine/Parakeet ASR."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        pa_source: str,
        recorder: Optional[ProcessFlightRecorder] = None,
    ) -> None:
        import numpy as np
        import sherpa_onnx

        self.cfg = cfg
        self.pa_source = pa_source
        self.recorder = recorder or ProcessFlightRecorder(cfg, proc_name="voice_daemon")
        if not os.path.isfile(cfg.silero_vad_model_path):
            raise FileNotFoundError(f"Silero VAD ONNX not found at {cfg.silero_vad_model_path}")

        # 1. Bind STT C++ threadpool across all non-safety cores (strictly excluding safety cores 0,1)
        self.stt_precedence_cores = compute_non_safety_stt_cores(cfg)
        self.stt_cores_spec = ",".join(str(c) for c in self.stt_precedence_cores)
        if cfg.cpu_pinning_enabled and self.stt_precedence_cores:
            apply_thread_or_process_affinity(
                self.stt_cores_spec,
                pid_or_tid=threading.get_native_id(),
            )

        try:
            cur_nice = os.nice(0)
            target_nice = int(cfg.voice_realtime_nice)
            if cur_nice > target_nice:
                os.nice(target_nice - cur_nice)
        except OSError:
            pass

        self.recognizer, self.active_asr_backend = _build_offline_recognizer(cfg)

        # 2. Pin streaming 16kHz wakeword/VAD polling thread strictly to dedicated L2 wakeword cores (4,5)
        safety_set = set(parse_cpu_core_set(cfg.safety_reserved_cpu_cores))
        wake_cores = [c for c in parse_cpu_core_set(cfg.voice_asr_cpu_cores) if c not in safety_set]
        self.wakeword_cores_spec = ",".join(str(c) for c in wake_cores) or cfg.voice_asr_cpu_cores
        if cfg.cpu_pinning_enabled:
            apply_thread_or_process_affinity(
                self.wakeword_cores_spec,
                pid_or_tid=threading.get_native_id(),
            )
        self.wakeword_engine = HybridAcousticWakeWordEngine(cfg)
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
        self._ring_capacity = max(8000, int(cfg.asr_sample_rate_hz * 2.5))
        self._ring_buf = np.zeros(self._ring_capacity, dtype=np.float32)
        self._total_samples_fed = 0
        self._pending_wake_event: Optional[WakeDetectionEvent] = None
        self.last_wake_event: Optional[WakeDetectionEvent] = None
        self.last_capture_timings: Dict[str, float] = {}
        self._speech_active_onset_mono: Optional[float] = None
        self._last_wake_chunk_ms: float = 0.0
        self._stream_proc: Optional[subprocess.Popen] = None
        self._verified_live_pcm = False
        self._startup_zero_chunks = 0
        self._ensure_stream()

    def _ensure_stream(self) -> None:
        if self._stream_proc is not None and self._stream_proc.poll() is None:
            return

        target_nice = int(self.cfg.voice_realtime_nice)

        def _parec_preexec() -> None:
            try:
                cur = os.nice(0)
                if cur > target_nice:
                    os.nice(target_nice - cur)
            except OSError:
                pass

        # Direct 16 kHz capture from PulseAudio eliminates stateless 32 ms Python FIR block clicks & 36% idle CPU
        self._stream_proc = subprocess.Popen(
            [
                "parec",
                f"--device={self.pa_source}",
                f"--rate={self.cfg.asr_sample_rate_hz}",
                "--channels=1",
                "--format=s16le",
                f"--latency-msec={self.cfg.audio_capture_latency_ms}",
                "--raw",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            preexec_fn=_parec_preexec if os.name == "posix" else None,
        )
        if self.cfg.cpu_pinning_enabled and self._stream_proc.pid:
            apply_thread_or_process_affinity(self.wakeword_cores_spec, pid_or_tid=self._stream_proc.pid)

    def read_probe_stats(self, duration_sec: float = 0.4) -> Dict[str, Any]:
        """Captures a brief window of 16 kHz samples and returns peak & RMS liveness stats."""
        import numpy as np

        self._ensure_stream()
        assert self._stream_proc is not None and self._stream_proc.stdout is not None
        n_bytes = max(1600, int(self.cfg.asr_sample_rate_hz * duration_sec) * 2)
        raw = self._stream_proc.stdout.read(n_bytes)
        if not raw or len(raw) < 2:
            return {"samples": 0, "nonzero": 0, "peak": 0, "rms": 0.0}
        pcm = np.frombuffer(raw, dtype=np.int16)
        peak = int(np.max(np.abs(pcm))) if pcm.size else 0
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if pcm.size else 0.0
        nz = int(np.count_nonzero(pcm))
        return {"samples": int(pcm.size), "nonzero": nz, "peak": peak, "rms": round(rms, 2)}

    def _prepend_preroll(self, seg_start: int, seg_samples: Any) -> Any:
        """Prepends up to `cfg.audio_preroll_ms` preceding samples from the circular ring buffer."""
        import numpy as np

        preroll_n = int(self.cfg.asr_sample_rate_hz * self.cfg.audio_preroll_ms / 1000.0)
        if preroll_n <= 0 or self._total_samples_fed <= 0:
            return seg_samples
        clamped_end = min(int(seg_start), self._total_samples_fed)
        earliest_in_ring = max(0, self._total_samples_fed - self._ring_capacity)
        want_start = max(earliest_in_ring, clamped_end - preroll_n)
        if clamped_end <= want_start:
            return seg_samples
        idxs = np.arange(want_start, clamped_end, dtype=np.int64) % self._ring_capacity
        return np.concatenate([self._ring_buf[idxs], seg_samples])

    def poll_next_utterance(
        self,
        *,
        muted: bool = False,
        standby_wakeword_only: bool = False,
        on_speech_onset: Optional[Callable[[], None]] = None,
    ) -> Optional[str]:
        """Streams 16 kHz PCM continuously, runs acoustic wakeword + pre-rolled ASR, and returns transcript."""
        import numpy as np

        self._ensure_stream()
        self.last_wake_event = None
        vad_window = 512  # 32 ms @ 16 kHz
        bytes_per_chunk = vad_window * 2  # int16 = 2 bytes

        assert self._stream_proc is not None and self._stream_proc.stdout is not None
        raw = self._stream_proc.stdout.read(bytes_per_chunk)
        if not raw or len(raw) < bytes_per_chunk:
            self._ensure_stream()
            return None

        if muted:
            self._startup_zero_chunks = 0
            self._pending_wake_event = None
            self._speech_active_onset_mono = None
            self.wakeword_engine.reset()
            while not self.vad.empty():
                self.vad.pop()
            if hasattr(self.vad, "reset"):
                self.vad.reset()
            return None

        pcm_i16 = np.frombuffer(raw, dtype=np.int16)
        if not self._verified_live_pcm:
            peak = int(np.max(np.abs(pcm_i16))) if pcm_i16.size else 0
            if peak > 0:
                self._verified_live_pcm = True
                self._startup_zero_chunks = 0
                rms = float(np.sqrt(np.mean(pcm_i16.astype(np.float32) ** 2)))
                _voice_log(
                    f"PowerConf 6-mic hardware AEC 16 kHz stream verified live "
                    f"(peak={peak}, rms={rms:.1f}, asr={self.active_asr_backend}, "
                    f"wake={','.join(self.wakeword_engine.active_backends())})"
                )

        raw_f32 = pcm_i16.astype(np.float32) / 32768.0
        if abs(self.cfg.audio_digital_pregain - 1.0) > 1e-3:
            chunk_16k = np.tanh(raw_f32 * self.cfg.audio_digital_pregain).astype(np.float32)
            wake_pcm_s16 = (np.clip(chunk_16k, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        else:
            chunk_16k = raw_f32
            wake_pcm_s16 = raw

        # Write into sample-accurate 2.5s circular pre-roll ring buffer
        write_idxs = np.arange(
            self._total_samples_fed,
            self._total_samples_fed + vad_window,
            dtype=np.int64,
        ) % self._ring_capacity
        self._ring_buf[write_idxs] = chunk_16k
        self._total_samples_fed += vad_window

        # Continuous streaming acoustic wakeword evaluation (<1.5% CPU)
        if self.cfg.voice_wakeword_enabled:
            t_wk0 = time.monotonic()
            ev = self.wakeword_engine.process_chunk(wake_pcm_s16, chunk_16k)
            self._last_wake_chunk_ms = round((time.monotonic() - t_wk0) * 1000.0, 2)
            if ev is not None:
                self._pending_wake_event = ev

        self.vad.accept_waveform(chunk_16k)
        speech_now = bool(hasattr(self.vad, "is_speech_detected") and self.vad.is_speech_detected())
        if speech_now and self._speech_active_onset_mono is None:
            self._speech_active_onset_mono = time.monotonic()

        # Instantaneous barge-in trigger while operator is mid-sentence!
        if (
            on_speech_onset is not None
            and (not standby_wakeword_only or self._pending_wake_event is not None)
            and speech_now
        ):
            on_speech_onset()

        if not self.vad.empty():
            t_vad_pop = time.monotonic()
            segment = self.vad.front
            seg_start = int(getattr(segment, "start", self._total_samples_fed - len(segment.samples)))
            seg_raw = np.array(segment.samples, dtype=np.float32)
            self.vad.pop()

            speech_audio_ms = round((len(seg_raw) / float(max(1, self.cfg.asr_sample_rate_hz))) * 1000.0, 1)
            if self._speech_active_onset_mono is not None:
                total_capture_ms = max(speech_audio_ms, (t_vad_pop - self._speech_active_onset_mono) * 1000.0)
                vad_endpoint_ms = round(max(20.0, total_capture_ms - speech_audio_ms), 1)
            else:
                vad_endpoint_ms = round(self.cfg.vad_min_silence_seconds * 1000.0, 1)
            self._speech_active_onset_mono = None

            t_wflush0 = time.monotonic()
            if (
                standby_wakeword_only
                and self._pending_wake_event is None
                and self.wakeword_engine.has_acoustic_spotter
            ):
                tail_ev = self.wakeword_engine.flush_utterance_tail()
                if tail_ev is not None:
                    self._pending_wake_event = tail_ev
            wake_verify_ms = round(self._last_wake_chunk_ms + (time.monotonic() - t_wflush0) * 1000.0, 1)

            wake_ev = self._pending_wake_event
            self._pending_wake_event = None
            self.last_wake_event = wake_ev

            # In wake-standby, skip heavy ASR on long background chatter (>5s) if no acoustic spotter fired
            if (
                standby_wakeword_only
                and wake_ev is None
                and self.wakeword_engine.has_acoustic_spotter
                and len(seg_raw) > int(self.cfg.asr_sample_rate_hz * 5.0)
            ):
                return None

            if on_speech_onset is not None and (not standby_wakeword_only or wake_ev is not None):
                on_speech_onset()

            t_stt0 = time.monotonic()
            stt_ep0 = time.time()
            samples_16k = self._prepend_preroll(seg_start, seg_raw)
            if self.cfg.audio_wavelet_denoise_enabled:
                from .wavelets import wavelet_denoise_speech_16k

                samples_16k = wavelet_denoise_speech_16k(samples_16k)
            # Temporarily widen caller thread across all 6 non-safety STT cores during decode_stream
            if self.cfg.cpu_pinning_enabled and self.stt_cores_spec:
                apply_thread_or_process_affinity(
                    self.stt_cores_spec,
                    pid_or_tid=threading.get_native_id(),
                )
            try:
                stream = self.recognizer.create_stream()
                stream.accept_waveform(self.cfg.asr_sample_rate_hz, samples_16k)
                self.recognizer.decode_stream(stream)
            finally:
                if self.cfg.cpu_pinning_enabled and self.wakeword_cores_spec:
                    apply_thread_or_process_affinity(
                        self.wakeword_cores_spec,
                        pid_or_tid=threading.get_native_id(),
                    )
            stt_decode_ms = round((time.monotonic() - t_stt0) * 1000.0, 1)
            stt_ep1 = time.time()
            rtf = round(stt_decode_ms / max(1.0, speech_audio_ms), 3)
            self.recorder.emit(
                "VOICE.EARS",
                "stt_decode",
                start_epoch=stt_ep0,
                end_epoch=stt_ep1,
                duration_ms=stt_decode_ms,
                meta={
                    "speech_audio_ms": speech_audio_ms,
                    "vad_endpoint_ms": vad_endpoint_ms,
                    "wakeword_ms": max(0.2, wake_verify_ms),
                    "rtf": rtf,
                    "backend": self.active_asr_backend,
                },
            )
            self.last_capture_timings = {
                "speech_audio_ms": speech_audio_ms,
                "vad_endpoint_ms": vad_endpoint_ms,
                "wakeword_ms": max(0.2, wake_verify_ms),
                "stt_decode_ms": stt_decode_ms,
            }
            text = stream.result.text.strip()
            if self.cfg.asr_language.lower().startswith("en"):
                text = re.sub(r"[\u3000-\u9fff\uf900-\ufaff]+", " ", text).strip()
                if len(re.findall(r"[A-Za-z0-9]", text)) < 2:
                    return self.cfg.voice_wakeword_phrase if wake_ev is not None else None
            elif len(_WORD_CHAR_RE.findall(text)) < 2:
                return self.cfg.voice_wakeword_phrase if wake_ev is not None else None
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
    tmp_path = f"{target_path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
    os.replace(tmp_path, target_path)


def _update_control_json_locked(
    control_path: str,
    mutator_fn: Callable[[Dict[str, Any]], None],
) -> Dict[str, Any]:
    """Cross-process flock-serialized read-modify-write for voice_control.json."""
    os.makedirs(os.path.dirname(os.path.abspath(control_path)), exist_ok=True)
    lock_path = f"{control_path}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        ctrl = _read_json_if_exists(control_path)
        mutator_fn(ctrl)
        _atomic_write_json(control_path, ctrl)
        return ctrl
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def should_extend_wake_window_after_tts(
    *,
    interrupted: bool,
    closing_to_standby: bool,
    wakeword_enabled: bool,
    reengage_after_tts: bool,
) -> bool:
    """Pure decision helper: prevents STOP/SLEEP interruptions or standby text readouts from opening mic."""
    if closing_to_standby or interrupted:
        return False
    return bool(wakeword_enabled and reengage_after_tts)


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
        self._custom_pa_mute_fn = set_pa_mute_fn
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

    def _apply_capture_mute(self, muted: bool) -> None:
        pa_src = resolve_powerconf_pa_source(self.cfg)
        if self._custom_pa_mute_fn is not None:
            self._custom_pa_mute_fn(pa_src, muted)
        else:
            sync_powerconf_capture_hardware_mute(self.cfg, pa_src, muted=muted)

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
        wake_on = bool(ctrl.get("wakeword_enabled", self.cfg.voice_wakeword_enabled))
        if pid is None:
            # While voice daemon is OFF, poll physical PowerConf Mute button here so hardware & UI never drift
            leds = self._leds
            if leds is not None:
                hw_mute = leds.poll_hardware_mute_state(muted)
                if hw_mute is not None:
                    muted = hw_mute

                    def _set_hw(c: Dict[str, Any]) -> None:
                        c["muted"] = muted
                        c["updated_at_epoch"] = time.time()

                    ctrl = _update_control_json_locked(self.control_file, _set_hw)
                    leds.set_state("MUTED" if muted else "OFF")
                    self._apply_capture_mute(muted)
            return {
                "running": False,
                "pid": None,
                "phase": "MUTED" if muted else "OFF",
                "muted": muted,
                "wakeword_enabled": wake_on,
                "wakeword_phrase": self.cfg.voice_wakeword_phrase,
                "turn_seq": 0,
                "recent_turns": [],
            }
        st = _read_json_if_exists(self.state_file)
        raw_phase = str(st.get("phase") or "STARTING").upper()
        default_ready = "WAKE_STANDBY" if wake_on else "LISTENING"
        if raw_phase == "OFF":
            raw_phase = default_ready
        if not wake_on and raw_phase == "WAKE_STANDBY":
            raw_phase = "LISTENING"
        eff_phase = "MUTED" if muted else (default_ready if raw_phase == "MUTED" else raw_phase)
        return {
            "running": True,
            "pid": pid,
            "phase": eff_phase,
            "muted": muted,
            "wakeword_enabled": wake_on,
            "wakeword_phrase": self.cfg.voice_wakeword_phrase,
            "turn_seq": int(st.get("turn_seq", 0)),
            "recent_turns": list(st.get("recent_turns") or []),
            "updated_at_epoch": float(st.get("updated_at_epoch", 0.0)),
        }

    def should_autostart(self) -> bool:
        """Returns True if PowerConf is attached and voice was left enabled across reboot/restart."""
        if discover_alsa_card_by_name(self.cfg.powerconf_card_name) is None:
            return False
        ctrl = _read_json_if_exists(self.control_file)
        return bool(ctrl.get("voice_enabled", True))

    def start(self) -> Dict[str, Any]:
        existing = self._read_live_pid()
        if existing is not None:
            return self.set_mute(False)

        if self._custom_pa_mute_fn is None:
            try:
                ensure_powerconf_pulseaudio_endpoints(self.cfg)
            except Exception:
                pass

        prev_ctrl = _read_json_if_exists(self.control_file)
        wake_on = bool(prev_ctrl.get("wakeword_enabled", self.cfg.voice_wakeword_enabled))
        ctrl = {
            "voice_enabled": True,
            "muted": False,
            "shush_seq": 0,
            "wakeword_enabled": wake_on,
            "updated_at_epoch": time.time(),
        }
        _atomic_write_json(self.control_file, ctrl)
        _atomic_write_json(
            self.state_file,
            {
                "phase": "STARTING",
                "muted": False,
                "wakeword_enabled": wake_on,
                "turn_seq": 0,
                "recent_turns": [],
                "updated_at_epoch": time.time(),
            },
        )
        # Force Anker firmware out of any latched mute (0x03 -> 0x11) + wake USB Audio FU_MUTE
        self._get_leds().force_unmute_and_listen()
        self._apply_capture_mute(False)

        py_bin = self.cfg.trainer_python_bin if os.path.isfile(self.cfg.trainer_python_bin) else sys.executable
        src_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["TMPDIR"] = self.cfg.tmp_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"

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

    def stop(self, *, preserve_autostart: bool = False) -> Dict[str, Any]:
        prev_ctrl = _read_json_if_exists(self.control_file)
        was_muted = bool(prev_ctrl.get("muted", False))
        wake_on = bool(prev_ctrl.get("wakeword_enabled", self.cfg.voice_wakeword_enabled))
        keep_voice_enabled = bool(prev_ctrl.get("voice_enabled", True)) if preserve_autostart else False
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
        _atomic_write_json(
            self.control_file,
            {
                "voice_enabled": keep_voice_enabled,
                "muted": False,
                "shush_seq": 0,
                "wakeword_enabled": wake_on,
                "updated_at_epoch": time.time(),
            },
        )
        leds = self._get_leds()
        if was_muted:
            # Clear firmware PhoneMute while still Off-Hook before hanging up to OFF (0x00)
            leds.set_state("LISTENING")
            time.sleep(0.02)
        self._apply_capture_mute(False)
        leds.close()
        leds.drain_input_reports()
        return self.get_status()

    def set_mute(self, muted: bool) -> Dict[str, Any]:
        def _mut(ctrl: Dict[str, Any]) -> None:
            if "wakeword_enabled" not in ctrl:
                ctrl["wakeword_enabled"] = self.cfg.voice_wakeword_enabled
            ctrl["muted"] = bool(muted)
            ctrl["updated_at_epoch"] = time.time()
            if muted:
                ctrl["shush_seq"] = int(ctrl.get("shush_seq", 0)) + 1

        _update_control_json_locked(self.control_file, _mut)

        running = self._read_live_pid() is not None
        leds = self._get_leds()
        if muted:
            leds.set_state("MUTED")
            leds.drain_input_reports()
            self._apply_capture_mute(True)
        else:
            if running:
                leds.force_unmute_and_listen()
            else:
                leds.set_state("OFF")
                leds.drain_input_reports()
            self._apply_capture_mute(False)
        return self.get_status()

    def set_wakeword(self, enabled: bool) -> Dict[str, Any]:
        def _mut(ctrl: Dict[str, Any]) -> None:
            ctrl["wakeword_enabled"] = bool(enabled)
            ctrl["updated_at_epoch"] = time.time()

        _update_control_json_locked(self.control_file, _mut)
        return self.get_status()

    def shush(self) -> Dict[str, Any]:
        def _mut(ctrl: Dict[str, Any]) -> None:
            ctrl["shush_seq"] = int(ctrl.get("shush_seq", 0)) + 1
            ctrl["updated_at_epoch"] = time.time()

        _update_control_json_locked(self.control_file, _mut)
        return self.get_status()

    def sleep(self) -> Dict[str, Any]:
        """Immediately stops active TTS playback and returns voice daemon to WAKE_STANDBY sleep."""
        def _mut(ctrl: Dict[str, Any]) -> None:
            ctrl["wakeword_enabled"] = True
            ctrl["shush_seq"] = int(ctrl.get("shush_seq", 0)) + 1
            ctrl["sleep_seq"] = int(ctrl.get("sleep_seq", 0)) + 1
            ctrl["updated_at_epoch"] = time.time()

        ctrl = _update_control_json_locked(self.control_file, _mut)
        if self._read_live_pid() is not None and not bool(ctrl.get("muted", False)):
            st = _read_json_if_exists(self.state_file)
            st["phase"] = "WAKE_STANDBY"
            st["wakeword_enabled"] = True
            st["updated_at_epoch"] = time.time()
            _atomic_write_json(self.state_file, st)
        return self.get_status()

    def speak_text(self, text: str, *, turn_id: int = 0) -> bool:
        """Queues text from Dashboard/CLI to be spoken aloud by the running PowerConf voice daemon."""
        cleaned = (text or "").strip()
        if not cleaned or self._read_live_pid() is None:
            return False
        queued = True

        def _mut(ctrl: Dict[str, Any]) -> None:
            nonlocal queued
            if bool(ctrl.get("muted", False)):
                queued = False
                return
            ctrl["speak_seq"] = int(ctrl.get("speak_seq", 0)) + 1
            ctrl["speak_text"] = scrub_potential_secrets(cleaned)[:1400]
            ctrl["speak_turn_id"] = int(turn_id)
            ctrl["updated_at_epoch"] = time.time()

        _update_control_json_locked(self.control_file, _mut)
        return queued


_WAKE_GREETINGS = {"hello", "helo", "halo", "hulloa", "allo", "hey"}
_GEMMA_PRIME_PHONETIC_STEMS = {
    "gemmaprime",
    "jemmaprime",
    "jemaprime",
    "jimmaprime",
    "jimaprime",
    "jimofprime",
    "jimupprime",
    "jemofprime",
    "jemupprime",
    "gemofprime",
    "gemupprime",
    "jimmprime",
    "jimprime",
    "jemprime",
    "gemaprime",
    "gmaprime",
    "gaprime",
    "jennaprime",
    "jenaprime",
    "gammaprime",
    "gimmiprime",
    "jemmyprime",
    "jimmyprime",
    "gemmaprimeme",
    "gemaprimeme",
}
_WAKE_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_SLEEP_PATTERNS = (
    "stand by",
    "standby",
    "go to sleep",
    "sleep mode",
    "goodnight",
    "good night",
)


def resolve_wakeword_toggle_action(
    *,
    wakeword_enabled: bool,
    currently_engaged: bool,
    wake_matched: bool,
    wake_remainder: str,
    seconds_since_engage: float,
    min_toggle_debounce_sec: float = 2.5,
) -> str:
    """Determines whether 'Hello Gemma-Prime' wakes, runs an inline command, or toggles back to sleep."""
    if not wake_matched:
        return "NONE"
    if len(re.findall(r"[A-Za-z0-9]", wake_remainder or "")) >= 2:
        return "WAKE_AND_RUN"
    if not currently_engaged:
        return "WAKE_ACK"
    if wakeword_enabled:
        if seconds_since_engage >= min_toggle_debounce_sec:
            return "TOGGLE_SLEEP"
        return "DEBOUNCE_NOOP"
    return "WAKE_ACK"


def match_wakeword_utterance(
    utterance: str,
    wake_phrase: str = "Hello Gemma-Prime",
) -> Tuple[bool, str]:
    """Detects 'Hello Gemma-Prime' (including SenseVoice English homophones like 'Hello, Jim a prime').

    Returns (matched, stripped_trailing_command).
    """
    import difflib

    if not utterance or not utterance.strip():
        return False, ""
    matches = list(_WAKE_WORD_TOKEN_RE.finditer(utterance))
    if not matches:
        return False, ""

    phrase_tokens = [m.group(0).lower() for m in _WAKE_WORD_TOKEN_RE.finditer(wake_phrase)]
    if not phrase_tokens:
        return True, utterance.strip()
    target_collapsed = "".join(phrase_tokens)

    # Specialized phonetic matcher for "Hello Gemma-Prime"
    if target_collapsed == "hellogemmaprime":
        max_start = min(len(matches), 6)
        for i in range(max_start):
            w0 = matches[i].group(0).lower()
            if w0 not in _WAKE_GREETINGS:
                continue
            for k in (4, 3, 2, 1):
                if i + 1 + k > len(matches):
                    continue
                tail_words = [matches[j].group(0).lower() for j in range(i + 1, i + 1 + k)]
                tail_collapsed = "".join(tail_words)
                is_stem = tail_collapsed in _GEMMA_PRIME_PHONETIC_STEMS
                is_fuzzy = (
                    len(tail_collapsed) >= 6
                    and tail_collapsed[0] in ("g", "j")
                    and tail_collapsed.endswith(("prime", "prim", "pryme", "pime", "time", "primeme"))
                    and (
                        difflib.SequenceMatcher(None, tail_collapsed, "gemmaprime").ratio() >= 0.70
                        or (
                            len(tail_collapsed) <= 13
                            and tail_collapsed.startswith(("gem", "jem", "jim", "gma", "jen", "gam"))
                        )
                    )
                )
                if is_stem or is_fuzzy:
                    end_pos = matches[i + k].end()
                    remainder = utterance[end_pos:].lstrip(" \t,.;:!?-\u2014\u2013")
                    return True, remainder
        return False, ""

    # Generic configurable wake-phrase matcher
    n_toks = len(phrase_tokens)
    max_start = min(len(matches), 5)
    for i in range(max_start):
        for k in range(min(len(matches) - i, n_toks + 2), max(0, n_toks - 2), -1):
            win_collapsed = "".join(matches[j].group(0).lower() for j in range(i, i + k))
            if (
                win_collapsed == target_collapsed
                or difflib.SequenceMatcher(None, win_collapsed, target_collapsed).ratio() >= 0.84
            ):
                end_pos = matches[i + k - 1].end()
                remainder = utterance[end_pos:].lstrip(" \t,.;:!?-\u2014\u2013")
                return True, remainder
    return False, ""


def is_sleep_standby_command(utterance: str) -> bool:
    """Returns True on brief commands returning Gemma-Prime to wakeword standby (e.g. 'stand by', 'go to sleep')."""
    tokens = [m.group(0).lower() for m in _WAKE_WORD_TOKEN_RE.finditer(utterance or "")]
    if not tokens or len(tokens) > 7:
        return False
    if tokens == ["sleep"] or tokens == ["asleep"]:
        return True
    joined = " ".join(tokens)
    return any(pat in joined for pat in _SLEEP_PATTERNS)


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
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            args = [cfg.trainer_python_bin, "-B", "-m", "gemma_os.cli", "voice"]
            if probe_only:
                args.append("--probe")
            if managed:
                args.append("--managed")
            os.execve(cfg.trainer_python_bin, args, env)
        raise

    pa_source, pa_sink = ensure_powerconf_pulseaudio_endpoints(cfg)
    recorder = ProcessFlightRecorder(cfg, proc_name="voice_daemon")
    # 1. Initialize Kokoro TTS FIRST at NI=0 on dedicated Carmel clusters (VOICE_TTS_CPU_CORES=4,5,6,7)
    #    so its persistent worker & ONNX threads never inherit Ears NI=-14 or preempt llama-server (0-3)!
    # 2. Initialize AlwaysOpenPowerConfEars SECOND, lowering only the 16kHz Ears/STT thread + parec to NI=-14.
    mouth = InterruptibleKokoroMouth(cfg, pa_sink=pa_sink, recorder=recorder)
    ears = AlwaysOpenPowerConfEars(cfg, pa_source=pa_source, recorder=recorder)
    leds = PowerConfLedController(cfg)

    if probe_only:
        led_ok = leds.force_unmute_and_listen()
        stats = ears.read_probe_stats(duration_sec=0.45)
        leds.close()
        sys.stdout.write(
            f"PowerConf Full-Duplex Probe OK | source={pa_source} | sink={pa_sink} | "
            f"hidraw={leds.hidraw_path or 'none'} | mute_sysfs={leds.mute_brightness_path or 'none'} | "
            f"led_write={led_ok} | pcm_nonzero={stats['nonzero']}/{stats['samples']} | "
            f"pcm_peak={stats['peak']} | pcm_rms={stats['rms']} | "
            f"asr={ears.active_asr_backend} | wake_backends={','.join(ears.wakeword_engine.active_backends())} | "
            f"wakeword='{cfg.voice_wakeword_phrase}' ({cfg.voice_wakeword_enabled}) | "
            f"capture_rate={cfg.asr_sample_rate_hz}Hz | preroll={cfg.audio_preroll_ms}ms | voice={cfg.tts_voice_name}\n"
        )
        ears.close()
        return 0

    stop_flag = threading.Event()
    if managed:
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            stop_flag.set()

        signal.signal(signal.SIGTERM, _on_sigterm)
        signal.signal(signal.SIGINT, _on_sigterm)

    state_lock = threading.RLock()
    state_path = os.path.join(cfg.data_dir, "voice_state.json")
    control_path = os.path.join(cfg.data_dir, "voice_control.json")
    recent_turns: List[Dict[str, Any]] = []
    turn_seq = 0
    utterance_gen = 0
    thinking_gen = 0
    active_turn_cancel: Optional[threading.Event] = None
    active_turn_worker: Optional[threading.Thread] = None

    init_ctrl = _read_json_if_exists(control_path) if managed else {}
    is_muted = bool(init_ctrl.get("muted", False))
    wakeword_enabled = bool(init_ctrl.get("wakeword_enabled", cfg.voice_wakeword_enabled))
    engaged_until_mono = 0.0
    last_wake_engage_mono = 0.0
    closing_to_standby = False
    reengage_after_tts = True
    seen_shush_seq = int(init_ctrl.get("shush_seq", 0))
    seen_sleep_seq = int(init_ctrl.get("sleep_seq", 0))
    seen_speak_seq = int(init_ctrl.get("speak_seq", 0))
    last_ctrl_mtime = os.stat(control_path).st_mtime_ns if (managed and os.path.isfile(control_path)) else -1

    def _ready_phase() -> str:
        with state_lock:
            if is_muted:
                return "MUTED"
            if thinking_gen != 0 and not mouth.is_speaking():
                return "THINKING"
            if not wakeword_enabled or time.monotonic() < engaged_until_mono:
                return "LISTENING"
            return "WAKE_STANDBY"

    def _publish_state(phase: str) -> None:
        if not managed:
            return
        with state_lock:
            payload = {
                "pid": os.getpid(),
                "phase": phase,
                "muted": is_muted,
                "wakeword_enabled": wakeword_enabled,
                "wakeword_phrase": cfg.voice_wakeword_phrase,
                "turn_seq": turn_seq,
                "recent_turns": list(recent_turns[-20:]),
                "updated_at_epoch": time.time(),
            }
        _atomic_write_json(state_path, payload)

    def _abort_inflight_turn_and_tts(reason: str) -> Tuple[bool, bool]:
        """Atomically cancels any in-flight 26B RPC stream and cuts active Kokoro audio (<50ms)."""
        nonlocal utterance_gen, thinking_gen, active_turn_cancel
        with state_lock:
            utterance_gen += 1
            was_thinking = thinking_gen != 0
            thinking_gen = 0
            ev = active_turn_cancel
            active_turn_cancel = None
        if ev is not None:
            ev.set()
        stopped_tts = mouth.barge_in()
        if was_thinking or stopped_tts:
            recorder.emit(
                "VOICE.DUPLEX",
                "barge_in_triggered",
                meta={"reason": reason, "aborted_llm": was_thinking, "stopped_tts": stopped_tts},
            )
        return was_thinking, stopped_tts

    def _make_speech_complete_cb(expected_gen: int) -> Callable[[bool], None]:
        def _cb(interrupted: bool) -> None:
            nonlocal engaged_until_mono, closing_to_standby
            with state_lock:
                if expected_gen != utterance_gen:
                    recorder.emit(
                        "VOICE.DUPLEX",
                        "stale_callback_guarded",
                        meta={"expected_gen": expected_gen, "current_gen": utterance_gen},
                    )
                    return
                if closing_to_standby:
                    closing_to_standby = False
                    engaged_until_mono = 0.0
                elif should_extend_wake_window_after_tts(
                    interrupted=interrupted,
                    closing_to_standby=False,
                    wakeword_enabled=wakeword_enabled,
                    reengage_after_tts=reengage_after_tts,
                ):
                    engaged_until_mono = time.monotonic() + cfg.voice_conversation_window_seconds
                muted_now = is_muted
            if muted_now:
                leds.set_state("MUTED")
                _publish_state("MUTED")
            elif leds.transition_if("SPEAKING", "LISTENING"):
                _publish_state(_ready_phase())
            elif not mouth.is_speaking():
                _publish_state(_ready_phase())

        return _cb

    def _sync_control() -> None:
        nonlocal is_muted, wakeword_enabled, engaged_until_mono, closing_to_standby, reengage_after_tts
        nonlocal seen_shush_seq, seen_sleep_seq, seen_speak_seq, last_ctrl_mtime, utterance_gen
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
        want_wake = bool(ctrl.get("wakeword_enabled", cfg.voice_wakeword_enabled))
        want_shush = int(ctrl.get("shush_seq", 0))
        want_sleep = int(ctrl.get("sleep_seq", 0))
        want_speak_seq = int(ctrl.get("speak_seq", 0))

        if want_sleep > seen_sleep_seq:
            seen_sleep_seq = want_sleep
            seen_shush_seq = max(seen_shush_seq, want_shush)
            with state_lock:
                wakeword_enabled = True
                engaged_until_mono = 0.0
                closing_to_standby = False
                reengage_after_tts = False
            was_llm, stopped_tts = _abort_inflight_turn_and_tts("operator_sleep")
            leds.set_state("MUTED" if want_mute else "LISTENING")
            _publish_state("MUTED" if want_mute else "WAKE_STANDBY")
            _voice_log(
                "Operator STOP/SLEEP -> "
                + ("stopped active generation/playback and " if (was_llm or stopped_tts) else "")
                + f"standing by for '{cfg.voice_wakeword_phrase}'"
            )

        if want_wake != wakeword_enabled:
            with state_lock:
                wakeword_enabled = want_wake
                if wakeword_enabled:
                    engaged_until_mono = 0.0
            if not wakeword_enabled:
                _voice_log("Wakeword gate DISABLED -> open-mic continuous listening active")
            else:
                _voice_log(f"Wakeword gate ENABLED -> waiting for '{cfg.voice_wakeword_phrase}'")
            if not mouth.is_speaking():
                _publish_state(_ready_phase())

        if want_shush > seen_shush_seq:
            seen_shush_seq = want_shush
            was_llm, stopped_tts = _abort_inflight_turn_and_tts("operator_shush")
            if was_llm or stopped_tts:
                _voice_log("Generation/playback interrupted by operator SHUSH/MUTE control")
            leds.set_state("MUTED" if want_mute else "LISTENING")
            _publish_state("MUTED" if want_mute else _ready_phase())

        if want_mute != is_muted:
            with state_lock:
                is_muted = want_mute
            if is_muted:
                _abort_inflight_turn_and_tts("operator_mute")
                leds.set_state("MUTED")
                leds.drain_input_reports()
                sync_powerconf_capture_hardware_mute(cfg, pa_source, muted=True)
                _voice_log("Microphone MUTED (Red LED Ring active)")
                _publish_state("MUTED")
            else:
                leds.force_unmute_and_listen()
                sync_powerconf_capture_hardware_mute(cfg, pa_source, muted=False, sink_name=pa_sink)
                _voice_log("Microphone UNMUTED (Listening LED & 6-mic hardware AEC active)")
                _publish_state(_ready_phase())

        if want_speak_seq > seen_speak_seq:
            seen_speak_seq = want_speak_seq
            spoken_payload = str(ctrl.get("speak_text") or "").strip()
            spoken_tid = int(ctrl.get("speak_turn_id") or 0)
            if spoken_payload and not is_muted:
                _abort_inflight_turn_and_tts("dashboard_speak_text")
                with state_lock:
                    utterance_gen += 1
                    my_gen = utterance_gen
                    reengage_after_tts = (not wakeword_enabled) or (time.monotonic() < engaged_until_mono)
                _voice_log(f"Gemma-Prime (verbalized from text): {spoken_payload[:140]}")
                leds.set_state("SPEAKING")
                _publish_state("SPEAKING")

                def _on_text_tts_first(tts_ms: float, tid_val: int = spoken_tid) -> None:
                    if tid_val <= 0:
                        return
                    try:
                        hist = session.client.call("chat_history", {"limit": 10})
                        for tr_item in reversed(hist.get("turns") or []):
                            if int(tr_item.get("turn_id") or 0) == tid_val:
                                updated_pt = append_pipeline_tts_stage(tr_item.get("pipeline_timings"), tts_ms)
                                session.client.call(
                                    "chat_update_timings",
                                    {"turn_id": tid_val, "pipeline_timings": updated_pt},
                                )
                                break
                    except Exception:
                        pass

                if not mouth.speak_async(
                    spoken_payload,
                    on_complete=_make_speech_complete_cb(my_gen),
                    on_first_audio=_on_text_tts_first,
                ):
                    leds.set_state("LISTENING")
                    _publish_state(_ready_phase())

    session = ConversationalSession(cfg, enable_thinking=False)
    mouth.warm_phrase_cache(["Yes, Alan? I'm listening.", "Standing by."])
    if is_muted:
        leds.set_state("MUTED")
        leds.drain_input_reports()
        sync_powerconf_capture_hardware_mute(cfg, pa_source, muted=True)
        _publish_state("MUTED")
    else:
        leds.force_unmute_and_listen()
        sync_powerconf_capture_hardware_mute(cfg, pa_source, muted=False, sink_name=pa_sink)
        _publish_state(_ready_phase())

    _voice_log(
        f"Full-Duplex Voice Active on Anker PowerConf ({pa_source} / {pa_sink} | "
        f"hidraw={leds.hidraw_path or 'auto'} | asr={ears.active_asr_backend} "
        f"[stt_cores={','.join(str(c) for c in ears.stt_precedence_cores)} safety_reserved={cfg.safety_reserved_cpu_cores} ni={cfg.voice_realtime_nice}] | "
        f"wake='{cfg.voice_wakeword_phrase}' [{','.join(ears.wakeword_engine.active_backends())} cores={ears.wakeword_cores_spec}] | "
        f"tts=kokoro [cores={mouth.tts_cores_spec} ni=0])"
    )

    def _on_barge_in() -> None:
        nonlocal engaged_until_mono
        # Only trigger instant <50ms speech cutoff when Gemma-Prime is audibly SPEAKING.
        # (During silent THINKING prefill, let VAD finish verifying a real spoken utterance so a desk tap never aborts prefill.)
        if not is_muted and mouth.is_speaking():
            was_llm, stopped_tts = _abort_inflight_turn_and_tts("voice_onset_while_speaking")
            if stopped_tts:
                with state_lock:
                    if not closing_to_standby:
                        engaged_until_mono = time.monotonic() + cfg.voice_conversation_window_seconds
                leds.transition_if("SPEAKING", "LISTENING")
                _publish_state(_ready_phase())
                _voice_log(
                    "Barge-in: interrupted active Kokoro TTS playback (<50ms)"
                    + (" + aborted in-flight 26B stream" if was_llm else "")
                )

    def _poll_hardware_mute() -> None:
        nonlocal is_muted, last_ctrl_mtime
        hw_muted = leds.poll_hardware_mute_state(is_muted)
        if hw_muted is None:
            return
        is_muted = hw_muted
        if managed:
            def _mut_hw(c: Dict[str, Any]) -> None:
                c["muted"] = is_muted
                c["updated_at_epoch"] = time.time()

            _update_control_json_locked(control_path, _mut_hw)
            try:
                last_ctrl_mtime = os.stat(control_path).st_mtime_ns
            except OSError:
                pass
        if is_muted:
            _abort_inflight_turn_and_tts("hardware_mute_button")
            leds.set_state("MUTED")
            sync_powerconf_capture_hardware_mute(cfg, pa_source, muted=True)
            _voice_log("Physical PowerConf button -> Microphone MUTED (Red LED Ring active)")
            _publish_state("MUTED")
        else:
            sync_powerconf_capture_hardware_mute(cfg, pa_source, muted=False, sink_name=pa_sink)
            leds.set_state("LISTENING")
            _voice_log("Physical PowerConf button -> Microphone UNMUTED (Listening LED active)")
            _publish_state(_ready_phase())

    def _dispatch_voice_turn_async(safe_utt: str, cap_timings: Dict[str, float]) -> None:
        """Dispatches 26B streaming turn on a normal-priority worker so 16kHz Ears NEVER blocks!"""
        nonlocal utterance_gen, thinking_gen, active_turn_cancel, active_turn_worker
        nonlocal reengage_after_tts, engaged_until_mono

        # Cancel any prior still-running turn cleanly before starting the new one
        _abort_inflight_turn_and_tts("superseded_by_new_utterance")
        cancel_ev = threading.Event()
        with state_lock:
            utterance_gen += 1
            my_gen = utterance_gen
            thinking_gen = my_gen
            active_turn_cancel = cancel_ev

        upstream_cap_ms = (
            float(cap_timings.get("speech_audio_ms", 0.0))
            + float(cap_timings.get("vad_endpoint_ms", 0.0))
            + float(cap_timings.get("wakeword_ms", 0.0))
            + float(cap_timings.get("stt_decode_ms", 0.0))
        )
        _voice_log(
            f"Operator (voice) [speech={cap_timings.get('speech_audio_ms', 0):.0f}ms "
            f"vad={cap_timings.get('vad_endpoint_ms', 0):.0f}ms "
            f"stt={cap_timings.get('stt_decode_ms', 0):.0f}ms]: {safe_utt}"
        )
        leds.set_state("THINKING")
        _publish_state("THINKING")

        def _turn_worker() -> None:
            nonlocal turn_seq, recent_turns, thinking_gen, active_turn_cancel
            nonlocal reengage_after_tts, engaged_until_mono
            _reset_current_thread_nice_to_normal()
            if cfg.cpu_pinning_enabled and mouth.tts_cores_spec:
                apply_thread_or_process_affinity(
                    mouth.tts_cores_spec,
                    pid_or_tid=threading.get_native_id(),
                )

            turn_start_mono = time.monotonic()
            stream_ctx: Dict[str, Any] = {
                "stream_id": None,
                "clauses_fed": 0,
                "first_clause_mono": None,
                "tts_first_ms": None,
                "entry_ref": None,
                "persisted": False,
            }

            def _is_still_current() -> bool:
                with state_lock:
                    return (not cancel_ev.is_set()) and (utterance_gen == my_gen) and (not is_muted) and (not stop_flag.is_set())

            def _apply_live_tts_timings() -> None:
                entry_ref = stream_ctx.get("entry_ref")
                tts_ms = stream_ctx.get("tts_first_ms")
                if entry_ref is None or tts_ms is None or stream_ctx.get("persisted"):
                    return
                stream_ctx["persisted"] = True
                fc_mono = stream_ctx.get("first_clause_mono")
                tts_start_ms = (
                    round(upstream_cap_ms + max(0.0, (float(fc_mono) - turn_start_mono) * 1000.0), 1)
                    if fc_mono is not None
                    else None
                )
                updated_pt = append_pipeline_tts_stage(
                    entry_ref.get("pipeline_timings"),
                    float(tts_ms),
                    tts_start_ms=tts_start_ms,
                )
                entry_ref["pipeline_timings"] = updated_pt
                if _is_still_current():
                    _publish_state("SPEAKING" if mouth.is_speaking() else _ready_phase())
                _voice_log(
                    f"Pipeline complete -> Speaker Audio Out in {updated_pt['response_after_speech_ms']:.0f}ms "
                    f"after speech (tts_first={float(tts_ms):.0f}ms, full_span={updated_pt['total_span_ms']:.0f}ms)"
                )
                tid_db = int(entry_ref.get("turn_id") or 0)
                if tid_db > 0:
                    try:
                        session.client.call(
                            "chat_update_timings",
                            {"turn_id": tid_db, "pipeline_timings": updated_pt},
                        )
                    except Exception:
                        pass

            def _on_streamed_first_audio(tts_ms: float) -> None:
                stream_ctx["tts_first_ms"] = tts_ms
                _apply_live_tts_timings()

            def _on_streamed_llm_clause(clause_txt: str) -> None:
                nonlocal reengage_after_tts, engaged_until_mono, thinking_gen
                cleaned_clause = (clause_txt or "").strip()
                if not cleaned_clause or not _is_still_current():
                    return
                if stream_ctx["stream_id"] is None:
                    now_c = time.monotonic()
                    stream_ctx["first_clause_mono"] = now_c
                    with state_lock:
                        if not _is_still_current():
                            return
                        if thinking_gen == my_gen:
                            thinking_gen = 0
                        reengage_after_tts = True
                        if wakeword_enabled:
                            engaged_until_mono = now_c + cfg.voice_conversation_window_seconds
                    leds.set_state("SPEAKING")
                    _publish_state("SPEAKING")
                    stream_ctx["stream_id"] = mouth.begin_streaming_utterance(
                        on_complete=_make_speech_complete_cb(my_gen),
                        on_first_audio=_on_streamed_first_audio,
                        t_req_mono=now_c,
                    )
                is_first = stream_ctx["clauses_fed"] == 0
                stream_ctx["clauses_fed"] += mouth.feed_streaming_clause(
                    int(stream_ctx["stream_id"]),
                    cleaned_clause,
                    is_first=is_first,
                )

            with recorder.span("VOICE.DUPLEX", "voice_turn_rpc", meta={"chars": len(safe_utt)}) as rpc_meta:
                turn = session.process_turn(
                    safe_utt,
                    channel="VOICE",
                    upstream_timings=cap_timings,
                    on_stream_chunk=_on_streamed_llm_clause,
                    cancel_event=cancel_ev,
                )
                rpc_meta["_turn_id"] = int(turn.get("turn_id") or 0)
                rpc_meta["aborted"] = bool(turn.get("aborted_by_barge_in", False))
                rpc_meta["clauses_fed"] = int(stream_ctx["clauses_fed"])

            if stream_ctx["stream_id"] is not None:
                mouth.end_streaming_utterance(int(stream_ctx["stream_id"]))

            with state_lock:
                if thinking_gen == my_gen:
                    thinking_gen = 0
                if active_turn_cancel is cancel_ev:
                    active_turn_cancel = None

            if turn.get("aborted_by_barge_in") or not _is_still_current():
                return

            if turn.get("trained_realtime"):
                _voice_log("Real-time plasticity applied from voice correction")

            reply = str(turn.get("reply") or "").strip()
            with state_lock:
                turn_seq += 1
                turn_entry: Dict[str, Any] = {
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
                    "pipeline_timings": turn.get("pipeline_timings"),
                }
                recent_turns.append(turn_entry)
                if len(recent_turns) > 20:
                    recent_turns = recent_turns[-20:]

            if not _is_still_current():
                return

            if stream_ctx["stream_id"] is not None and stream_ctx["clauses_fed"] > 0:
                _voice_log(f"Gemma-Prime (voice, streamed {stream_ctx['clauses_fed']} clauses): {reply[:160]}")
                stream_ctx["entry_ref"] = turn_entry
                _apply_live_tts_timings()
                if not mouth.is_speaking() and _is_still_current():
                    leds.set_state("LISTENING")
                    _publish_state(_ready_phase())
            elif reply:
                with state_lock:
                    reengage_after_tts = True
                    if wakeword_enabled:
                        engaged_until_mono = time.monotonic() + cfg.voice_conversation_window_seconds
                _voice_log(f"Gemma-Prime (voice): {reply[:160]}")
                leds.set_state("SPEAKING")
                _publish_state("SPEAKING")

                def _on_voice_first_audio(tts_ms: float, entry_ref: Dict[str, Any] = turn_entry) -> None:
                    updated_pt = append_pipeline_tts_stage(entry_ref.get("pipeline_timings"), tts_ms)
                    entry_ref["pipeline_timings"] = updated_pt
                    if _is_still_current():
                        _publish_state("SPEAKING" if mouth.is_speaking() else _ready_phase())
                    _voice_log(
                        f"Pipeline complete -> Speaker Audio Out in {updated_pt['response_after_speech_ms']:.0f}ms "
                        f"after speech (tts_first={tts_ms:.0f}ms, full_span={updated_pt['total_span_ms']:.0f}ms)"
                    )
                    tid_db = int(entry_ref.get("turn_id") or 0)
                    if tid_db > 0:
                        try:
                            session.client.call(
                                "chat_update_timings",
                                {"turn_id": tid_db, "pipeline_timings": updated_pt},
                            )
                        except Exception:
                            pass

                if not mouth.speak_async(
                    reply,
                    on_complete=_make_speech_complete_cb(my_gen),
                    on_first_audio=_on_voice_first_audio,
                ):
                    leds.set_state("LISTENING")
                    _publish_state(_ready_phase())
            else:
                leds.set_state("LISTENING")
                _publish_state(_ready_phase())

        w = threading.Thread(target=_turn_worker, name=f"voice-turn-{my_gen}", daemon=True)
        with state_lock:
            active_turn_worker = w
        w.start()

    try:
        while not stop_flag.is_set():
            _sync_control()
            _poll_hardware_mute()
            if (
                wakeword_enabled
                and not is_muted
                and not mouth.is_speaking()
                and thinking_gen == 0
                and engaged_until_mono > 0.0
                and time.monotonic() >= engaged_until_mono
            ):
                with state_lock:
                    engaged_until_mono = 0.0
                _publish_state("WAKE_STANDBY")
                _voice_log(
                    f"Conversation window idle ({int(cfg.voice_conversation_window_seconds)}s) -> "
                    f"standing by for '{cfg.voice_wakeword_phrase}'"
                )

            in_standby = bool(
                wakeword_enabled
                and not mouth.is_speaking()
                and thinking_gen == 0
                and time.monotonic() >= engaged_until_mono
            )
            utterance = ears.poll_next_utterance(
                muted=is_muted,
                standby_wakeword_only=in_standby,
                on_speech_onset=_on_barge_in,
            )
            if not utterance or is_muted:
                continue

            acoustic_ev = ears.last_wake_event
            wake_matched, wake_remainder = match_wakeword_utterance(utterance, cfg.voice_wakeword_phrase)
            if acoustic_ev is not None and not wake_matched:
                # Acoustic microWakeWord / KWS fired even if ASR clipped part of the wake prefix!
                wake_matched = True
                wake_remainder = ""
            now_mono = time.monotonic()
            currently_engaged = (not wakeword_enabled) or (now_mono < engaged_until_mono) or (thinking_gen != 0) or mouth.is_speaking()

            if wakeword_enabled and not currently_engaged and not wake_matched:
                _voice_log(f"(wake-standby ignored): {scrub_potential_secrets(utterance)[:110]}")
                continue

            if wake_matched:
                src_tag = (
                    f"{acoustic_ev.backend} score={acoustic_ev.score:.2f}"
                    if acoustic_ev is not None
                    else "asr-phonetic"
                )
                toggle_act = resolve_wakeword_toggle_action(
                    wakeword_enabled=wakeword_enabled,
                    currently_engaged=currently_engaged,
                    wake_matched=wake_matched,
                    wake_remainder=wake_remainder,
                    seconds_since_engage=(now_mono - last_wake_engage_mono) if last_wake_engage_mono > 0.0 else 999.0,
                )
                if toggle_act == "DEBOUNCE_NOOP":
                    continue
                if toggle_act == "TOGGLE_SLEEP":
                    _abort_inflight_turn_and_tts("wakeword_toggle_sleep")
                    with state_lock:
                        utterance_gen += 1
                        sleep_gen = utterance_gen
                        closing_to_standby = True
                        reengage_after_tts = False
                        engaged_until_mono = 0.0
                    _voice_log(
                        f"Wakeword '{cfg.voice_wakeword_phrase}' [{src_tag}] spoken while awake -> toggling to SLEEP standby"
                    )
                    leds.set_state("SPEAKING")
                    _publish_state("SPEAKING")
                    if not mouth.speak_async("Standing by.", on_complete=_make_speech_complete_cb(sleep_gen)):
                        with state_lock:
                            closing_to_standby = False
                        leds.set_state("LISTENING")
                        _publish_state("WAKE_STANDBY")
                    continue
                if toggle_act == "WAKE_ACK":
                    _abort_inflight_turn_and_tts("wakeword_ack")
                    with state_lock:
                        utterance_gen += 1
                        ack_gen = utterance_gen
                        last_wake_engage_mono = now_mono
                        reengage_after_tts = True
                        engaged_until_mono = now_mono + cfg.voice_conversation_window_seconds
                    _publish_state("LISTENING")
                    ack = "Yes, Alan? I'm listening."
                    _voice_log(f"Wakeword '{cfg.voice_wakeword_phrase}' matched [{src_tag}] -> engaged")
                    leds.set_state("SPEAKING")
                    _publish_state("SPEAKING")
                    if not mouth.speak_async(ack, on_complete=_make_speech_complete_cb(ack_gen)):
                        leds.set_state("LISTENING")
                        _publish_state("LISTENING")
                    continue
                # WAKE_AND_RUN
                with state_lock:
                    if not currently_engaged:
                        last_wake_engage_mono = now_mono
                    engaged_until_mono = now_mono + cfg.voice_conversation_window_seconds
                _publish_state("LISTENING")
                _voice_log(
                    f"Wakeword '{cfg.voice_wakeword_phrase}' [{src_tag}] + command -> "
                    f"{scrub_potential_secrets(wake_remainder)[:110]}"
                )
                utterance = wake_remainder

            if wakeword_enabled and is_sleep_standby_command(utterance):
                _abort_inflight_turn_and_tts("voice_sleep_command")
                with state_lock:
                    utterance_gen += 1
                    sleep_gen = utterance_gen
                    closing_to_standby = True
                    reengage_after_tts = False
                    engaged_until_mono = 0.0
                _voice_log(f"Operator requested wakeword standby ('{scrub_potential_secrets(utterance)}')")
                leds.set_state("SPEAKING")
                _publish_state("SPEAKING")
                if not mouth.speak_async("Standing by.", on_complete=_make_speech_complete_cb(sleep_gen)):
                    with state_lock:
                        closing_to_standby = False
                    leds.set_state("LISTENING")
                    _publish_state("WAKE_STANDBY")
                continue

            safe_utt = scrub_potential_secrets(utterance)
            cap_timings = dict(ears.last_capture_timings)
            _dispatch_voice_turn_async(safe_utt, cap_timings)
    except KeyboardInterrupt:
        _voice_log("Stopping PowerConf full-duplex voice.")
    finally:
        _abort_inflight_turn_and_tts("daemon_shutdown")
        if active_turn_worker is not None and active_turn_worker.is_alive():
            active_turn_worker.join(timeout=1.5)
        leds.close()
        ears.close()
        if managed and os.path.exists(state_path):
            try:
                os.remove(state_path)
            except OSError:
                pass
    return 0
