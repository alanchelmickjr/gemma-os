"""Internal Cross-Process Flight Recorder & Contention Analyzer (Agent-Only X-Ray).

Designed for engineering supervision across all GemmaOS processes on Jetson AGX Xavier:
  - MasterOrchestrator (PID supervisor, health ticks, idle consolidation, KV pre-warm)
  - CooperativeCoordinator (SingleBusGpuArbiter locks, Executive 26B KV/stream, Steward E4B queue)
  - VoiceDuplexDaemon (16 kHz Ears/VAD/barge-in, Parakeet STT RTF, async RPC stream, Kokoro TTS)

Writes atomic POSIX O_APPEND JSONL spans to `<GEMMA_OS_LOG_DIR>/process_telemetry.jsonl`
on the verified external SSD (auto-rotated at 8 MiB) and runs deterministic cross-process
interval overlap & race analysis (`analyze_recent_telemetry`).
"""

import contextlib
import json
import os
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate
from .vault import scrub_potential_secrets

_MAX_TELEMETRY_BYTES = 8 * 1024 * 1024  # 8 MiB bounded ring on SSD


def _safe_thread_id() -> int:
    if hasattr(threading, "get_native_id"):
        return int(threading.get_native_id())
    return int(threading.get_ident())


def _current_thread_affinity_str() -> str:
    if hasattr(os, "sched_getaffinity"):
        try:
            cores = sorted(os.sched_getaffinity(0))
            return ",".join(str(c) for c in cores)
        except OSError:
            return ""
    return ""


def _current_nice() -> int:
    try:
        return int(os.nice(0))
    except OSError:
        return 0


def _scrub_meta(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not meta:
        return {}
    out: Dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, str):
            out[k] = scrub_potential_secrets(v)[:240]
        elif isinstance(v, float):
            out[k] = round(v, 4)
        elif isinstance(v, (int, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [
                (scrub_potential_secrets(x)[:120] if isinstance(x, str) else x)
                for x in list(v)[:16]
            ]
        elif isinstance(v, dict):
            out[k] = {
                str(sk): (scrub_potential_secrets(sv)[:120] if isinstance(sv, str) else sv)
                for sk, sv in list(v.items())[:16]
            }
        else:
            out[k] = scrub_potential_secrets(str(v))[:160]
    return out


class ProcessFlightRecorder:
    """Lock-free cross-process O_APPEND JSONL flight recorder stored on the verified SSD."""

    def __init__(self, cfg: GemmaOSConfig, *, proc_name: str = "gemma_os") -> None:
        self.cfg = cfg
        self.proc_name = proc_name
        self.gate = StorageBoundaryGate(cfg)
        os.makedirs(cfg.log_dir, exist_ok=True)
        self.telemetry_path = os.path.join(cfg.log_dir, "process_telemetry.jsonl")
        self.gate.assert_allowed_storage_path(self.telemetry_path, purpose="write process telemetry")
        self._write_count = 0
        self._rot_lock = threading.Lock()

    def _maybe_rotate(self) -> None:
        self._write_count += 1
        if (self._write_count % 128) != 0:
            return
        with self._rot_lock:
            try:
                if os.path.isfile(self.telemetry_path) and os.path.getsize(self.telemetry_path) > _MAX_TELEMETRY_BYTES:
                    backup = self.telemetry_path + ".1"
                    os.replace(self.telemetry_path, backup)
            except OSError:
                pass

    def emit(
        self,
        component: str,
        event: str,
        *,
        turn_id: int = 0,
        start_epoch: Optional[float] = None,
        end_epoch: Optional[float] = None,
        duration_ms: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        now_ep = time.time()
        s_ep = round(float(start_epoch if start_epoch is not None else now_ep), 4)
        e_ep = round(float(end_epoch if end_epoch is not None else now_ep), 4)
        dur = (
            round(float(duration_ms), 2)
            if duration_ms is not None
            else round(max(0.0, (e_ep - s_ep) * 1000.0), 2)
        )
        record: Dict[str, Any] = {
            "ts_epoch": e_ep,
            "start_epoch": s_ep,
            "end_epoch": e_ep,
            "duration_ms": dur,
            "pid": os.getpid(),
            "tid": _safe_thread_id(),
            "proc": self.proc_name,
            "component": component,
            "event": event,
            "turn_id": int(turn_id),
            "cpu_cores": _current_thread_affinity_str(),
            "nice": _current_nice(),
            "meta": _scrub_meta(meta),
        }
        line = (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        try:
            self._maybe_rotate()
            fd = os.open(self.telemetry_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except OSError:
            pass

    @contextlib.contextmanager
    def span(
        self,
        component: str,
        event: str,
        *,
        turn_id: int = 0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Records a timed execution span [start_epoch, end_epoch] with mutable span_meta."""
        s_ep = time.time()
        t0 = time.monotonic()
        span_meta: Dict[str, Any] = dict(meta or {})
        try:
            yield span_meta
        except BaseException as exc:
            span_meta["error"] = f"{type(exc).__name__}: {str(exc)[:140]}"
            raise
        finally:
            e_ep = time.time()
            dur_ms = round((time.monotonic() - t0) * 1000.0, 2)
            tid_val = int(span_meta.pop("_turn_id", turn_id) or 0)
            self.emit(
                component,
                event,
                turn_id=tid_val,
                start_epoch=s_ep,
                end_epoch=e_ep,
                duration_ms=dur_ms,
                meta=span_meta,
            )


def _read_proc_snapshot(pid: int) -> Optional[Dict[str, Any]]:
    """Reads lightweight Linux /proc/<pid> RSS, thread count, nice, state, and CPU affinity."""
    if not pid or pid <= 0:
        return None
    stat_path = f"/proc/{pid}/stat"
    status_path = f"/proc/{pid}/status"
    if not os.path.isfile(stat_path):
        return None
    try:
        with open(stat_path, "r", encoding="utf-8", errors="replace") as fh:
            raw_stat = fh.read().strip()
        rparen = raw_stat.rfind(")")
        comm = raw_stat[raw_stat.find("(") + 1 : rparen] if rparen != -1 else ""
        fields = raw_stat[rparen + 2 :].split() if rparen != -1 else []
        state_ch = fields[0] if len(fields) > 0 else "?"
        utime_ticks = int(fields[11]) if len(fields) > 11 else 0
        stime_ticks = int(fields[12]) if len(fields) > 12 else 0
        nice_val = int(fields[16]) if len(fields) > 16 else 0
        num_threads = int(fields[17]) if len(fields) > 17 else 1

        rss_mib = 0.0
        cpus_allowed = ""
        if os.path.isfile(status_path):
            with open(status_path, "r", encoding="utf-8", errors="replace") as sfh:
                for ln in sfh:
                    if ln.startswith("VmRSS:"):
                        parts = ln.split()
                        if len(parts) >= 2:
                            rss_mib = round(int(parts[1]) / 1024.0, 1)
                    elif ln.startswith("Cpus_allowed_list:"):
                        cpus_allowed = ln.split(":", 1)[1].strip()

        clk_tck = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0
        cpu_sec = round((utime_ticks + stime_ticks) / max(1.0, clk_tck), 2)
        return {
            "pid": int(pid),
            "comm": comm,
            "state": state_ch,
            "nice": nice_val,
            "threads": num_threads,
            "rss_mib": rss_mib,
            "cpus_allowed": cpus_allowed,
            "cpu_time_sec": cpu_sec,
        }
    except (OSError, ValueError, IndexError):
        return None


def sample_all_gemma_processes(cfg: GemmaOSConfig) -> Dict[str, Any]:
    """Captures a live OS-level X-ray of all GemmaOS daemons, RAM headroom, and Xavier thermals."""
    pids: Dict[str, int] = {}
    orch_pid_path = os.path.join(cfg.data_dir, "orchestrator.pid")
    orch_state_path = os.path.join(cfg.data_dir, "orchestrator_state.json")
    voice_pid_path = os.path.join(cfg.data_dir, "voice_daemon.pid")

    if os.path.isfile(orch_pid_path):
        try:
            with open(orch_pid_path, "r", encoding="utf-8") as fh:
                pids["orchestrator"] = int(fh.read().strip())
        except (OSError, ValueError):
            pass

    if os.path.isfile(orch_state_path):
        try:
            with open(orch_state_path, "r", encoding="utf-8") as fh:
                st = json.load(fh)
            for role, cpid in (st.get("child_pids") or {}).items():
                pids[f"{role}_llama"] = int(cpid)
        except (OSError, ValueError, TypeError):
            pass

    if os.path.isfile(voice_pid_path):
        try:
            with open(voice_pid_path, "r", encoding="utf-8") as fh:
                pids["voice_daemon"] = int(fh.read().strip())
        except (OSError, ValueError):
            pass

    processes: Dict[str, Any] = {}
    for role, pid_val in pids.items():
        snap = _read_proc_snapshot(pid_val)
        if snap is not None:
            processes[role] = snap

    mem_info: Dict[str, int] = {}
    if os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as mfh:
                for ln in mfh:
                    if ln.startswith(("MemTotal:", "MemAvailable:", "Cached:", "Dirty:")):
                        k, rest = ln.split(":", 1)
                        val_kib = int(rest.strip().split()[0])
                        mem_info[k.lower() + "_mib"] = val_kib // 1024
        except (OSError, ValueError):
            pass

    thermals_c: Dict[str, float] = {}
    tz_root = "/sys/devices/virtual/thermal"
    if os.path.isdir(tz_root):
        try:
            for name in sorted(os.listdir(tz_root)):
                if not name.startswith("thermal_zone"):
                    continue
                t_file = os.path.join(tz_root, name, "temp")
                ty_file = os.path.join(tz_root, name, "type")
                if os.path.isfile(t_file) and os.path.isfile(ty_file):
                    with open(ty_file, "r", encoding="utf-8") as tfh:
                        ztype = tfh.read().strip()
                    with open(t_file, "r", encoding="utf-8") as vfh:
                        raw_t = int(vfh.read().strip())
                    if -20000 < raw_t < 150000:
                        thermals_c[ztype] = round(raw_t / 1000.0, 1)
        except (OSError, ValueError):
            pass

    return {
        "sampled_at_epoch": round(time.time(), 3),
        "processes": processes,
        "memory_mib": mem_info,
        "thermals_celsius": thermals_c,
    }


def _intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float, min_overlap_sec: float = 0.015) -> float:
    lo = max(a_start, b_start)
    hi = min(a_end, b_end)
    ov = hi - lo
    return round(ov * 1000.0, 1) if ov >= min_overlap_sec else 0.0


def load_recent_telemetry_events(
    cfg: GemmaOSConfig,
    *,
    window_seconds: float = 600.0,
    max_events: int = 800,
) -> List[Dict[str, Any]]:
    """Loads recent flight-recorder JSONL spans within `window_seconds`."""
    path = os.path.join(cfg.log_dir, "process_telemetry.jsonl")
    if not os.path.isfile(path):
        return []
    cutoff = time.time() - max(1.0, float(window_seconds))
    events: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        for raw in lines[-max(max_events * 2, 400) :]:
            ln = raw.strip()
            if not ln:
                continue
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if float(ev.get("end_epoch", ev.get("ts_epoch", 0.0))) >= cutoff:
                events.append(ev)
    except OSError:
        return []
    return events[-max_events:]


def analyze_recent_telemetry(
    cfg: GemmaOSConfig,
    *,
    window_seconds: float = 600.0,
    max_events: int = 800,
    tail_events: int = 40,
) -> Dict[str, Any]:
    """Cross-process overlap, race, GPU-contention, STT-RTF, and KV-cache analyzer."""
    events = load_recent_telemetry_events(cfg, window_seconds=window_seconds, max_events=max_events)

    steward_spans: List[Dict[str, Any]] = []
    stt_spans: List[Dict[str, Any]] = []
    tts_spans: List[Dict[str, Any]] = []
    exec_spans: List[Dict[str, Any]] = []
    barge_events: List[Dict[str, Any]] = []
    anomalies: List[Dict[str, Any]] = []

    for ev in events:
        comp = str(ev.get("component") or "")
        name = str(ev.get("event") or "")
        meta = ev.get("meta") or {}
        if comp == "COORD.STEWARD" and name == "steward_gpu_eval":
            steward_spans.append(ev)
        elif comp == "VOICE.EARS" and name == "stt_decode":
            stt_spans.append(ev)
            rtf = float(meta.get("rtf", 0.0))
            if rtf > 0.58 and float(ev.get("duration_ms", 0.0)) > 1200.0:
                anomalies.append(
                    {
                        "kind": "ANOMALY_STT_RTF_HIGH",
                        "turn_id": ev.get("turn_id", 0),
                        "ts_epoch": ev.get("end_epoch"),
                        "stt_ms": ev.get("duration_ms"),
                        "speech_ms": meta.get("speech_audio_ms"),
                        "rtf": rtf,
                    }
                )
        elif comp == "VOICE.KOKORO" and name in ("kokoro_clause_synth", "paplay_clause_out"):
            tts_spans.append(ev)
        elif comp == "COORD.EXECUTIVE" and name == "executive_llm_step":
            exec_spans.append(ev)
            wait_ms = float(meta.get("gpu_lock_wait_ms", 0.0))
            if wait_ms > 25.0:
                anomalies.append(
                    {
                        "kind": "OVERLAP_GPU_LOCK_CONTENTION",
                        "turn_id": ev.get("turn_id", 0),
                        "ts_epoch": ev.get("start_epoch"),
                        "gpu_lock_wait_ms": wait_ms,
                        "contended_with": meta.get("contended_with_phase", "unknown"),
                    }
                )
            kv_hit = float(meta.get("kv_hit_ratio", 1.0))
            cached_tok = int(meta.get("cached_tokens", 0))
            rolled = bool(meta.get("kv_epoch_rolled", False))
            if cached_tok > 0 and not rolled and kv_hit < 0.85:
                anomalies.append(
                    {
                        "kind": "ANOMALY_KV_CACHE_LOW_HIT",
                        "turn_id": ev.get("turn_id", 0),
                        "ts_epoch": ev.get("end_epoch"),
                        "kv_hit_ratio": kv_hit,
                        "cached_tokens": cached_tok,
                        "eval_prompt_tokens": meta.get("eval_prompt_tokens"),
                    }
                )
        elif comp == "VOICE.DUPLEX" and name in ("barge_in_triggered", "stale_callback_guarded"):
            barge_events.append(ev)
            if name == "stale_callback_guarded":
                anomalies.append(
                    {
                        "kind": "RACE_STALE_CALLBACK_GUARDED",
                        "ts_epoch": ev.get("ts_epoch"),
                        "meta": meta,
                    }
                )

    # Pairwise cross-process span overlap checks (Steward GPU/CPU vs STT & TTS)
    for st_ev in steward_spans:
        sa, sb = float(st_ev.get("start_epoch", 0.0)), float(st_ev.get("end_epoch", 0.0))
        for asr_ev in stt_spans:
            ov_ms = _intervals_overlap(
                sa,
                sb,
                float(asr_ev.get("start_epoch", 0.0)),
                float(asr_ev.get("end_epoch", 0.0)),
            )
            if ov_ms > 0.0:
                anomalies.append(
                    {
                        "kind": "OVERLAP_STEWARD_VS_STT",
                        "steward_turn_id": st_ev.get("turn_id", 0),
                        "overlap_ms": ov_ms,
                        "stt_ms": asr_ev.get("duration_ms"),
                        "ts_epoch": asr_ev.get("start_epoch"),
                    }
                )
        for tts_ev in tts_spans:
            if tts_ev.get("event") != "kokoro_clause_synth":
                continue
            ov_ms = _intervals_overlap(
                sa,
                sb,
                float(tts_ev.get("start_epoch", 0.0)),
                float(tts_ev.get("end_epoch", 0.0)),
            )
            if ov_ms > 50.0:
                anomalies.append(
                    {
                        "kind": "OVERLAP_STEWARD_VS_TTS_SYNTH",
                        "steward_turn_id": st_ev.get("turn_id", 0),
                        "tts_turn_id": tts_ev.get("turn_id", 0),
                        "overlap_ms": ov_ms,
                        "ts_epoch": tts_ev.get("start_epoch"),
                    }
                )

    def _avg(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / float(len(vals)), 2) if vals else None

    stt_rtfs = [
        float((e.get("meta") or {}).get("rtf", 0.0))
        for e in stt_spans
        if float((e.get("meta") or {}).get("rtf", 0.0)) > 0.0
    ]
    prefills = [
        float((e.get("meta") or {}).get("prefill_ms", 0.0))
        for e in exec_spans
        if float((e.get("meta") or {}).get("prefill_ms", 0.0)) > 0.0
    ]
    kv_hits = [
        float((e.get("meta") or {}).get("kv_hit_ratio", 0.0))
        for e in exec_spans
        if int((e.get("meta") or {}).get("cached_tokens", 0)) > 0
    ]
    tok_rates = [
        float((e.get("meta") or {}).get("tokens_per_sec", 0.0))
        for e in exec_spans
        if float((e.get("meta") or {}).get("tokens_per_sec", 0.0)) > 0.0
    ]
    kokoro_synths = [
        float(e.get("duration_ms", 0.0))
        for e in tts_spans
        if e.get("event") == "kokoro_clause_synth"
    ]

    return {
        "window_seconds": window_seconds,
        "events_analyzed": len(events),
        "anomaly_count": len(anomalies),
        "anomalies": anomalies[-25:],
        "summary_metrics": {
            "stt_count": len(stt_spans),
            "avg_stt_rtf": _avg(stt_rtfs),
            "executive_steps": len(exec_spans),
            "avg_prefill_ms": _avg(prefills),
            "avg_kv_hit_ratio": _avg(kv_hits),
            "avg_decode_tok_per_sec": _avg(tok_rates),
            "steward_digests": len(steward_spans),
            "kokoro_clauses_synthesized": len(kokoro_synths),
            "avg_kokoro_clause_synth_ms": _avg(kokoro_synths),
            "barge_in_events": len([e for e in barge_events if e.get("event") == "barge_in_triggered"]),
        },
        "live_processes": sample_all_gemma_processes(cfg),
        "recent_events": events[-max(1, int(tail_events)) :],
    }
