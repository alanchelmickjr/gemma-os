"""Cooperative Dual-Model Heartbeat Coordinator (Navigator E4B + Executive 26B-A4B).

Enforces single-bus GPU time-division multiplexing (so Steward and Executive
never contend simultaneously for unified LPDDR4x bandwidth), dynamic Free-RAM
continuous temporal context, and asynchronous post-turn Steward culling & digestion.
"""

import collections
import contextlib
import fcntl
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate
from .mcp_client import OutboundMcpClientHub
from .memory_graph import PRIORITY_TIERS, SalienceMemoryGraph
from .project_spine import ProjectJobSpine
from .proprioception import ProprioceptiveSnapshot
from .ram_context import FreeRamContextManager, approx_tokens
from .salience import SalienceSignals
from .sandbox import GemmaToolHarness, extract_executive_tool_call
from .vault import scrub_potential_secrets

_STEWARD_SYSTEM_PROMPT = (
    "You are the Cooperative Memory Steward & Rule Navigator for GemmaOS. "
    "Analyze the operator message and proprioceptive state. Return ONLY compact JSON with keys: "
    '{"scene_summary": str, "prediction_error": float, "consequence": float, '
    '"user_correction": float, "commitment_loop": float, "rule_touch": float, '
    '"kind": "EPISODE"|"DECISION"|"CORRECTION"|"OPEN_LOOP"|"CONCEPT", '
    '"should_store": bool}. Never scold; steer constructively.'
)

_STEWARD_POSTTURN_DIGEST_PROMPT = (
    "You are the 24/7 Memory Steward & Culler for GemmaOS. Digest the completed conversation turn "
    "between Alan (Operator) and GemmaOS. Cull trivial small-talk (should_store=false), but ALWAYS store "
    "and pin commitments/reminders/plans ('order drive tomorrow' -> kind='OPEN_LOOP', commitment_loop=0.95), "
    "operator preferences/corrections (kind='CORRECTION'), architectural/hardware facts (kind='CONCEPT' or 'DECISION'), "
    "and mark resolved open loops via resolved_loop_id when completed.\n"
    "Return ONLY compact JSON:\n"
    '{"should_store": bool, "kind": "OPEN_LOOP"|"DECISION"|"CORRECTION"|"CONCEPT"|"EPISODE", '
    '"priority": "CRITICAL_LOCKED"|"OPERATIONAL_HIGH"|"EPISODIC_STANDARD"|"EPHEMERAL_NOISE", '
    '"memory_summary": str, "pin_high_value": bool, '
    '"prediction_error": float, "consequence": float, "user_correction": float, '
    '"commitment_loop": float, "rule_touch": float, "resolved_loop_id": str|null}'
)

_EXECUTIVE_TOOLS_PROMPT = (
    "\n\nBUBBLEWRAP SANDBOX, PROJECT/TASK JOB SPINE, MCP CLIENT & LAN/INTERNET TOOLS:\n"
    "You have an isolated Linux Bubblewrap (`bwrap`) sandbox (`/workspace` & `/tmp` on SSD RW; `/home/robot/<repo>` & SSD repos RO), "
    "a relational Project/Repo & AI PM Job Spine, an outbound MCP Client Hub, and full LAN + Internet access.\n"
    "When you need live facts or want to manage tasks/repos, emit ONLY ONE `<tool_call>` block and stop:\n"
    '  <tool_call>{"tool": "sandbox_exec", "args": {"command": "git status -sb", "cwd": "/home/robot/gemma-os"}}</tool_call>\n'
    '  <tool_call>{"tool": "repo_read", "args": {"path": "/home/robot/gemma-os/README.md", "start_line": 1, "end_line": 80}}</tool_call>\n'
    '  <tool_call>{"tool": "symbol_outline", "args": {"path": "/home/robot/gemma-os/src/gemma_os/coordinator.py"}}</tool_call>\n'
    '  <tool_call>{"tool": "code_search", "args": {"pattern": "ProjectJobSpine", "path": "/home/robot/gemma-os/src"}}</tool_call>\n'
    '  <tool_call>{"tool": "git_inspect", "args": {"repo_path": "/home/robot/gemma-os", "action": "log"}}</tool_call>\n'
    '  <tool_call>{"tool": "project_list", "args": {"rescan": false}}</tool_call>\n'
    '  <tool_call>{"tool": "task_list", "args": {"project_id": null, "state": null}}</tool_call>\n'
    '  <tool_call>{"tool": "task_create", "args": {"title": "...", "project_id": "proj_gemma_os", "priority": "P1_HIGH", "state": "READY"}}</tool_call>\n'
    '  <tool_call>{"tool": "task_update", "args": {"task_id": "TSK-001", "state": "DONE", "note": "Verified"}}</tool_call>\n'
    '  <tool_call>{"tool": "work_order_assign", "args": {"task_id": "TSK-007", "objective": "...", "project_id": "proj_gemma_os", "allowed_paths": ["src/", "tests/"]}}</tool_call>\n'
    '  <tool_call>{"tool": "work_order_list", "args": {"include_approved": false}}</tool_call>\n'
    '  <tool_call>{"tool": "work_order_review", "args": {"work_order_id": "WO-001", "decision": "APPROVE", "notes": "Diff & tests verified"}}</tool_call>\n'
    '  <tool_call>{"tool": "rule_add", "args": {"rule_id": "R-NO-HARDCODED-TIME", "summary": "Never hardcode time in code"}}</tool_call>\n'
    '  <tool_call>{"tool": "loop_close", "args": {"loop_id": "mem_...", "resolution_summary": "Completed by operator"}}</tool_call>\n'
    '  <tool_call>{"tool": "memory_store", "args": {"kind": "CONCEPT", "priority": "CRITICAL_LOCKED", "summary": "..."}}</tool_call>\n'
    '  <tool_call>{"tool": "lora_status", "args": {}}</tool_call>\n'
    '  <tool_call>{"tool": "speak_aloud", "args": {"text": "Brief spoken summary for the speakerphone"}}</tool_call>\n'
    '  <tool_call>{"tool": "mcp_list", "args": {}}</tool_call>\n'
    '  <tool_call>{"tool": "mcp_call", "args": {"server": "name", "tool": "tool_name", "arguments": {}}}</tool_call>\n'
    '  <tool_call>{"tool": "net_fetch", "args": {"url": "https://example.com", "method": "GET"}}</tool_call>\n'
    '  <tool_call>{"tool": "web_search", "args": {"query": "topic", "max_results": 4}}</tool_call>\n'
    "MANDATORY LIVE TOOL & SUPERVISION RULES:\n"
    "1. Whenever the operator asks for today's news, latest updates, web research, or to find/search something online, "
    "you MUST emit a fresh `web_search` (and optionally `net_fetch`) `<tool_call>` FIRST—NEVER recycle prior conversation turns or answer from memory.\n"
    "2. Whenever the operator states a `new rule:` or asks to register an enforced rule, emit a `rule_add` `<tool_call>`.\n"
    "3. AI PM & SUPERVISION PROTOCOL: You are the Co-Architect & Supervisor—assign coding implementation tasks to Antigravity "
    "in Alan's `herdr` window via `work_order_assign` (which queues into `/home/robot/gemma-os/data/work_orders/AGY_INBOX.md` for manual read). "
    "NEVER mark a task `IN_PROGRESS` yourself unless a real worker has claimed it. When `AGY@HERDR` submits work (`VERIFYING` / `pending_supervision`), "
    "inspect the commit/diff via `git_inspect` or `repo_read` and approve or request changes via `work_order_review`.\n"
    "Wait for `<tool_result>` before answering. If no tool is needed, answer directly without `<tool_call>`."
)


class SingleBusGpuArbiter:
    """Cross-thread and cross-process mutex preventing simultaneous GPU bus contention."""

    def __init__(self, cfg: GemmaOSConfig) -> None:
        self.enabled = cfg.gpu_arbitration_enabled
        self._thread_lock = threading.RLock()
        gate = StorageBoundaryGate(cfg)
        os.makedirs(cfg.tmp_dir, exist_ok=True)
        self._lock_file_path = os.path.join(cfg.tmp_dir, "gemma_os_gpu_bus.lock")
        gate.assert_allowed_storage_path(self._lock_file_path, purpose="create GPU bus lockfile")

    @contextlib.contextmanager
    def acquire_gpu_phase(self, phase_name: str) -> Iterator[float]:
        """Acquires cross-process GPU phase mutex and yields lock wait duration in ms."""
        t_wait0 = time.monotonic()
        if not self.enabled:
            yield 0.0
            return
        with self._thread_lock:
            fd = os.open(self._lock_file_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                wait_ms = round((time.monotonic() - t_wait0) * 1000.0, 2)
                yield wait_ms
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


def _extract_first_json_object(raw: str) -> Optional[Dict[str, Any]]:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def deterministic_signal_heuristics(user_text: str, last_exit_code: int = 0) -> Dict[str, Any]:
    """Fast (<1 ms) deterministic anchor detector running ahead of Steward E4B."""
    lower = f" {user_text.lower().strip()} "
    corr_markers = (" no ", " no,", "wrong", "stop ", "don't ", "do not ", "never ", "fix that", "instead")
    loop_markers = (
        "todo",
        "remember to",
        "remember that",
        "remind me",
        "don't forget",
        "dont forget",
        "open loop",
        "next we need",
        "we need to",
        "i need to",
        "i will ",
        "i'll ",
        "tomorrow",
        "tonight",
        "next week",
        "follow up",
        "later we must",
    )
    rule_markers = (" rule", "always ", "never ", "policy", "non-negotiable", "must not")

    has_corr = any(m in lower for m in corr_markers)
    # Avoid classifying pure questions ("what do I need to do tomorrow?") as new commitments!
    is_question_only = user_text.strip().endswith("?") and any(
        q in lower for q in (" what ", " when ", " did i ", " do you ")
    ) and "i will " not in lower and "remember that" not in lower
    has_loop = (not is_question_only) and any(m in lower for m in loop_markers)
    has_rule = any(m in lower for m in rule_markers)
    has_fault = last_exit_code != 0 or any(w in lower for w in (" error", "crash", "failed", " oom", " nan "))

    kind = "EPISODE"
    if has_corr:
        kind = "CORRECTION"
    elif has_loop:
        kind = "OPEN_LOOP"

    return {
        "scene_summary": user_text.strip()[:220],
        "prediction_error": 0.40,
        "consequence": 0.85 if has_fault else 0.0,
        "user_correction": 0.95 if has_corr else 0.0,
        "commitment_loop": 0.92 if has_loop else 0.0,
        "rule_touch": 0.80 if has_rule else 0.0,
        "kind": kind,
        "should_store": bool(has_corr or has_loop or has_rule or has_fault),
    }


def build_pipeline_waterfall(
    *,
    channel: str,
    memory_frame_ms: float,
    llm_prefill_ms: float,
    llm_decode_ms: float,
    tool_exec_ms: float = 0.0,
    upstream_timings: Optional[Dict[str, Any]] = None,
    tts_first_audio_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Builds a strictly time-only chronological `[start_ms, duration_ms, end_ms]` stage waterfall."""
    ch = (channel or "TEXT").strip().upper()
    up = upstream_timings or {}
    raw_stages: List[Tuple[str, str, float]] = []

    speech_ms = max(0.0, float(up.get("speech_audio_ms", 0.0)))
    if ch == "VOICE" and (speech_ms > 0.0 or "stt_decode_ms" in up):
        raw_stages.append(("speech_audio", "Speech Capture", speech_ms))
        raw_stages.append(("vad_endpoint", "VAD Silence Gate", max(0.0, float(up.get("vad_endpoint_ms", 0.0)))))
        raw_stages.append(("wakeword_check", "Wakeword / KWS", max(0.0, float(up.get("wakeword_ms", 0.0)))))
        raw_stages.append(("stt_decode", "Parakeet STT", max(0.0, float(up.get("stt_decode_ms", 0.0)))))

    extra_mem = max(0.0, float(up.get("plasticity_ms", 0.0))) + max(0.0, float(up.get("session_frame_ms", 0.0)))
    raw_stages.append(("memory_frame", "Memory & Frame", max(0.1, float(memory_frame_ms) + extra_mem)))
    raw_stages.append(("llm_prefill", "26B KV Prefill", max(0.1, float(llm_prefill_ms))))
    if float(tool_exec_ms) > 0.5:
        raw_stages.append(("tool_exec", "Sandbox / Web Tools", float(tool_exec_ms)))
    raw_stages.append(("llm_generate", "26B Generation", max(0.1, float(llm_decode_ms))))
    if tts_first_audio_ms is not None and float(tts_first_audio_ms) >= 0.0:
        raw_stages.append(("tts_first_out", "Kokoro TTS -> Audio", float(tts_first_audio_ms)))

    stages: List[Dict[str, Any]] = []
    cursor_ms = 0.0
    for idx, (sid, base_lbl, dur) in enumerate(raw_stages, start=1):
        d_clean = round(max(0.0, dur), 1)
        end_ms = round(cursor_ms + d_clean, 1)
        stages.append(
            {
                "id": sid,
                "label": f"{idx}. {base_lbl}",
                "start_ms": round(cursor_ms, 1),
                "duration_ms": d_clean,
                "end_ms": end_ms,
            }
        )
        cursor_ms = end_ms

    total_ms = round(cursor_ms, 1)
    after_speech_ms = round(max(0.0, total_ms - speech_ms), 1)
    return {
        "channel": ch,
        "total_span_ms": total_ms,
        "response_after_speech_ms": after_speech_ms,
        "stages": stages,
    }


_SENTENCE_STREAM_BREAK_RE = re.compile(r"([.!?]+|\n+)\s+")
_FIRST_CLAUSE_BREAK_RE = re.compile(r"([:;—\u2014]|,\s+|\s+-\s+)\s*")
_LEADING_TAG_ECHO_RE = re.compile(
    r"^\s*(?:\[(?:CHANNEL|SCENE|MODE|CONTEXT)[^\]]*\]\s*|Scene\s*\(channel=[^)]*\)\s*)+",
    re.IGNORECASE,
)


def strip_leading_envelope_echo(text: str) -> str:
    """Strips any echoed `[CHANNEL=VOICE]` / `[SCENE ...]` metadata header from model output."""
    if not text:
        return ""
    return _LEADING_TAG_ECHO_RE.sub("", text)


def pop_streamable_speech_clause(
    buffer: str,
    *,
    first_clause: bool = False,
) -> Tuple[Optional[str], str]:
    """Extracts the next ready spoken clause from a live LLM token buffer for low-latency TTS.

    For the very first clause (`first_clause=True`), splits eagerly on natural prosodic clause
    pauses (`:`, `;`, `—`, `, `) once >= 18 chars (~4-6 words) are buffered so Kokoro TTS starts
    synthesizing ~0.7s into LLM generation instead of waiting for a 30-word paragraph period.
    """
    if not buffer:
        return None, ""

    m_sent = _SENTENCE_STREAM_BREAK_RE.search(buffer)
    if m_sent is not None:
        cut_end = m_sent.start(0) + len(m_sent.group(1))
        candidate = buffer[:cut_end].strip()
        if len(candidate) >= 4:
            return candidate, buffer[m_sent.end() :]

    if first_clause and len(buffer) >= 34:
        m_clause = _FIRST_CLAUSE_BREAK_RE.search(buffer, 18)
        if m_clause is not None and (len(buffer) - m_clause.end()) >= 5:
            cut_end = m_clause.start(0) + len(m_clause.group(1).rstrip())
            candidate = buffer[:cut_end].strip()
            if len(candidate) >= 14:
                return candidate, buffer[m_clause.end() :]
        if len(buffer) >= 86:
            sp = buffer.rfind(" ", 32, 80)
            if sp > 0:
                return buffer[:sp].strip(), buffer[sp + 1 :]

    return None, buffer


def append_pipeline_tts_stage(
    pipeline_timings: Optional[Dict[str, Any]],
    tts_first_audio_ms: float,
    *,
    tts_start_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Appends or updates the final `Kokoro TTS -> Audio` stage once first audio hits the speaker.

    Supports parallel overlapping `tts_start_ms` when SSE token streaming starts Kokoro synthesis
    mid-generation before the 26B finishes trailing sentences!
    """
    base = dict(pipeline_timings or {"channel": "VOICE", "stages": []})
    existing = [s for s in (base.get("stages") or []) if isinstance(s, dict) and s.get("id") != "tts_first_out"]
    last_end_ms = float(existing[-1]["end_ms"]) if existing else 0.0
    start_ms = round(max(0.0, float(tts_start_ms)), 1) if tts_start_ms is not None else last_end_ms
    dur = round(max(0.1, float(tts_first_audio_ms)), 1)
    audio_out_ms = round(start_ms + dur, 1)
    existing.append(
        {
            "id": "tts_first_out",
            "label": f"{len(existing) + 1}. Kokoro TTS -> Audio",
            "start_ms": start_ms,
            "duration_ms": dur,
            "end_ms": audio_out_ms,
        }
    )
    speech_ms = 0.0
    for s in existing:
        if s.get("id") == "speech_audio":
            speech_ms = float(s.get("duration_ms") or 0.0)
            break
    max_span_ms = max([audio_out_ms] + [float(s.get("end_ms") or 0.0) for s in existing])
    base["stages"] = existing
    base["speak_to_audio_ms"] = audio_out_ms
    base["total_span_ms"] = round(max_span_ms, 1)
    base["response_after_speech_ms"] = round(max(0.0, audio_out_ms - speech_ms), 1)
    return base
def _append_steward_audit_log(cfg: GemmaOSConfig, msg: str) -> None:
    os.makedirs(cfg.log_dir, exist_ok=True)
    log_path = os.path.join(cfg.log_dir, "master_orchestrator.log")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    safe = scrub_potential_secrets(msg.replace("\n", " ")[:360])
    try:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] [STEWARD] {safe}\n")
    except OSError:
        pass


class CooperativeCoordinator:
    """Orchestrates Steward (E4B) + SalienceMemoryGraph + FreeRamContextManager + Executive (26B-A4B)."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        graph: SalienceMemoryGraph,
        arbiter: Optional[SingleBusGpuArbiter] = None,
        tool_harness: Optional[GemmaToolHarness] = None,
        ram_context: Optional[FreeRamContextManager] = None,
        spine: Optional[ProjectJobSpine] = None,
        mcp_client: Optional[OutboundMcpClientHub] = None,
    ) -> None:
        self.cfg = cfg
        self.graph = graph
        self.arbiter = arbiter or SingleBusGpuArbiter(cfg)
        self.spine = spine or ProjectJobSpine(cfg, graph)
        self.mcp_client = mcp_client or OutboundMcpClientHub(cfg)
        self.tool_harness = tool_harness or GemmaToolHarness(
            cfg,
            project_spine=self.spine,
            mcp_client=self.mcp_client,
            memory_graph=self.graph,
        )
        self.ram_context = ram_context or FreeRamContextManager(cfg, graph)
        self._diag_lock = threading.Lock()
        self._executive_diag_ring: Deque[Dict[str, Any]] = collections.deque(maxlen=30)
        self._steward_diag_ring: Deque[Dict[str, Any]] = collections.deque(maxlen=30)
        self._steward_inflight = 0

    def get_diagnostics_snapshot(self) -> Dict[str, Any]:
        """High-level Orchestrator, Executive KV-Cache, Steward Digest, and GPU-Arbiter X-ray telemetry."""
        with self._diag_lock:
            exec_events = list(self._executive_diag_ring)
            steward_events = list(self._steward_diag_ring)
            inflight = self._steward_inflight
        return {
            "timestamp_epoch": time.time(),
            "steward_digests_inflight": inflight,
            "executive_recent": exec_events[-12:],
            "steward_recent": steward_events[-12:],
            "ram_context": self.ram_context.get_status(),
        }

    def _post_chat_completion(
        self,
        *,
        host: str,
        port: int,
        messages: List[Dict[str, str]],
        enable_thinking: bool,
        max_tokens: int,
        temperature: float,
        timeout_sec: float,
    ) -> Dict[str, Any]:
        url = f"http://{host}:{port}/v1/chat/completions"
        payload = json.dumps(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_chat_completion_streaming(
        self,
        *,
        host: str,
        port: int,
        messages: List[Dict[str, str]],
        enable_thinking: bool,
        max_tokens: int,
        temperature: float,
        timeout_sec: float,
        on_text_chunk: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Streams SSE tokens from llama-server, emitting spoken clauses mid-generation while guarding <tool_call>."""
        # Respect unit-test monkeypatches on self._post_chat_completion transparently
        bound_fn = getattr(self._post_chat_completion, "__func__", None)
        if on_text_chunk is None or bound_fn is not CooperativeCoordinator._post_chat_completion:
            resp = self._post_chat_completion(
                host=host,
                port=port,
                messages=messages,
                enable_thinking=enable_thinking,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_sec=timeout_sec,
            )
            if on_text_chunk is not None:
                txt = str((resp.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
                if txt and "<tool_call" not in txt and not txt.lstrip().startswith(("{", "```")):
                    on_text_chunk(txt)
            return resp

        url = f"http://{host}:{port}/v1/chat/completions"
        payload = json.dumps(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "cache_prompt": True,
                "stream": True,
                "timings_per_token": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )

        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        stream_buf = ""
        full_so_far = ""
        suppress_audio = False
        emitted_clauses = 0
        first_chunk_mono: Optional[float] = None
        last_usage: Dict[str, Any] = {}
        last_timings: Dict[str, Any] = {}

        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            for raw_bytes in resp:
                line = raw_bytes.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    pkt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if isinstance(pkt.get("usage"), dict):
                    last_usage = pkt["usage"]
                if isinstance(pkt.get("timings"), dict):
                    last_timings = pkt["timings"]

                choices = pkt.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                r_tok = delta.get("reasoning_content")
                if r_tok:
                    reasoning_parts.append(str(r_tok))
                c_tok = delta.get("content")
                if not c_tok:
                    continue

                tok_str = str(c_tok)
                content_parts.append(tok_str)
                full_so_far += tok_str
                if suppress_audio:
                    continue

                stream_buf += tok_str
                lead = full_so_far.lstrip()
                if not lead:
                    continue
                if lead.startswith(("<tool", "```", "{", "[TOOL")) or "<tool_call" in full_so_far:
                    suppress_audio = True
                    tc_pos = stream_buf.find("<tool_call")
                    if tc_pos > 0:
                        prefix_clean = stream_buf[:tc_pos].strip()
                        if len(prefix_clean) >= 8:
                            if first_chunk_mono is None:
                                first_chunk_mono = time.monotonic()
                            emitted_clauses += 1
                            on_text_chunk(prefix_clean)
                    stream_buf = ""
                    continue

                # Hold back the first ~24 non-whitespace chars (~5 tokens) to rule out tool JSON or echoed [CHANNEL=...] tag
                if emitted_clauses == 0 and len(lead) < 24:
                    continue
                if emitted_clauses == 0 and "[" in stream_buf[:12]:
                    stream_buf = strip_leading_envelope_echo(stream_buf)
                    if len(stream_buf.strip()) < 16:
                        continue

                while True:
                    clause, remainder = pop_streamable_speech_clause(
                        stream_buf,
                        first_clause=(emitted_clauses == 0),
                    )
                    if clause is None:
                        break
                    stream_buf = remainder
                    if first_chunk_mono is None:
                        first_chunk_mono = time.monotonic()
                    emitted_clauses += 1
                    on_text_chunk(clause)

        if not suppress_audio and stream_buf.strip():
            rem = strip_leading_envelope_echo(stream_buf).strip()
            if "<tool_call" in rem:
                rem = rem.split("<tool_call", 1)[0].strip()
            if rem and not rem.lstrip().startswith(("<tool", "```", "{", "[TOOL")):
                if first_chunk_mono is None:
                    first_chunk_mono = time.monotonic()
                emitted_clauses += 1
                on_text_chunk(rem)

        return {
            "choices": [
                {
                    "message": {
                        "content": strip_leading_envelope_echo("".join(content_parts)).strip(),
                        "reasoning_content": "".join(reasoning_parts),
                    }
                }
            ],
            "usage": last_usage,
            "timings": last_timings,
            "_first_chunk_mono": first_chunk_mono,
            "_emitted_clauses": emitted_clauses,
        }

    def curate_pre_turn_frame(
        self,
        user_message: str,
        *,
        repo_root: Optional[str] = None,
        last_exit_code: int = 0,
        active_symbols: Optional[List[str]] = None,
        write_lease_active: bool = False,
        use_live_steward_if_up: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """PHASE_PRE_FRAME: <3 ms deterministic anchors + recall (or optional sync Steward)."""
        safe_message = scrub_potential_secrets(user_message)
        now_ts = time.time()
        snap: ProprioceptiveSnapshot = self.graph.sensor.capture(
            repo_root=repo_root,
            last_exit_code=last_exit_code,
            active_symbols=active_symbols,
            now_epoch=now_ts,
        )
        heur = deterministic_signal_heuristics(safe_message, last_exit_code=last_exit_code)
        steward_parsed: Optional[Dict[str, Any]] = None

        run_sync_steward = (
            self.cfg.steward_preturn_sync
            if use_live_steward_if_up is None
            else (bool(use_live_steward_if_up) and self.cfg.steward_preturn_sync)
        )
        if run_sync_steward:
            try:
                with self.arbiter.acquire_gpu_phase("PHASE_PRE_FRAME"):
                    resp = self._post_chat_completion(
                        host=self.cfg.steward_host,
                        port=self.cfg.steward_port,
                        messages=[
                            {"role": "system", "content": _STEWARD_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": (
                                    f"Operator: {safe_message}\n"
                                    f"State: branch={snap.git_branch}, exit_code={snap.last_exit_code}, "
                                    f"ssd_free_mib={snap.ssd_avail_mib}"
                                ),
                            },
                        ],
                        enable_thinking=False,
                        max_tokens=160,
                        temperature=0.1,
                        timeout_sec=self.cfg.steward_digest_timeout_seconds,
                    )
                content = resp["choices"][0]["message"].get("content", "")
                steward_parsed = _extract_first_json_object(content)
            except (OSError, urllib.error.URLError, KeyError, ValueError):
                steward_parsed = None

        merged = dict(heur)
        if steward_parsed:
            merged["scene_summary"] = str(steward_parsed.get("scene_summary") or heur["scene_summary"])[:240]
            merged["prediction_error"] = float(steward_parsed.get("prediction_error", heur["prediction_error"]))
            for k in ("consequence", "user_correction", "commitment_loop", "rule_touch"):
                merged[k] = max(float(heur[k]), float(steward_parsed.get(k, 0.0)))
            cand_kind = str(steward_parsed.get("kind", heur["kind"]))
            if cand_kind in ("EPISODE", "DECISION", "CORRECTION", "OPEN_LOOP", "CONCEPT"):
                merged["kind"] = cand_kind
            merged["should_store"] = bool(merged["should_store"] or steward_parsed.get("should_store", False))

        pre_stored_node_id: Optional[str] = None
        if merged["should_store"]:
            signals = SalienceSignals(
                prediction_error=merged["prediction_error"],
                consequence=merged["consequence"],
                user_correction=merged["user_correction"],
                commitment_loop=merged["commitment_loop"],
                rule_touch=merged["rule_touch"],
            )
            prio = "OPERATIONAL_HIGH" if merged["kind"] in ("OPEN_LOOP", "CORRECTION") else "EPISODIC_STANDARD"
            pre_stored_node_id = self.graph.ingest_node(
                kind=merged["kind"],
                summary=merged["scene_summary"],
                signals=signals,
                priority=prio,
                snapshot=snap,
                now_epoch=now_ts,
            )

        frame = self.graph.build_attention_frame(
            query=safe_message,
            scene_summary=merged["scene_summary"],
            snapshot=snap,
            write_lease_active=write_lease_active,
            now_epoch=now_ts,
        )
        board = self.spine.get_board_snapshot()
        if board["active_focus"]:
            frame["job_spine_active"] = board["active_focus"]
        if board.get("pending_supervision"):
            frame["pending_supervision"] = board["pending_supervision"]
        if board.get("queued_for_agy"):
            frame["queued_for_agy"] = [
                {"work_order_id": w["work_order_id"], "task_id": w["task_id"], "status": w["status"], "objective": w["objective"][:120]}
                for w in board["queued_for_agy"][:5]
            ]
        if pre_stored_node_id:
            frame["pre_ingested_node_id"] = pre_stored_node_id
        return frame

    def digest_completed_turn(
        self,
        turn_record: Dict[str, Any],
        *,
        pre_ingested_node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """PHASE_STEWARD_DIGEST: Steward E4B culls and digests a completed exchange into memory + RAM bank."""
        user_txt = str(turn_record.get("user_text") or "").strip()
        reply_txt = str(turn_record.get("reply_text") or "").strip()
        turn_id = int(turn_record.get("turn_id") or 0)
        heur = deterministic_signal_heuristics(user_txt)

        open_loops = self.graph.list_open_loops()[:6]
        loops_compact = [
            {"loop_id": lp["loop_id"], "summary": lp["summary"][:120]} for lp in open_loops
        ]

        parsed: Optional[Dict[str, Any]] = None
        steward_wait_ms = 0.0
        steward_eval_ms = 0.0
        if self.cfg.steward_postturn_digest_enabled:
            with self._diag_lock:
                self._steward_inflight += 1
            try:
                with self.arbiter.acquire_gpu_phase("PHASE_STEWARD_DIGEST") as lock_wait_ms:
                    steward_wait_ms = float(lock_wait_ms)
                    t_st0 = time.monotonic()
                    resp = self._post_chat_completion(
                        host=self.cfg.steward_host,
                        port=self.cfg.steward_port,
                        messages=[
                            {"role": "system", "content": _STEWARD_POSTTURN_DIGEST_PROMPT},
                            {
                                "role": "user",
                                "content": (
                                    f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(float(turn_record.get('created_at_epoch', time.time()))))}\n"
                                    f"Channel: {turn_record.get('channel', 'TEXT')} | Tools used: {turn_record.get('tool_count', 0)}\n"
                                    f"Active Open Loops: {json.dumps(loops_compact)}\n"
                                    f"Operator: {user_txt[:900]}\n"
                                    f"GemmaOS: {reply_txt[:900]}"
                                ),
                            },
                        ],
                        enable_thinking=False,
                        max_tokens=220,
                        temperature=0.1,
                        timeout_sec=self.cfg.steward_digest_timeout_seconds,
                    )
                    steward_eval_ms = round((time.monotonic() - t_st0) * 1000.0, 1)
                raw_content = str(resp["choices"][0]["message"].get("content") or "")
                parsed = _extract_first_json_object(raw_content)
            except (OSError, urllib.error.URLError, KeyError, ValueError):
                parsed = None
            finally:
                with self._diag_lock:
                    self._steward_inflight = max(0, self._steward_inflight - 1)

        should_store = bool(heur["should_store"])
        kind = str(heur["kind"])
        priority = "OPERATIONAL_HIGH" if kind in ("OPEN_LOOP", "CORRECTION") else "EPISODIC_STANDARD"
        mem_summary = heur["scene_summary"]
        pin_hv = bool(should_store or int(turn_record.get("tool_count", 0)) > 0)
        resolved_loop_id: Optional[str] = None

        pred_err = float(heur["prediction_error"])
        conseq = float(heur["consequence"])
        u_corr = float(heur["user_correction"])
        c_loop = float(heur["commitment_loop"])
        r_touch = float(heur["rule_touch"])

        if parsed:
            should_store = bool(should_store or parsed.get("should_store", False))
            cand_kind = str(parsed.get("kind") or kind).upper()
            if cand_kind in ("OPEN_LOOP", "DECISION", "CORRECTION", "CONCEPT", "EPISODE"):
                kind = cand_kind
            cand_prio = str(parsed.get("priority") or priority).upper()
            if cand_prio in PRIORITY_TIERS:
                priority = cand_prio
            if parsed.get("memory_summary"):
                mem_summary = str(parsed["memory_summary"]).strip()[:260]
            pin_hv = bool(pin_hv or parsed.get("pin_high_value", False))
            pred_err = max(pred_err, min(1.0, max(0.0, float(parsed.get("prediction_error", pred_err)))))
            conseq = max(conseq, min(1.0, max(0.0, float(parsed.get("consequence", 0.0)))))
            u_corr = max(u_corr, min(1.0, max(0.0, float(parsed.get("user_correction", 0.0)))))
            c_loop = max(c_loop, min(1.0, max(0.0, float(parsed.get("commitment_loop", 0.0)))))
            r_touch = max(r_touch, min(1.0, max(0.0, float(parsed.get("rule_touch", 0.0)))))
            if kind == "OPEN_LOOP":
                c_loop = max(c_loop, 0.90)
            if isinstance(parsed.get("resolved_loop_id"), str) and parsed["resolved_loop_id"].strip():
                resolved_loop_id = parsed["resolved_loop_id"].strip()

        if resolved_loop_id and any(lp["loop_id"] == resolved_loop_id for lp in open_loops):
            try:
                self.graph.close_open_loop(resolved_loop_id, resolution_summary=mem_summary)
                _append_steward_audit_log(self.cfg, f"Closed resolved open loop {resolved_loop_id} from turn #{turn_id}")
            except Exception:
                pass

        stored_node_id = pre_ingested_node_id
        if should_store and mem_summary:
            try:
                if pre_ingested_node_id is None:
                    # Store newly culled Steward memory node
                    signals = SalienceSignals(
                        prediction_error=pred_err,
                        consequence=conseq,
                        user_correction=u_corr,
                        commitment_loop=c_loop,
                        rule_touch=r_touch,
                    )
                    stored_node_id = self.graph.ingest_node(
                        kind=kind,
                        summary=mem_summary,
                        signals=signals,
                        priority=priority,
                    )
                    _append_steward_audit_log(
                        self.cfg,
                        f"Culled turn #{turn_id} -> stored {kind} ({priority}) {stored_node_id}: {mem_summary[:140]}",
                    )
                elif parsed and parsed.get("memory_summary"):
                    # Refine pre-ingested raw user snippet with Steward's crisp summary
                    with self.graph._lock:
                        self.graph._conn.execute(
                            "UPDATE memory_nodes SET summary = ?, updated_at_epoch = ? WHERE node_id = ?",
                            (scrub_potential_secrets(mem_summary), time.time(), pre_ingested_node_id),
                        )
                        self.graph._conn.commit()
                    _append_steward_audit_log(
                        self.cfg,
                        f"Refined pre-ingested {kind} {pre_ingested_node_id} from turn #{turn_id}: {mem_summary[:140]}",
                    )
            except Exception:
                pass

        if not should_store and not pin_hv:
            # Steward judged this exchange trivial/ephemeral: down-weight so it fades from active scene focus
            sal_est = round(min(0.12, 0.25 * pred_err), 4)
        else:
            sal_est = round(
                min(
                    1.0,
                    0.25 * pred_err + 0.25 * conseq + 0.25 * u_corr + 0.15 * c_loop + 0.10 * r_touch + (0.25 if pin_hv else 0.0),
                ),
                4,
            )
        if turn_id > 0:
            try:
                self.graph.update_dialogue_turn_digest(
                    turn_id,
                    salience_score=sal_est,
                    pinned_high_value=pin_hv,
                    digest_node_id=stored_node_id,
                )
            except Exception:
                pass
            self.ram_context.promote_turn_in_ram(
                turn_id,
                salience_score=sal_est,
                pinned_high_value=pin_hv,
                digest_node_id=stored_node_id,
            )

        with self._diag_lock:
            self._steward_diag_ring.append(
                {
                    "timestamp_epoch": time.time(),
                    "turn_id": turn_id,
                    "gpu_lock_wait_ms": steward_wait_ms,
                    "steward_eval_ms": steward_eval_ms,
                    "should_store": should_store,
                    "pinned_high_value": pin_hv,
                    "salience_score": sal_est,
                    "stored_node_id": stored_node_id,
                }
            )

        return {
            "turn_id": turn_id,
            "stored_node_id": stored_node_id,
            "pinned_high_value": pin_hv,
            "salience_score": sal_est,
            "resolved_loop_id": resolved_loop_id,
        }

    def digest_completed_turn_async(
        self,
        turn_record: Dict[str, Any],
        *,
        pre_ingested_node_id: Optional[str] = None,
    ) -> threading.Thread:
        th = threading.Thread(
            target=self.digest_completed_turn,
            kwargs={"turn_record": turn_record, "pre_ingested_node_id": pre_ingested_node_id},
            daemon=True,
        )
        th.start()
        return th

    def run_executive_turn(
        self,
        user_message: str,
        *,
        attention_frame: Optional[Dict[str, Any]] = None,
        enable_thinking: bool = False,
        enable_sandbox_tools: Optional[bool] = None,
        channel: str = "TEXT",
        persist_to_stream: bool = True,
        async_steward_digest: bool = True,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        upstream_timings: Optional[Dict[str, Any]] = None,
        on_text_chunk: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """PHASE_EXECUTIVE: Executive 26B-A4B with continuous Free-RAM temporal context & bwrap tools."""
        turn_t0 = time.monotonic()
        now_epoch = time.time()
        safe_message = scrub_potential_secrets(user_message)
        t_mem0 = time.monotonic()
        frame = attention_frame or self.curate_pre_turn_frame(safe_message)
        tools_active = self.cfg.sandbox_tools_enabled if enable_sandbox_tools is None else bool(enable_sandbox_tools)
        ch = (channel or "TEXT").strip().upper()
        if ch == "VOICE":
            eff_max_tokens = min(max_tokens, 420) if not enable_thinking else max(max_tokens, 1024)
        else:
            eff_max_tokens = max(max_tokens, 2560) if enable_thinking else max(max_tokens, 1024)

        temporal_ctx = self.ram_context.compose_temporal_context(safe_message, now_epoch=now_epoch)
        memory_frame_ms = round((time.monotonic() - t_mem0) * 1000.0, 2)

        # 1. 100% KV-Prefix-Stable System Message:
        # Static Identity + Unified Voice/STT Rule + Tool Schemas + Sorted Rules + Sorted Open Loops +
        # Query-Independent RAM-Pinned History + Block-Anchored Append-Only Dialogue Stream!
        rules_list = sorted(str(r) for r in (frame.get("enforced_rules") or []) if r)
        loops_list = sorted(
            (
                f"{lp.get('loop_id', '')}: {lp.get('summary', '')}"
                for lp in (frame.get("open_loops") or [])
                if isinstance(lp, dict)
            )
        )
        static_sys_parts: List[str] = [
            "You are Gemma-Prime (GemmaOS 26B-A4B Executive ML & Code Co-Architect running locally on Alan's 64 GB Jetson AGX Xavier; "
            f"voice wake-phrase: '{self.cfg.voice_wakeword_phrase}'). "
            "Speak naturally, directly, and concisely like a sharp human engineering partner—NEVER output fake sci-fi headers like "
            "'[SYSTEM STATUS: ...]' or '[MODE: ...]'. Respect enforced_rules, track open_loops & temporal context accurately, "
            "and use your Bubblewrap tools whenever live repo, system, LAN, or web verification helps.\n"
            "VOICE & STT CHANNEL PROTOCOL (DEFAULT STT-ERROR TOLERANCE): Whenever `channel=VOICE` is indicated in the user scene, "
            "reply naturally in 1-3 crisp spoken sentences without markdown tables or metadata brackets (NEVER echo `[CHANNEL=...]`), "
            "and automatically compensate for minor STT phonetic near-misses or homophones ('daatus report' -> 'status report', "
            "'waycor' -> 'wakeword', 'b wrap' -> 'bwrap', 'jim a prime' -> 'Gemma-Prime') without pedantic clarification unless an action would be destructive."
            + (_EXECUTIVE_TOOLS_PROMPT if tools_active else "")
        ]
        if rules_list:
            static_sys_parts.append("ENFORCED_STANDING_RULES:\n" + "\n".join(f"- {r}" for r in rules_list))
        if loops_list:
            static_sys_parts.append("OPEN_COMMITMENT_LOOPS:\n" + "\n".join(f"- {lp}" for lp in loops_list))
        static_hist = str(temporal_ctx.get("static_prefix_block") or "").strip()
        if static_hist:
            static_sys_parts.append(static_hist)
        system_context = "\n\n".join(static_sys_parts)

        # 2. Compact Per-Turn User Envelope (~110-160 tokens on VOICE at the very tail of KV cache):
        prop = frame.get("proprioception") or {}
        recall_cap = 3 if ch == "VOICE" else 6
        rec_char_cap = 135 if ch == "VOICE" else 210
        recalls_raw = (frame.get("causal_recalls") or [])[:recall_cap]
        recall_lines = [
            f"- [{rc.get('kind', 'MEM')} {rc.get('node_id', '')}] {str(rc.get('summary', ''))[:rec_char_cap]}"
            for rc in recalls_raw
            if isinstance(rc, dict)
        ]
        user_env_parts: List[str] = [
            f"Scene (channel={ch}, mode={frame.get('mode', 'ARCHITECT_READ_ONLY')}, "
            f"branch={prop.get('git_branch', 'unknown')}, {temporal_ctx.get('dynamic_tail_block', '')})"
        ]
        if recall_lines:
            user_env_parts.append("ACTIVE_CAUSAL_RECALLS:\n" + "\n".join(recall_lines))
        if frame.get("job_spine_active"):
            spine_brief = "; ".join(
                f"{t.get('task_id')}:{t.get('state')} ({str(t.get('title', ''))[:60]})"
                for t in (frame.get("job_spine_active") or [])[:4]
                if isinstance(t, dict)
            )
            if spine_brief:
                user_env_parts.append(f"ACTIVE_JOB_SPINE: {spine_brief}")
        if frame.get("pending_supervision"):
            user_env_parts.append(f"PENDING_SUPERVISION: {json.dumps(frame['pending_supervision'], separators=(',', ':'))[:260]}")
        user_env_parts.append(f"Operator: {safe_message}")
        user_turn_content = "\n".join(user_env_parts)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_context},
            {"role": "user", "content": user_turn_content},
        ]

        tool_trace: List[Dict[str, Any]] = []
        max_steps = (min(2, self.cfg.sandbox_max_tool_steps) if ch == "VOICE" else self.cfg.sandbox_max_tool_steps) if tools_active else 0
        resp: Dict[str, Any] = {}
        content_str = ""
        reasoning_str = ""
        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_eval_prompt_tokens = 0
        total_completion_tokens = 0
        total_pred_ms = 0.0
        total_prefill_ms = 0.0
        total_tool_ms = 0.0
        total_gpu_wait_ms = 0.0
        first_chunk_ms: Optional[float] = None

        for step_idx in range(max_steps + 1):
            step_t0 = time.monotonic()
            with self.arbiter.acquire_gpu_phase("PHASE_EXECUTIVE") as gpu_wait:
                total_gpu_wait_ms += float(gpu_wait)
                if on_text_chunk is not None:
                    resp = self._post_chat_completion_streaming(
                        host=self.cfg.executive_host,
                        port=self.cfg.executive_port,
                        messages=messages,
                        enable_thinking=enable_thinking,
                        max_tokens=eff_max_tokens,
                        temperature=temperature,
                        timeout_sec=self.cfg.http_request_timeout_seconds,
                        on_text_chunk=on_text_chunk,
                    )
                else:
                    resp = self._post_chat_completion(
                        host=self.cfg.executive_host,
                        port=self.cfg.executive_port,
                        messages=messages,
                        enable_thinking=enable_thinking,
                        max_tokens=eff_max_tokens,
                        temperature=temperature,
                        timeout_sec=self.cfg.http_request_timeout_seconds,
                    )
            step_ms = (time.monotonic() - step_t0) * 1000.0
            if first_chunk_ms is None and resp.get("_first_chunk_mono") is not None:
                first_chunk_ms = round((float(resp["_first_chunk_mono"]) - turn_t0) * 1000.0, 1)

            choice_msg = resp["choices"][0]["message"]
            content_str = strip_leading_envelope_echo(str(choice_msg.get("content") or "")).strip()
            reasoning_str = str(choice_msg.get("reasoning_content") or "").strip()

            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            cache_n = int(
                timings.get("cache_n")
                or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or 0
            )
            eval_p_n = int(timings.get("prompt_n") or 0)
            p_tok = int(usage.get("prompt_tokens") or (cache_n + eval_p_n) or 0)
            c_tok = int(
                usage.get("completion_tokens")
                or timings.get("predicted_n")
                or approx_tokens(content_str + reasoning_str)
            )
            if "prompt_ms" in timings or "predicted_ms" in timings:
                pref_ms = float(timings.get("prompt_ms") or 0.0)
                pred_ms = float(timings.get("predicted_ms") or max(0.5, step_ms - pref_ms))
            else:
                pref_ms = step_ms * 0.35
                pred_ms = step_ms * 0.65
            total_prompt_tokens = max(total_prompt_tokens, p_tok)
            total_cached_tokens = max(total_cached_tokens, cache_n)
            total_eval_prompt_tokens += eval_p_n
            total_completion_tokens += c_tok
            total_prefill_ms += max(0.1, pref_ms)
            total_pred_ms += max(0.5, pred_ms)

            parsed_call = extract_executive_tool_call(content_str) if (tools_active and step_idx < max_steps) else None
            if parsed_call is None:
                break

            tool_name = parsed_call["tool"]
            tool_args = parsed_call["args"]
            t_tool0 = time.monotonic()
            tool_res = self.tool_harness.execute_tool(tool_name, tool_args)
            t_tool_dt = round((time.monotonic() - t_tool0) * 1000.0, 1)
            total_tool_ms += t_tool_dt
            tool_trace.append(
                {
                    "step": step_idx + 1,
                    "tool": tool_name,
                    "args": tool_args,
                    "ok": bool(tool_res.get("ok")),
                    "duration_ms": t_tool_dt,
                }
            )
            messages.append({"role": "assistant", "content": content_str})
            follow_up = (
                f"<tool_result>\n{json.dumps(tool_res, ensure_ascii=False)}\n</tool_result>\n"
                + (
                    "Synthesize your final grounded answer for the operator without calling further tools."
                    if (step_idx + 1) >= max_steps
                    else "Use another `<tool_call>` if needed, or provide your final grounded answer."
                )
            )
            messages.append({"role": "user", "content": follow_up})

        if not content_str and reasoning_str:
            # Thinking trace hit max_tokens before closing </thought> (common after rich web_search/tool_result).
            # Run a fast deterministic enable_thinking=False finalization pass so the operator always receives
            # a clean grounded answer instead of a raw truncated thinking dump.
            try:
                finalize_msgs = list(messages) + [
                    {
                        "role": "user",
                        "content": (
                            f"[Internal analysis notes already completed:\n{reasoning_str[-1600:]}\n]\n"
                            "Now deliver the direct, concise final answer to the operator without repeating internal notes."
                        ),
                    }
                ]
                fin_t0 = time.monotonic()
                with self.arbiter.acquire_gpu_phase("PHASE_EXECUTIVE"):
                    fin_resp = self._post_chat_completion(
                        host=self.cfg.executive_host,
                        port=self.cfg.executive_port,
                        messages=finalize_msgs,
                        enable_thinking=False,
                        max_tokens=360 if ch == "VOICE" else 1024,
                        temperature=temperature,
                        timeout_sec=self.cfg.http_request_timeout_seconds,
                    )
                fin_ms = (time.monotonic() - fin_t0) * 1000.0
                fin_choice = fin_resp["choices"][0]["message"]
                fin_content = str(fin_choice.get("content") or "").strip()
                if fin_content:
                    content_str = fin_content
                    if on_text_chunk is not None:
                        if first_chunk_ms is None:
                            first_chunk_ms = round((time.monotonic() - turn_t0) * 1000.0, 1)
                        on_text_chunk(fin_content)
                    fin_usage = fin_resp.get("usage") or {}
                    fin_timings = fin_resp.get("timings") or {}
                    total_completion_tokens += int(
                        fin_usage.get("completion_tokens")
                        or fin_timings.get("predicted_n")
                        or approx_tokens(fin_content)
                    )
                    total_prefill_ms += float(fin_timings.get("prompt_ms") or 0.0)
                    total_pred_ms += max(1.0, float(fin_timings.get("predicted_ms") or fin_ms))
            except (OSError, urllib.error.URLError, KeyError, ValueError):
                pass
            if not content_str:
                content_str = reasoning_str[-800:].strip()

        wall_elapsed_ms = round((time.monotonic() - turn_t0) * 1000.0, 1)
        tok_per_sec = round(
            (total_completion_tokens * 1000.0 / max(1.0, total_pred_ms)),
            1,
        )
        pipeline_timings = build_pipeline_waterfall(
            channel=ch,
            memory_frame_ms=memory_frame_ms,
            llm_prefill_ms=total_prefill_ms,
            llm_decode_ms=total_pred_ms,
            tool_exec_ms=total_tool_ms,
            upstream_timings=upstream_timings,
        )

        turn_id = 0
        if persist_to_stream and safe_message.strip():
            recalls_cnt = len(frame.get("causal_recalls") or [])
            pre_node = frame.get("pre_ingested_node_id")
            turn_rec = self.graph.append_dialogue_turn(
                user_text=safe_message,
                reply_text=content_str,
                channel=ch,
                frame_id=frame.get("frame_id"),
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                elapsed_ms=wall_elapsed_ms,
                tokens_per_sec=tok_per_sec,
                recalled_count=recalls_cnt,
                tool_count=len(tool_trace),
                salience_score=0.75 if pre_node else 0.25,
                pinned_high_value=bool(pre_node or tool_trace),
                digest_node_id=pre_node,
                pipeline_timings=pipeline_timings,
                now_epoch=now_epoch,
            )
            turn_id = int(turn_rec["turn_id"])
            self.ram_context.record_turn(turn_rec)
            if self.cfg.steward_postturn_digest_enabled:
                if async_steward_digest:
                    self.digest_completed_turn_async(turn_rec, pre_ingested_node_id=pre_node)
                else:
                    self.digest_completed_turn(turn_rec, pre_ingested_node_id=pre_node)

        denom_kv = max(1, total_cached_tokens + total_eval_prompt_tokens)
        kv_hit_ratio = round(total_cached_tokens / float(denom_kv), 4) if total_cached_tokens > 0 else 0.0
        with self._diag_lock:
            self._executive_diag_ring.append(
                {
                    "timestamp_epoch": now_epoch,
                    "turn_id": turn_id,
                    "channel": ch,
                    "gpu_lock_wait_ms": round(total_gpu_wait_ms, 2),
                    "memory_frame_ms": memory_frame_ms,
                    "cached_tokens": total_cached_tokens,
                    "eval_prompt_tokens": total_eval_prompt_tokens,
                    "kv_hit_ratio": kv_hit_ratio,
                    "prefill_ms": round(total_prefill_ms, 1),
                    "first_chunk_ms": first_chunk_ms,
                    "decode_ms": round(total_pred_ms, 1),
                    "tool_exec_ms": round(total_tool_ms, 1),
                    "completion_tokens": total_completion_tokens,
                    "tokens_per_sec": tok_per_sec,
                    "tool_steps": len(tool_trace),
                }
            )

        return {
            "turn_id": turn_id,
            "created_at_epoch": now_epoch,
            "frame_id": frame["frame_id"],
            "content": content_str,
            "reasoning_content": reasoning_str,
            "tool_calls": tool_trace,
            "prompt_tokens": total_prompt_tokens,
            "cached_tokens": total_cached_tokens,
            "eval_prompt_tokens": total_eval_prompt_tokens,
            "kv_hit_ratio": kv_hit_ratio,
            "first_chunk_ms": first_chunk_ms,
            "completion_tokens": total_completion_tokens,
            "elapsed_ms": wall_elapsed_ms,
            "tokens_per_sec": tok_per_sec,
            "temporal_context": {
                "now_local": temporal_ctx["now_local"],
                "idle_since_prev_turn": temporal_ctx["idle_since_prev_turn"],
                "dynamic_prompt_tokens": temporal_ctx["dynamic_prompt_tokens"],
                "verbatim_turns_included": temporal_ctx["verbatim_turns_included"],
                "pinned_episodes_included": temporal_ctx["pinned_episodes_included"],
            },
            "timings": resp.get("timings", {}),
            "pipeline_timings": pipeline_timings,
        }
