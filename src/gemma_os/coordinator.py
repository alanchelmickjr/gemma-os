"""Cooperative Dual-Model Heartbeat Coordinator (Navigator E4B + Executive 26B-A4B).

Enforces single-bus GPU time-division multiplexing (so Steward and Executive
never contend simultaneously for unified LPDDR4x bandwidth) and cooperative
feed-forward steering via pinned AttentionFrames.
"""

import contextlib
import fcntl
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate
from .memory_graph import SalienceMemoryGraph
from .proprioception import ProprioceptiveSnapshot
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

_EXECUTIVE_TOOLS_PROMPT = (
    "\n\nBUBBLEWRAP SANDBOX, REPO & LAN/INTERNET TOOLS:\n"
    "You have an isolated Linux Bubblewrap (`bwrap`) sandbox with SSD `/workspace` & `/tmp` (RW), "
    "`/home/robot/<repo>` & SSD repos (RO), plus full LAN (`eth0` / `tailscale0` / `127.0.0.1`) & Internet access.\n"
    "When you need live facts from the computer, repos, LAN, or web, output ONLY ONE tool block and stop:\n"
    '  <tool_call>{"tool": "sandbox_exec", "args": {"command": "git status -sb", "cwd": "/home/robot/gemma-os"}}</tool_call>\n'
    '  <tool_call>{"tool": "repo_read", "args": {"path": "/home/robot/gemma-os/README.md", "start_line": 1, "end_line": 80}}</tool_call>\n'
    '  <tool_call>{"tool": "net_fetch", "args": {"url": "https://example.com", "method": "GET"}}</tool_call>\n'
    '  <tool_call>{"tool": "web_search", "args": {"query": "topic", "max_results": 4}}</tool_call>\n'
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
    def acquire_gpu_phase(self, phase_name: str) -> Iterator[str]:
        if not self.enabled:
            yield phase_name
            return
        with self._thread_lock:
            fd = os.open(self._lock_file_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield phase_name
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
    """Deterministic anchor detector backing up (or running ahead of) Steward E4B."""
    lower = user_text.lower()
    corr_markers = ("no ", "wrong", "stop", "don't", "do not", "never", "fix that", "instead")
    loop_markers = ("todo", "remember to", "open loop", "next we need", "follow up", "later we must")
    rule_markers = ("rule", "always", "never", "policy", "non-negotiable", "must not")

    has_corr = any(m in lower for m in corr_markers)
    has_loop = any(m in lower for m in loop_markers)
    has_rule = any(m in lower for m in rule_markers)
    has_fault = last_exit_code != 0 or any(w in lower for w in ("error", "crash", "failed", "oom", "nan"))

    kind = "EPISODE"
    if has_corr:
        kind = "CORRECTION"
    elif has_loop:
        kind = "OPEN_LOOP"

    return {
        "scene_summary": user_text.strip()[:180],
        "prediction_error": 0.40,
        "consequence": 0.85 if has_fault else 0.0,
        "user_correction": 0.95 if has_corr else 0.0,
        "commitment_loop": 0.90 if has_loop else 0.0,
        "rule_touch": 0.80 if has_rule else 0.0,
        "kind": kind,
        "should_store": bool(has_corr or has_loop or has_rule or has_fault),
    }


class CooperativeCoordinator:
    """Orchestrates Steward (E4B) -> SalienceMemoryGraph -> AttentionFrame -> Executive (26B-A4B)."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        graph: SalienceMemoryGraph,
        arbiter: Optional[SingleBusGpuArbiter] = None,
        tool_harness: Optional[GemmaToolHarness] = None,
    ) -> None:
        self.cfg = cfg
        self.graph = graph
        self.arbiter = arbiter or SingleBusGpuArbiter(cfg)
        self.tool_harness = tool_harness or GemmaToolHarness(cfg)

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

    def curate_pre_turn_frame(
        self,
        user_message: str,
        *,
        repo_root: Optional[str] = None,
        last_exit_code: int = 0,
        active_symbols: Optional[List[str]] = None,
        write_lease_active: bool = False,
        use_live_steward_if_up: bool = True,
    ) -> Dict[str, Any]:
        """PHASE_PRE_FRAME: Steward + deterministic anchors update graph and publish AttentionFrame."""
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

        if use_live_steward_if_up:
            steward_timeout = max(1.0, self.cfg.steward_preturn_budget_ms / 1000.0 * 10.0)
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
                        timeout_sec=steward_timeout,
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
                if heur[k] > 0.0:
                    merged[k] = max(float(heur[k]), float(steward_parsed.get(k, 0.0)))
                else:
                    merged[k] = 0.0
            cand_kind = str(steward_parsed.get("kind", heur["kind"]))
            if cand_kind in ("EPISODE", "DECISION", "CORRECTION", "OPEN_LOOP", "CONCEPT"):
                merged["kind"] = cand_kind
            merged["should_store"] = bool(merged["should_store"] or steward_parsed.get("should_store", False))

        if merged["should_store"]:
            signals = SalienceSignals(
                prediction_error=merged["prediction_error"],
                consequence=merged["consequence"],
                user_correction=merged["user_correction"],
                commitment_loop=merged["commitment_loop"],
                rule_touch=merged["rule_touch"],
            )
            self.graph.ingest_node(
                kind=merged["kind"],
                summary=merged["scene_summary"],
                signals=signals,
                snapshot=snap,
                now_epoch=now_ts,
            )

        return self.graph.build_attention_frame(
            query=safe_message,
            scene_summary=merged["scene_summary"],
            snapshot=snap,
            write_lease_active=write_lease_active,
            now_epoch=now_ts,
        )

    def run_executive_turn(
        self,
        user_message: str,
        *,
        attention_frame: Optional[Dict[str, Any]] = None,
        enable_thinking: bool = False,
        enable_sandbox_tools: Optional[bool] = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """PHASE_EXECUTIVE: Executive 26B-A4B consumes AttentionFrame + bounded bwrap/LAN/Web tool loop."""
        safe_message = scrub_potential_secrets(user_message)
        frame = attention_frame or self.curate_pre_turn_frame(safe_message)
        tools_active = self.cfg.sandbox_tools_enabled if enable_sandbox_tools is None else bool(enable_sandbox_tools)

        system_context = (
            "You are GemmaOS (26B-A4B Executive ML & Code Architect). "
            "Operate strictly within the cooperative AttentionFrame below. "
            "Comprehend, diagnose, and architect accurately; respect mode and enforced_rules.\n\n"
            f"ATTENTION_FRAME_JSON:\n{json.dumps(frame, indent=2)}"
            + (_EXECUTIVE_TOOLS_PROMPT if tools_active else "")
        )
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_context},
            {"role": "user", "content": safe_message},
        ]

        tool_trace: List[Dict[str, Any]] = []
        max_steps = self.cfg.sandbox_max_tool_steps if tools_active else 0
        resp: Dict[str, Any] = {}
        content_str = ""
        reasoning_str = ""

        for step_idx in range(max_steps + 1):
            with self.arbiter.acquire_gpu_phase("PHASE_EXECUTIVE"):
                resp = self._post_chat_completion(
                    host=self.cfg.executive_host,
                    port=self.cfg.executive_port,
                    messages=messages,
                    enable_thinking=enable_thinking,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_sec=self.cfg.http_request_timeout_seconds,
                )
            choice_msg = resp["choices"][0]["message"]
            content_str = str(choice_msg.get("content") or "").strip()
            reasoning_str = str(choice_msg.get("reasoning_content") or "").strip()

            parsed_call = extract_executive_tool_call(content_str) if (tools_active and step_idx < max_steps) else None
            if parsed_call is None:
                break

            # Execute bwrap / repo / LAN / Internet tool OUTSIDE GPU lock so telemetry & Steward never block
            tool_name = parsed_call["tool"]
            tool_args = parsed_call["args"]
            tool_res = self.tool_harness.execute_tool(tool_name, tool_args)
            tool_trace.append(
                {
                    "step": step_idx + 1,
                    "tool": tool_name,
                    "args": tool_args,
                    "ok": bool(tool_res.get("ok")),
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
            content_str = f"[Thinking trace reached token budget before final answer]\n{reasoning_str[-800:]}"
        return {
            "frame_id": frame["frame_id"],
            "content": content_str,
            "reasoning_content": reasoning_str,
            "tool_calls": tool_trace,
            "timings": resp.get("timings", {}),
        }
