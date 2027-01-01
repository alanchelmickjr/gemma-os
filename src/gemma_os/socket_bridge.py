"""Unified UNIX Domain Socket Daemon & Transparent Resilient Client for GemmaOS.

Allows multiple local frontends (MCP stdio server spawned by Antigravity/Gemini,
interactive CLI sessions, and background scripts) to share a single stateful
authority over a 0600 UNIX socket on the verified SSD, with transparent
zero-daemon fallback via SQLite WAL + flock GPU arbitration when offline.
"""

import dataclasses
import errno
import json
import os
import re
import select
import socket
import socketserver
import threading
import time
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional

from . import agent_cards, agent_pen
from .config import GemmaOSConfig
from .unix_paths import _short_unix_socket_addr
from .coordinator import CooperativeCoordinator, SingleBusGpuArbiter, StreamAbortedByClientError
from .flight_recorder import analyze_recent_telemetry
from .frontier_subagent import ExecFn, FrontierSubagentRunner
from .gates import StorageBoundaryGate, SubagentWorkOrder, WriteLease
from .lora_hotswap import T3LoraHotSwapManager
from .mcp_client import OutboundMcpClientHub
from .memory_graph import SalienceMemoryGraph
from .pulse_engine import AutonomousPulseEngine
from .salience import SalienceSignals
from .sandbox import HerdrOrchestrationBridge
from .vault import EncryptedVault


def _probe_http_health(host: str, port: int, timeout_sec: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=timeout_sec) as r:
            return r.status == 200
    except Exception:
        return False


class GemmaOSService:
    """Core RPC handler shared by UnixSocketDaemon and zero-daemon fallback."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        graph: Optional[SalienceMemoryGraph] = None,
        subagent_exec_fn: Optional[ExecFn] = None,
    ) -> None:
        self.cfg = cfg
        self._owns_graph = graph is None
        self.graph = graph or SalienceMemoryGraph(cfg)
        self.vault = EncryptedVault(cfg)
        self.arbiter = SingleBusGpuArbiter(cfg)
        self.lora_manager = T3LoraHotSwapManager(cfg)
        self.mcp_client = OutboundMcpClientHub(cfg, vault=self.vault)
        self.coordinator = CooperativeCoordinator(
            cfg,
            self.graph,
            arbiter=self.arbiter,
            mcp_client=self.mcp_client,
        )
        self.pulse = AutonomousPulseEngine(cfg, self.graph, self.coordinator)
        self.subagent_runner = FrontierSubagentRunner(
            cfg, self.graph, exec_fn=subagent_exec_fn
        )
        self._closed = threading.Event()
        self._lock = threading.RLock()
        self._active_relay_watchers = 0
        self._active_watcher_labels: Dict[str, str] = {}
        self._herdr_live_cache_ts = 0.0
        self._herdr_live_cache: List[str] = []
        self._herdr_tabs_cache: List[Dict[str, Any]] = []
        self._herdr_refresh_inflight = False
        self._deferred_close_requested = False
        self.coordinator.tool_harness.async_completion_hook = self._on_gemma_async_red_phone_dispatched

        self.coordinator.tool_harness.herdr_bridge.delivery_allowed = self._delivery_allowed

    def _delivery_allowed(self, caller, target, wire_msg=""):
        if self._closed.is_set():
            return False
        if caller != "GEMMA-PULSE":
            return True
        ctrl = self.pulse.get_controls()
        if not ctrl["armed"] or ctrl["paused"]:
            return False
        if "[GEMMA-PULSE RECURRING MAIL LOOP]" in str(wire_msg or ""):
            loops = {lp["loop_id"]: lp for lp in self.pulse.list_recurring_loops()}
            if not loops.get("LOOP-MAIL-HOURLY", {}).get("enabled", False):
                return False
        elif "[RECURRING LOOP " in str(wire_msg or ""):
            m_lid = re.search(r"\[RECURRING LOOP ([A-Z0-9_-]+):", str(wire_msg or ""))
            if m_lid:
                loops = {lp["loop_id"]: lp for lp in self.pulse.list_recurring_loops()}
                if not loops.get(m_lid.group(1), {}).get("enabled", False):
                    return False
        if target.startswith("skill:"):
            try:
                agent_pen.route(ctrl, target[6:])
                return True
            except (ValueError, PermissionError):
                return False
        return ctrl.get(target + "_enabled", False)

    def _restore_delivery(self, row, pane, cid):
        if row["caller"] == "GEMMA-PULSE":
            # An uncertain send is insufficient proof to move the poll watermark.
            if row["state"] == "QUEUED":
                self.pulse.write_dispatch_cursor(pane, cid)
                self.coordinator.tool_harness.herdr_bridge.journal.finish(cid, "CLOSED")
            return
        self._spawn_agent_reply_stream_watcher(
            pane_id=pane, target=row["target"], call_id=cid,
            clean_msg=row["wire_message"].partition("] ")[2], dispatch_epoch=row["updated"],
            process_with_gemma=row["caller"] == "GEMMA-PRIME")

    def _refresh_herdr_cache_once(self) -> None:
        hb_tel = self.coordinator.tool_harness.herdr_bridge
        try:
            if not hb_tel.is_available():
                with self._lock:
                    self._herdr_tabs_cache = []
                    self._herdr_live_cache = []
                return
            hst = hb_tel.get_status()
            busy_ag: List[str] = []
            live_tabs: List[Dict[str, Any]] = []
            for ag in (hst.get("agents") or []):
                st_a = str(ag.get("agent_status") or "unknown").lower()
                raw_lbl = str(ag.get("tab_label") or ag.get("agent") or "agent").strip()
                slug = re.sub(r"[^a-z0-9_-]+", "_", raw_lbl.lower()).strip("_-")
                is_perm = bool(ag.get("permitted_for_gemma"))
                pid_a = str(ag.get("pane_id") or "")
                live_tabs.append(
                    {
                        "label": raw_lbl,
                        "slash": slug if (is_perm and re.match(r"^[a-z0-9][a-z0-9_-]{0,31}$", slug)) else "",
                        "pane_id": pid_a,
                        "tab_id": str(ag.get("tab_id") or ""),
                        "agent": str(ag.get("agent") or ""),
                        "status": st_a,
                        "gemma_permitted": is_perm,
                    }
                )
                if st_a in ("working", "blocked") and raw_lbl:
                    busy_ag.append(f"{raw_lbl.upper()} ({pid_a}): {st_a.upper()}")
            with self._lock:
                self._herdr_live_cache = busy_ag
                self._herdr_tabs_cache = live_tabs
        except (OSError, ValueError, RuntimeError):
            with self._lock:
                self._herdr_live_cache = []
                self._herdr_tabs_cache = []
        finally:
            with self._lock:
                self._herdr_refresh_inflight = False

    def _pulse_status(self):
        pst = self.pulse.get_status()
        with self._lock:
            tabs = list(self._herdr_tabs_cache)
        pst["herdr_tabs"] = tabs
        agents = [dict(tab_label=t["label"], agent=t["agent"], pane_id=t["pane_id"],
                       agent_status=t["status"], permitted_for_gemma=t["gemma_permitted"]) for t in tabs]
        pst["agent_pen"] = agent_pen.roster(pst["controls"], agents)
        home = self.coordinator.tool_harness.herdr_bridge.host_home_dir
        checks = agent_cards.inspect_claude_hooks(home) if any(t["agent"] == "claude" for t in tabs) else []
        pst["agent_cards"] = agent_cards.cards(pst["controls"], tabs, pst["agent_pen"], checks)
        return pst

    def _trigger_herdr_cache_refresh(self, *, sync: bool = False) -> None:
        if self._closed.is_set():
            return
        hb_tel = self.coordinator.tool_harness.herdr_bridge
        if sync:
            with self._lock:
                self._herdr_live_cache_ts = time.monotonic()
            self._refresh_herdr_cache_once()
            return
        with self._lock:
            if self._herdr_refresh_inflight:
                return
            self._herdr_refresh_inflight = True
            self._herdr_live_cache_ts = time.monotonic()
        threading.Thread(target=self._refresh_herdr_cache_once, name="gemma-herdr-telemetry", daemon=True).start()

    def _on_gemma_async_red_phone_dispatched(
        self,
        pane_id: str,
        target: str,
        call_id: str,
        clean_msg: str,
        dispatch_epoch: float,
    ) -> None:
        self._spawn_agent_reply_stream_watcher(
            pane_id=pane_id,
            target=target,
            call_id=call_id,
            clean_msg=clean_msg,
            dispatch_epoch=dispatch_epoch,
            process_with_gemma=True,
        )

    def close(self, *, defer_if_watchers_active: bool = False) -> None:
        with self._lock:
            if defer_if_watchers_active and self._active_relay_watchers > 0:
                self._deferred_close_requested = True
                return
            self._deferred_close_requested = False
        self._closed.set()
        self.coordinator.tool_harness.herdr_bridge.shutdown_spool.set()
        self.coordinator.shutdown()
        if self._owns_graph:
            self.graph.close()

    @staticmethod
    def _extract_agent_reply_after_call_id(raw_pane_text: str, call_id: str, clean_msg: str) -> str:
        """Extracts only the newly rendered agent response after `[RED PHONE <call_id> FROM ...]`."""
        return HerdrOrchestrationBridge.extract_clean_agent_reply_after_call_id(
            raw_pane_text, call_id, clean_msg
        )

    def _spawn_agent_reply_stream_watcher(
        self,
        *,
        pane_id: str,
        target: str,
        call_id: str,
        clean_msg: str,
        dispatch_epoch: float,
        process_with_gemma: bool = False,
    ) -> None:
        """Waits on Herdr `agent wait` event trigger and streams (and optionally Gemma-processes) the reply."""
        hb = self.coordinator.tool_harness.herdr_bridge
        with self._lock:
            if self._closed.is_set():
                return
            self._active_relay_watchers += 1
            self._active_watcher_labels[call_id] = f"{target.upper()} ({pane_id}) • {call_id}"

        def _watch() -> None:
            watcher_deadline = time.monotonic() + 900.0
            try:
                # Brief settle so Herdr transitions pane from idle -> working after prompt injection
                if not hb._allow_regular_file_socket_for_tests:
                    if self._closed.wait(timeout=0.9):
                        return
                while not self._closed.is_set() and time.monotonic() < watcher_deadline:
                    rc_w, out_w, err_w = hb._run_herdr(
                        ["agent", "wait", pane_id, "--until", "idle", "--until", "done", "--timeout", "8000"],
                        timeout_sec=11.0,
                    )
                    timed_out_slice = False
                    if rc_w != 0:
                        detail = (out_w + err_w).lower()
                        if any(s in detail for s in ("timeout", "timed out")):
                            timed_out_slice = True
                        else:
                            return
                    if self._closed.is_set():
                        return
                    try:
                        recent_turns = self.graph.list_dialogue_turns(limit=50)
                        already = any(
                            float(t.get("created_at_epoch") or 0.0) >= dispatch_epoch
                            and str(t.get("channel") or "").upper() in ("RED_PHONE", "AGY_TO_GEMMA")
                            and call_id in (str(t.get("user_text") or "") + "\n" + str(t.get("reply_text") or ""))
                            for t in recent_turns
                        )
                        if already:
                            hb.journal.finish(call_id, "CLOSED")
                            return
                        if timed_out_slice:
                            # If an agent (like `agy`) finished rendering its reply and returned to its `>` prompt
                            # while keeping a background `/tasks` job alive (`agent_status == "working"`), check
                            # whether the post-reply prompt divider is already visible; otherwise keep waiting!
                            if str(target).strip().lower() != "agy":
                                continue
                            vis_snap = hb.read_output(pane_id, lines=95, source="visible")
                            vis_raw = str(vis_snap.get("output") or "")
                            if "task(s) · /tasks" not in vis_raw and "\n> " not in vis_raw:
                                continue
                            reply_txt = self._extract_agent_reply_after_call_id(vis_raw, call_id, clean_msg)
                        else:
                            snap = hb.read_output(pane_id, lines=160, source="recent-unwrapped")
                            reply_txt = self._extract_agent_reply_after_call_id(
                                str(snap.get("output") or ""), call_id, clean_msg,
                            )
                        if self._closed.is_set():
                            return
                        if not reply_txt:
                            # Cleanup any temporary spilled Claude prompt file only once replied or expired;
                            # while empty, an idle notification can belong to the preceding task.
                            if self._closed.wait(1.0):
                                return
                            continue

                        cl_tmp = os.path.join(self.cfg.tmp_dir, f"claude_hotline_{call_id}.md")
                        if os.path.isfile(cl_tmp):
                            try:
                                os.unlink(cl_tmp)
                            except OSError:
                                pass

                        if str(target).strip().lower() == "skill:communication":
                            try:
                                self.pulse.ingest_inbox_directory()
                            except Exception:
                                pass

                        gemma_processed_reply = ""
                        eff_channel = "AGY_TO_GEMMA"
                        exec_turn_meta: Dict[str, Any] = {}
                        if process_with_gemma and not self._closed.is_set():
                            synth_prompt = (
                                f"[ASYNC COMPLETION EVENT {call_id} FROM {target.upper()}@HERDR]\n"
                                f"Your original request ({call_id}): {clean_msg[:480]}\n\n"
                                f"Completed {target.upper()} findings:\n{reply_txt}\n\n"
                                f"Process and synthesize {target.upper()}'s completed findings directly and concisely for Alan."
                            )
                            try:
                                exec_turn_meta = self.coordinator.run_executive_turn(
                                    synth_prompt,
                                    enable_thinking=False,
                                    enable_sandbox_tools=False,
                                    channel="RED_PHONE",
                                    persist_to_stream=False,
                                    async_steward_digest=False,
                                    max_tokens=900,
                                    should_abort=self._closed.is_set,
                                )
                                gemma_processed_reply = str(exec_turn_meta.get("content") or "").strip()
                                if gemma_processed_reply:
                                    eff_channel = "RED_PHONE"
                            except Exception:
                                gemma_processed_reply = ""

                        if self._closed.is_set():
                            return
                        hb.record_red_phone_event(
                            call_id=call_id,
                            direction="HERDR_TO_GEMMA",
                            caller=f"{target.upper()}@HERDR",
                            callee="GEMMA-PRIME",
                            message=reply_txt,
                            reply=gemma_processed_reply,
                            status="ASYNC_COMPLETION_PROCESSED" if gemma_processed_reply else "ASYNC_COMPLETION_RECEIVED",
                        )
                        rec = self.graph.append_dialogue_turn(
                            user_text=f"[{target.upper()}@HERDR REPLY -> {call_id}]\n{reply_txt}",
                            reply_text=gemma_processed_reply,
                            channel=eff_channel,
                            frame_id=exec_turn_meta.get("frame_id"),
                            prompt_tokens=int(exec_turn_meta.get("prompt_tokens", 0)),
                            completion_tokens=int(exec_turn_meta.get("completion_tokens", 0)),
                            elapsed_ms=float(exec_turn_meta.get("elapsed_ms", 0.0)),
                            tokens_per_sec=float(exec_turn_meta.get("tokens_per_sec", 0.0)),
                            salience_score=0.72 if gemma_processed_reply else 0.45,
                            pinned_high_value=False,
                            pipeline_timings=exec_turn_meta.get("pipeline_timings") if isinstance(exec_turn_meta.get("pipeline_timings"), dict) else None,
                        )
                        self.coordinator.ram_context.record_turn(rec, append_only_async=True)
                        hb.journal.finish(call_id, "CLOSED")
                        if gemma_processed_reply and self.cfg.steward_postturn_digest_enabled:
                            self.coordinator.digest_completed_turn_async(rec)
                        return
                    except Exception:
                        return
            finally:
                should_finalize_close = False
                with self._lock:
                    self._active_watcher_labels.pop(call_id, None)
                    self._active_relay_watchers = max(0, self._active_relay_watchers - 1)
                    if self._active_relay_watchers == 0 and self._deferred_close_requested:
                        self._deferred_close_requested = False
                        should_finalize_close = True
                if should_finalize_close:
                    self.close()

        threading.Thread(
            target=_watch,
            name=f"gemma-relay-watch-{call_id}",
            daemon=True,
        ).start()

    def handle(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        if method == "orchestrator_diagnostics":
            diag = self.coordinator.get_diagnostics_snapshot()
            orch_state_path = os.path.join(self.cfg.data_dir, "orchestrator_state.json")
            voice_state_path = os.path.join(self.cfg.data_dir, "voice_state.json")
            for key_name, fpath in (("orchestrator_state", orch_state_path), ("voice_state", voice_state_path)):
                if os.path.isfile(fpath):
                    try:
                        with open(fpath, "r", encoding="utf-8") as fh:
                            diag[key_name] = json.load(fh)
                    except (OSError, ValueError):
                        diag[key_name] = None
                else:
                    diag[key_name] = None
            diag["steward_online"] = _probe_http_health(self.cfg.steward_host, self.cfg.steward_port)
            diag["executive_online"] = _probe_http_health(self.cfg.executive_host, self.cfg.executive_port)
            diag["red_phone_online"] = self.coordinator.tool_harness.herdr_bridge.is_available()
            diag["flight_recorder"] = analyze_recent_telemetry(
                self.cfg,
                window_seconds=float(p.get("window_seconds", 600.0)),
                tail_events=int(p.get("tail_events", 35)),
            )
            if bool(p.get("include_attention_audit", False)):
                diag["attention_fidelity"] = self.coordinator.audit_attention_fidelity(
                    query=p.get("query")
                )
            return diag

        if method == "attention_audit":
            return self.coordinator.audit_attention_fidelity(query=p.get("query"))

        if method == "pulse_status":
            if time.monotonic() - self._herdr_live_cache_ts > 2.0:
                self._trigger_herdr_cache_refresh()
            return self._pulse_status()

        if method == "operator_herdr_preview":
            hb_op = self.coordinator.tool_harness.herdr_bridge
            return hb_op.collect_operator_herdr_preview(lines_per_pane=int(p.get("lines", 16)))

        if method == "pulse_set_controls":
            ctrl_updated = self.pulse.update_controls(p)
            self._trigger_herdr_cache_refresh(sync=True)
            return {"ok": True, "controls": ctrl_updated, "pulse": self._pulse_status()}

        if method == "pulse_touch_operator":
            self.pulse.touch_operator_activity(hold_seconds=float(p.get("hold_seconds", 8.0)))
            return {"ok": True}

        if method == "pulse_submit_intake":
            created = self.pulse.enqueue_raw_packet(
                raw_text=str(p.get("raw_text") or ""),
                source_kind=str(p.get("source_kind") or "RESUME"),
                sender=str(p.get("sender") or ""),
                subject=str(p.get("subject") or ""),
                filename=str(p.get("filename") or "manual_drop.txt"),
                candidate_name=str(p.get("candidate_name") or ""),
            )
            return {"ok": True, "created": created, "pulse": self.pulse.get_status()}

        if method == "pulse_ingest_inbox":
            manual_ov = bool(p.get("manual_override", False))
            if bool(p.get("triage", False)) or bool(p.get("evaluate", False)) or p.get("items"):
                return self.pulse.ingest_and_triage_now(
                    inline_items=list(p.get("items") or []),
                    run_triage=True if "triage" not in p else bool(p.get("triage")),
                    run_evaluate=True if "evaluate" not in p else bool(p.get("evaluate")),
                    max_items=int(p.get("max_items", 3)),
                    manual_override=manual_ov,
                    should_abort=should_abort,
                )
            return self.pulse.ingest_inbox_directory(manual_override=manual_ov)

        if method == "pulse_ingest_and_triage":
            return self.pulse.ingest_and_triage_now(
                inline_items=list(p.get("items") or []),
                run_triage=True if "triage" not in p else bool(p.get("triage")),
                run_evaluate=True if "evaluate" not in p else bool(p.get("evaluate")),
                max_items=int(p.get("max_items", 3)),
                manual_override=bool(p.get("manual_override", False)),
                should_abort=should_abort,
            )

        if method == "pulse_triage_next":
            return self.pulse.triage_next_item(should_abort=should_abort)

        if method == "pulse_evaluate_next":
            return self.pulse.evaluate_next_item(should_abort=should_abort)

        if method == "pulse_poll_mail":
            return self.pulse.poll_mail_via_codex(force=bool(p.get("force", False)))

        if method == "pulse_fire_due_loops":
            return self.pulse.fire_due_recurring_loops(
                force_mail=bool(p.get("force_mail", False)),
                should_abort=should_abort,
            )

        if method == "pulse_recurring_loops":
            act_l = str(p.get("action") or "list").strip().lower()
            if act_l == "list":
                return {"ok": True, "recurring_loops": self.pulse.list_recurring_loops(), "pulse": self.pulse.get_status()}
            if act_l == "upsert":
                lp = self.pulse.upsert_recurring_loop(
                    loop_id=p.get("loop_id"),
                    title=str(p.get("title") or ""),
                    directive=str(p.get("directive") or ""),
                    target_agent=str(p.get("target_agent") or "codex"),
                    kind=str(p.get("kind") or "AGENT_RED_PHONE"),
                    interval_sec=int(p.get("interval_sec", 3600)),
                    enabled=True if "enabled" not in p else bool(p.get("enabled")),
                    created_by=str(p.get("created_by") or "GEMMA-PRIME"),
                )
                return {"ok": True, "recurring_loop": lp, "pulse": self.pulse.get_status()}
            if act_l == "toggle":
                en_opt = None if "enabled" not in p or p["enabled"] is None else bool(p["enabled"])
                lp = self.pulse.toggle_recurring_loop(str(p.get("loop_id") or "LOOP-MAIL-HOURLY"), enabled=en_opt)
                return {"ok": True, "recurring_loop": lp, "pulse": self.pulse.get_status()}
            if act_l == "run":
                res_r = self.pulse.fire_recurring_loop(
                    str(p.get("loop_id") or "LOOP-MAIL-HOURLY"),
                    force=True,
                    should_abort=should_abort,
                )
                res_r["pulse"] = self.pulse.get_status()
                return res_r
            raise ValueError(f"Unknown pulse_recurring_loops action '{act_l}'")

        if method == "herdr_heal":
            return self.coordinator.tool_harness.herdr_bridge.heal_server(
                timeout_sec=float(p.get("timeout_sec", 6.0))
            )

        if method == "pulse_pace_open_loops":
            return self.pulse.pace_open_loops(should_abort)

        if method == "pulse_review_draft":
            res_d = self.pulse.review_draft(
                str(p["draft_id"]),
                decision=str(p.get("decision") or "APPROVE"),
                notes=str(p.get("notes") or ""),
            )
            res_d["pulse"] = self.pulse.get_status()
            return res_d

        if method == "relay_operator_to_agent":
            target_ag = str(p.get("target") or "agy").strip().lower()
            if not re.match(r"^[a-z0-9][a-z0-9_-]{0,31}$", target_ag):
                raise ValueError(
                    f"Unsupported Herdr relay target '{target_ag}' (expected permitted Herdr tab name like 'agy', 'codex', 'claude', 'claude_2')"
                )
            clean_msg = str(p.get("message") or "").strip()
            if not clean_msg:
                raise ValueError("'message' is required for relay_operator_to_agent")
            hb = self.coordinator.tool_harness.herdr_bridge
            dispatch_ep = time.time()

            def _on_delivered(deliv_pane: str, deliv_cid: str) -> None:
                self._spawn_agent_reply_stream_watcher(
                    pane_id=deliv_pane,
                    target=target_ag,
                    call_id=deliv_cid,
                    clean_msg=watch_relay_box["txt"],
                    dispatch_epoch=dispatch_ep,
                )

            watch_relay_box = {"txt": clean_msg}
            rp_res = hb.call_red_phone(
                clean_msg,
                target=target_ag,
                caller_label="ALAN VIA GEMMA-PRIME",
                wait_for_reply=False,
                on_delivered_cb=_on_delivered,
            )
            watch_relay_box["txt"] = str(rp_res.get("echoed_clean_msg") or clean_msg)
            call_id = str(rp_res.get("call_id") or "RED_PHONE")
            tgt_up = target_ag.upper()
            delivery_note = str(rp_res.get("note") or rp_res.get("error") or (
                f"{tgt_up}@HERDR: {rp_res.get('delivery') or 'UNKNOWN'} ({call_id})"
            ))
            turn_rec = self.graph.append_dialogue_turn(
                user_text=f"[ALAN VIA GEMMA -> {tgt_up} • {call_id}] {clean_msg}",
                reply_text=delivery_note,
                channel="GEMMA_TO_AGY",
                now_epoch=dispatch_ep,
            )
            self.coordinator.ram_context.record_turn(turn_rec, append_only_async=True)
            return {
                "ok": bool(rp_res.get("ok")),
                "is_agent_relay": True,
                "turn_id": int(turn_rec["turn_id"]),
                "created_at_epoch": dispatch_ep,
                "call_id": call_id,
                "target": target_ag,
                "pane_id": rp_res.get("pane_id"),
                "delivery": rp_res.get("delivery"),
                "queued": bool(rp_res.get("queued")),
                "answered": bool(rp_res.get("answered")),
                "clean_message": clean_msg,
                "reply": delivery_note,
            }

        if method == "red_phone_to_gemma":
            caller = str(p.get("caller") or "AGY@HERDR").strip()
            msg = str(p.get("message") or p.get("question") or "").strip()
            if not msg:
                raise ValueError("'message' is required for red_phone_to_gemma")
            hb = self.coordinator.tool_harness.herdr_bridge
            call_id = hb.next_call_id()
            wire_in = f"[RED PHONE {call_id} FROM {caller}] {msg}"
            turn_res = self.coordinator.run_executive_turn(
                wire_in,
                enable_thinking=bool(p.get("enable_thinking", False)),
                enable_sandbox_tools=False,
                channel="RED_PHONE",
                persist_to_stream=bool(p.get("persist_to_stream", True)),
                async_steward_digest=bool(p.get("async_steward_digest", True)),
                max_tokens=int(p.get("max_tokens", 1024)),
                on_text_chunk=on_stream_chunk,
                should_abort=should_abort,
            )
            reply_txt = str(turn_res.get("content") or "").strip()
            hb.record_red_phone_event(
                call_id=call_id,
                direction="HERDR_TO_GEMMA",
                caller=caller,
                callee="GEMMA-PRIME",
                message=msg,
                reply=reply_txt,
                status="ANSWERED",
                meta={"turn_id": turn_res.get("turn_id"), "frame_id": turn_res.get("frame_id")},
            )
            return {
                "ok": True,
                "call_id": call_id,
                "answered": True,
                "caller": caller,
                "callee": "GEMMA-PRIME",
                "turn_id": turn_res.get("turn_id"),
                "frame_id": turn_res.get("frame_id"),
                "reply": reply_txt,
                "tool_calls": turn_res.get("tool_calls") or [],
                "elapsed_ms": turn_res.get("elapsed_ms"),
                "kv_hit_ratio": turn_res.get("kv_hit_ratio"),
            }

        if method == "status":
            snap = self.graph.sensor.capture(
                repo_root=p.get("repo_root") or os.path.join(self.cfg.storage_root, "gemma-os")
            )
            board = self.coordinator.spine.get_board_snapshot()
            return {
                "db_path": self.graph.db_path,
                "socket_path": self.cfg.socket_path,
                "mode": "ARCHITECT_READ_ONLY" if self.cfg.architect_read_only_default else "STANDARD",
                "steward_online": _probe_http_health(self.cfg.steward_host, self.cfg.steward_port),
                "executive_online": _probe_http_health(self.cfg.executive_host, self.cfg.executive_port),
                "active_rules": self.graph.list_active_rules(),
                "open_loops": self.graph.list_open_loops(),
                "vault_keys": self.vault.list_metadata(),
                "sandbox": {
                    "bwrap_available": os.path.isfile(self.cfg.bwrap_bin),
                    "tools_enabled": self.cfg.sandbox_tools_enabled,
                    "net_enabled": self.cfg.sandbox_net_enabled,
                    "workspace": self.cfg.sandbox_home_dir,
                    "tmp_dir": self.cfg.sandbox_tmp_dir,
                },
                "ram_context": self.coordinator.ram_context.get_status(),
                "job_spine": {
                    "project_count": len(board["projects"]),
                    "active_tasks": board["active_count"],
                    "done_tasks": board["done_count"],
                    "active_focus": board["active_focus"],
                },
                "proprioception": dataclasses.asdict(snap),
            }

        if method == "graph_telemetry":
            tel = self.graph.get_telemetry_summary()
            tel["ram_context"] = self.coordinator.ram_context.get_status()
            board = self.coordinator.spine.get_board_snapshot()
            tel["job_spine"] = {
                "project_count": len(board["projects"]),
                "active_tasks": board["active_count"],
                "done_tasks": board["done_count"],
                "counts_by_state": board["counts_by_state"],
            }
            diag_snap = self.coordinator.get_diagnostics_snapshot()
            with self._lock:
                watchers_list = list(self._active_watcher_labels.values())
            hb_tel = self.coordinator.tool_harness.herdr_bridge
            spool_info = hb_tel.get_spool_summary() if hasattr(hb_tel, "get_spool_summary") else {"queued_count": 0, "queued_call_ids": []}
            now_m = time.monotonic()
            if (now_m - self._herdr_live_cache_ts) >= 2.5:
                self._trigger_herdr_cache_refresh(sync=False)
            with self._lock:
                cached_busy = list(self._herdr_live_cache)
                cached_tabs = list(self._herdr_tabs_cache)
            tel["activity"] = {
                "executive_active": int(diag_snap.get("executive_active") or 0),
                "gpu_active_phase": str(diag_snap.get("gpu_active_phase") or ""),
                "steward_inflight": int(diag_snap.get("steward_digests_inflight") or 0),
                "active_tool": self.coordinator.tool_harness.get_active_tool_state(),
                "active_watchers": watchers_list,
                "queued_red_phone_count": int(spool_info.get("queued_count") or 0),
                "busy_herdr_agents": cached_busy,
                "herdr_tabs": cached_tabs,
            }
            return tel

        if method == "chat_history":
            turns = self.graph.list_dialogue_turns(
                limit=int(p.get("limit", 100)),
                pinned_only=bool(p.get("pinned_only", False)),
            )
            return {
                "turns": turns,
                "ram_context": self.coordinator.ram_context.get_status(),
            }

        if method == "chat_append_turn":
            rec = self.graph.append_dialogue_turn(
                user_text=str(p.get("user_text") or ""),
                reply_text=str(p.get("reply_text") or ""),
                channel=str(p.get("channel") or "TEXT"),
                frame_id=p.get("frame_id"),
                prompt_tokens=int(p.get("prompt_tokens", 0)),
                completion_tokens=int(p.get("completion_tokens", 0)),
                elapsed_ms=float(p.get("elapsed_ms", 0.0)),
                tokens_per_sec=float(p.get("tokens_per_sec", 0.0)),
                recalled_count=int(p.get("recalled_count", 0)),
                tool_count=int(p.get("tool_count", 0)),
                salience_score=float(p.get("salience_score", 0.25)),
                pinned_high_value=bool(p.get("pinned_high_value", False)),
                pipeline_timings=p.get("pipeline_timings") if isinstance(p.get("pipeline_timings"), dict) else None,
            )
            self.coordinator.ram_context.record_turn(rec)
            return rec

        if method == "chat_update_timings":
            tid = int(p.get("turn_id") or 0)
            pt = p.get("pipeline_timings")
            if tid > 0 and isinstance(pt, dict):
                self.graph.update_dialogue_turn_timings(tid, pt)
            return {"ok": tid > 0, "turn_id": tid}

        if method == "attention_frame":
            query = str(p.get("query") or p.get("user_message") or "")
            if not query.strip():
                raise ValueError("'query' is required for attention_frame")
            return self.coordinator.curate_pre_turn_frame(
                query,
                repo_root=p.get("repo_root"),
                last_exit_code=int(p.get("last_exit_code", 0)),
                active_symbols=p.get("active_symbols"),
                write_lease_active=bool(p.get("write_lease_active", False)),
                use_live_steward_if_up=p.get("use_live_steward_if_up"),
                read_only=bool(p.get("read_only", False)),
                skip_ingest=bool(p.get("skip_ingest", False)),
                defer_reinforcement=bool(p.get("defer_reinforcement", False)),
            )

        if method == "recall":
            query = str(p.get("query") or "")
            recalls = self.graph.recall(
                query,
                max_slots=int(p["max_slots"]) if "max_slots" in p else None,
            )
            return {"recalls": [dataclasses.asdict(r) for r in recalls]}

        if method == "store_memory":
            kind = str(p.get("kind", "EPISODE")).upper()
            summary = str(p.get("summary") or "")
            if not summary.strip():
                raise ValueError("'summary' cannot be empty")
            priority = str(p.get("priority", "EPISODIC_STANDARD")).upper()
            signals = SalienceSignals(
                prediction_error=float(p.get("prediction_error", 0.35)),
                consequence=float(p.get("consequence", 0.0)),
                user_correction=float(p.get("user_correction", 0.0)),
                commitment_loop=float(p.get("commitment_loop", 1.0 if kind == "OPEN_LOOP" else 0.0)),
                rule_touch=float(p.get("rule_touch", 0.0)),
            )
            raw_edges = p.get("edges") or []
            edges = [
                (str(e["relation"]), str(e["target_node_id"]), float(e.get("weight", 1.0)), e.get("rationale"))
                for e in raw_edges
            ]
            nid = self.graph.ingest_node(
                kind=kind,
                summary=summary,
                signals=signals,
                priority=priority,
                detail=dict(p.get("detail") or {}, origin="operator"),
                edges=edges,
                node_id=p.get("node_id"),
            )
            return {"node_id": nid, "kind": kind, "priority": priority}

        if method == "add_rule":
            rule_id = str(p["rule_id"])
            summary = str(p["summary"])
            nid = self.graph.add_rule(rule_id, summary)
            return {"rule_id": nid}

        if method == "supersede_belief":
            new_id = self.graph.supersede_node(
                old_node_id=str(p["old_node_id"]),
                new_summary=str(p["new_summary"]),
                rationale=str(p["rationale"]),
                kind=p.get("kind"),
            )
            return {"new_node_id": new_id, "superseded_node_id": str(p["old_node_id"])}

        if method == "explain_lineage":
            return {"lineage": self.graph.explain_belief_lineage(str(p["node_id"]))}

        if method == "close_loop":
            self.graph.close_open_loop(
                str(p["loop_id"]),
                resolution_summary=p.get("resolution_summary"),
            )
            return {"closed_loop_id": str(p["loop_id"])}

        if method == "consolidate":
            return self.graph.run_consolidation_cycle(
                export_jsonl=bool(p.get("export_jsonl", True))
            )

        if method == "consult_architect":
            question = str(p["question"])
            pre_frame = p.get("attention_frame")
            sb_opt = p.get("enable_sandbox_tools")
            return self.coordinator.run_executive_turn(
                question,
                attention_frame=pre_frame if isinstance(pre_frame, dict) else None,
                enable_thinking=bool(p.get("enable_thinking", False)),
                enable_sandbox_tools=bool(sb_opt) if sb_opt is not None else None,
                channel=str(p.get("channel", "TEXT")),
                persist_to_stream=bool(p.get("persist_to_stream", True)),
                async_steward_digest=bool(p.get("async_steward_digest", True)),
                max_tokens=int(p.get("max_tokens", 1024)),
                temperature=float(p.get("temperature", 0.2)),
                upstream_timings=p.get("upstream_timings") if isinstance(p.get("upstream_timings"), dict) else None,
                on_text_chunk=on_stream_chunk,
                should_abort=should_abort,
            )

        if method in (
            "red_phone",
            "red_phone_history",
            "sandbox_exec",
            "repo_read",
            "symbol_outline",
            "code_search",
            "git_inspect",
            "net_fetch",
            "web_search",
            "herdr_status",
            "herdr_read",
            "herdr_prompt",
            "project_list",
            "task_list",
            "steward_research",
            "task_create",
            "task_update",
            "work_order_assign",
            "work_order_list",
            "work_order_review",
            "rule_add",
            "loop_close",
            "memory_store",
            "consolidate_day",
            "speak_aloud",
            "mcp_list",
            "mcp_call",
        ):
            lease: Optional[WriteLease] = None
            if method == "sandbox_exec" and bool(p.get("write_granted", False)):
                repo_root = str(p.get("repo_root") or os.path.join(self.cfg.storage_root, "gemma-os"))
                lease = WriteLease(
                    lease_id=f"lease_{uuid.uuid4().hex[:8]}",
                    repo_root=repo_root,
                    allowed_paths=list(p.get("allowed_paths") or []),
                    forbidden_paths=list(p.get("forbidden_paths") or ["/tmp", ".env"]),
                    granted=True,
                )
            return self.coordinator.tool_harness.execute_tool(method, p, write_lease=lease)

        if method == "dashboard_reconcile":
            if p["action"] == "manual_brief":
                return self.pulse.scheduler.manual_brief(p["task_id"], p["work_order_id"])
            if p["action"] == "verify_task":
                return self.coordinator.spine.verify_task_on_head(p["task_id"], actor="OPERATOR")
            return self.coordinator.spine.reconcile_dispatch(
                p["task_id"], p["action"], call_id=p.get("call_id"), work_order_id=p.get("work_order_id"))

        if method in ("dashboard_task_create", "dashboard_task_update"):
            # Dedicated local dashboard route. Neither model tools nor MCP expose operator authority.
            args = {k: p[k] for k in ("title", "project_id", "parent_task_id", "depends_on", "priority",
                    "description", "state", "assignee", "acceptance_check", "decision_question") if k in p}
            if method == "dashboard_task_create":
                task = self.coordinator.spine.create_task(**args, operator=True, actor="OPERATOR")
            else:
                task = self.coordinator.spine.update_task(p["task_id"], **args, note=p.get("note"),
                                                          artifact_or_commit=p.get("artifact_or_commit"),
                                                          operator=True, actor="OPERATOR")
            return {"ok": True, "task": task}

        if method == "spine_board":
            if bool(p.get("rescan", False)):
                self.coordinator.spine.scan_workspace_repos()
            return self.coordinator.spine.get_board_snapshot(project_id=p.get("project_id"))

        if method == "work_order_claim":
            res_claim = self.coordinator.spine.claim_dispatched_order(
                str(p["work_order_id"]), p.get("claim_key"),
                note=p.get("note"),
                lease_ttl_sec=float(p.get("lease_ttl_sec", 1800.0)),
            )
            wo_c = res_claim.get("work_order") or {}
            try:
                self.graph.append_dialogue_turn(
                    user_text=(
                        f"[CLAIMED {wo_c.get('work_order_id', p['work_order_id'])} ({wo_c.get('task_id', '')})] "
                        f"{str(p.get('note') or wo_c.get('objective') or '')[:360]}"
                    ),
                    reply_text="",
                    channel="AGY_TO_GEMMA",
                )
            except Exception:
                pass
            return res_claim

        if method == "work_order_submit":
            res_sub = self.coordinator.spine.submit_work_order(
                str(p["work_order_id"]),
                summary=str(p["summary"]),
                commit_sha=p.get("commit_sha"),
                changed_paths=list(p.get("changed_paths") or []) if p.get("changed_paths") else None,
                lease_token=p.get("lease_token"),
                attempt_id=p.get("attempt_id"),
                actor=p.get("actor"),
            )
            wo_s = res_sub.get("work_order") or {}
            try:
                self.graph.append_dialogue_turn(
                    user_text=(
                        f"[SUBMITTED {wo_s.get('work_order_id', p['work_order_id'])} @ {wo_s.get('commit_sha') or 'HEAD'}] "
                        f"{str(p['summary'])[:420]}"
                    ),
                    reply_text="",
                    channel="AGY_TO_GEMMA",
                )
            except Exception:
                pass
            return res_sub

        if method == "project_upsert":
            return self.coordinator.spine.upsert_project(
                name=str(p["name"]),
                repo_path=str(p["repo_path"]),
                project_id=p.get("project_id"),
                default_branch=str(p.get("default_branch") or "main"),
                test_command=p.get("test_command"),
                status=str(p.get("status") or "ACTIVE"),
                summary=p.get("summary"),
            )

        if method == "task_claim_lease":
            return self.coordinator.spine.claim_task_lease(
                str(p["task_id"]),
                owner=str(p.get("owner") or "AGY@HERDR"),
                lease_ttl_sec=float(p.get("lease_ttl_sec", 1800.0)),
                work_order_id=None,
            )

        if method == "task_renew_lease":
            return self.coordinator.spine.renew_task_lease(
                str(p["task_id"]),
                owner=str(p["owner"]),
                lease_token=str(p["lease_token"]),
                lease_ttl_sec=float(p.get("lease_ttl_sec", 1800.0)),
            )

        if method == "project_link_memory":
            return self.coordinator.spine.link_memory_to_project(
                str(p["project_id"]),
                str(p["node_id"]),
                relation=str(p.get("relation", "GROUNDED_IN")),
            )

        if method == "mcp_client_register":
            return self.mcp_client.register_server(
                str(p["name"]),
                command=str(p["command"]),
                args=list(p.get("args") or []),
                env=dict(p.get("env") or {}),
                description=str(p.get("description") or ""),
            )

        if method == "dispatch_frontier_subagent":
            frame = self.graph.get_latest_attention_frame()
            frame_id = str(p.get("issued_by_frame_id") or (frame["frame_id"] if frame else ""))
            if not frame_id:
                built = self.coordinator.curate_pre_turn_frame(
                    str(p["objective"]), use_live_steward_if_up=False
                )
                frame_id = built["frame_id"]

            repo_root = str(p.get("repo_root") or os.path.join(self.cfg.storage_root, "gemma-os"))
            allowed_paths = list(p.get("allowed_paths") or [])
            write_granted = bool(p.get("write_granted", False))
            lease = WriteLease(
                lease_id=f"lease_{uuid.uuid4().hex[:8]}",
                repo_root=repo_root,
                allowed_paths=allowed_paths,
                forbidden_paths=list(p.get("forbidden_paths") or ["/tmp", ".env"]),
                granted=write_granted,
            )
            active_rules = [
                f"{r['rule_id']}: {r['summary']}" for r in self.graph.list_active_rules()
            ]
            order = SubagentWorkOrder(
                work_order_id=str(p.get("work_order_id") or f"wo_{uuid.uuid4().hex[:10]}"),
                issued_by_frame_id=frame_id,
                objective=str(p["objective"]),
                git_branch_required=str(p.get("git_branch_required", "feat/subagent-work")),
                repo_root=repo_root,
                write_lease=lease,
                enforced_rules=list(p.get("enforced_rules") or active_rules),
                required_commands=list(p.get("required_commands") or []),
            )
            return self.subagent_runner.dispatch(
                order,
                provider=p.get("provider"),
            )

        if method == "training_status":
            st = self.graph.plasticity.get_status()
            st["lora_hotswap"] = self.lora_manager.get_status()
            return st

        if method == "lora_status":
            return self.lora_manager.get_status()

        if method == "lora_activate":
            return self.lora_manager.activate_adapter(
                str(p["adapter_gguf"]),
                scale=float(p["scale"]) if "scale" in p and p["scale"] is not None else None,
                manifest_version=int(p["manifest_version"]) if p.get("manifest_version") is not None else None,
                slot_id=int(p.get("slot_id", 0)),
                apply_live=bool(p.get("apply_live", True)),
                arbiter=self.arbiter,
            )

        if method == "lora_rollback":
            return self.lora_manager.rollback(
                reason=str(p.get("reason") or "Operator requested T3 LoRA rollback"),
                apply_live=bool(p.get("apply_live", True)),
                arbiter=self.arbiter,
            )

        if method == "agent_train_feedback":
            with self.graph._lock:
                row = self.graph._conn.execute(
                    "SELECT detail_json FROM memory_nodes WHERE node_id=? AND status='ACTIVE' AND kind='CORRECTION'",
                    (p["positive_node_id"],)).fetchone()
                detail = json.loads(row[0]) if row else {}
                if not detail.get("operator_correction") or not detail.get("supersedes") or \
                        detail["supersedes"] != p.get("negative_node_id"):
                    return {"ok": False, "error": "Training requires an operator-confirmed correction pair"}
            method = "train_feedback"
        if method == "train_feedback":
            return self.graph.record_recall_feedback(
                query=str(p["query"]),
                positive_node_id=str(p["positive_node_id"]),
                negative_node_id=str(p["negative_node_id"]),
            )

        if method == "train_cuda_replay":
            epochs = int(p.get("epochs", 12))
            with self.arbiter.acquire_gpu_phase("PHASE_IDLE_CONSOLIDATION"):
                return self.graph.plasticity.run_cuda_replay_batch(
                    epochs=epochs,
                    force_cpu_fallback=bool(p.get("force_cpu_fallback", False)),
                )

        if method == "rollback_training":
            ok = self.graph.plasticity.rollback_parameters()
            return {"rolled_back": ok, "status": self.graph.plasticity.get_status()}

        if method == "vault_list":
            return {"vault_keys": self.vault.list_metadata()}

        if method == "vault_set":
            key_name = str(p["key_name"])
            secret_val = str(p["secret_value"])
            desc = str(p.get("description") or "")
            meta = self.vault.set_secret(key_name, secret_val, description=desc)
            ptr_id = self.graph.register_vault_pointer(key_name, desc)
            meta["pointer_node_id"] = ptr_id
            return meta

        if method == "vault_exec_sudo":
            argv = [str(x) for x in (p.get("argv") or [])]
            key_name = str(p.get("key_name") or "host_sudo_password")
            rc, out, err = self.vault.exec_sudo(argv, key_name=key_name)
            self.graph.ingest_node(
                kind="DECISION" if rc == 0 else "CORRECTION",
                summary=f"Privileged vault exec_sudo ({'OK' if rc == 0 else 'FAIL'}): {' '.join(argv)[:120]}",
                signals=SalienceSignals(consequence=0.85, rule_touch=0.6),
                priority="OPERATIONAL_HIGH" if rc != 0 else "EPISODIC_STANDARD",
            )
            return {"return_code": rc, "stdout": out.strip(), "stderr": err.strip()}

        raise ValueError(f"Unknown GemmaOS RPC method '{method}'")


class _ThreadedUnixStreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class UnixSocketDaemon:
    """Persistent 0600 UNIX domain socket daemon hosted on the verified SSD."""

    def __init__(self, cfg: GemmaOSConfig, service: Optional[GemmaOSService] = None) -> None:
        self.cfg = cfg
        self.storage_gate = StorageBoundaryGate(cfg)
        self.socket_path = os.path.abspath(cfg.socket_path)
        self.storage_gate.assert_allowed_storage_path(self.socket_path, purpose="bind UNIX socket")
        self.service = service or GemmaOSService(cfg)
        self._server: Optional[_ThreadedUnixStreamServer] = None

    def start_in_background(self) -> threading.Thread:
        self._prepare_socket_file()
        svc = self.service

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                raw_line = self.rfile.readline()
                if not raw_line:
                    return
                req_id = None
                w_lock = threading.Lock()
                client_gone = threading.Event()
                conn_sock = self.connection

                def _check_client_aborted() -> bool:
                    if client_gone.is_set():
                        return True
                    try:
                        readable, _, _ = select.select([conn_sock], [], [], 0.0)
                        if readable:
                            peek = conn_sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                            if peek == b"":
                                client_gone.set()
                                return True
                    except (BlockingIOError, InterruptedError):
                        return False
                    except OSError:
                        client_gone.set()
                        return True
                    return False

                try:
                    req = json.loads(raw_line.decode("utf-8"))
                    req_id = req.get("id")
                    want_stream = bool(req.get("stream", False))

                    def _emit_stream_chunk(chunk_text: str) -> None:
                        if not chunk_text:
                            return
                        if client_gone.is_set():
                            raise StreamAbortedByClientError("Client disconnected")
                        evt = {"id": req_id, "stream_chunk": chunk_text}
                        with w_lock:
                            try:
                                self.wfile.write((json.dumps(evt) + "\n").encode("utf-8"))
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError) as err:
                                client_gone.set()
                                raise StreamAbortedByClientError("Client closed stream") from err

                    # Always pass disconnect cancellation (`should_abort`) even on non-streaming RPCs
                    # so Rust `gemma-pulse` P0 socket shutdown aborts in-flight LLM/loop work in <25 ms!
                    result = svc.handle(
                        str(req["method"]),
                        req.get("params") or {},
                        on_stream_chunk=_emit_stream_chunk if want_stream else None,
                        should_abort=_check_client_aborted,
                    )
                    resp = {"id": req_id, "ok": True, "result": result}
                except Exception as exc:
                    resp = {
                        "id": req_id,
                        "ok": False,
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                if not client_gone.is_set():
                    with w_lock:
                        try:
                            self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass

        with _short_unix_socket_addr(self.socket_path) as bind_addr:
            self._server = _ThreadedUnixStreamServer(bind_addr, Handler)
        os.chmod(self.socket_path, 0o600)
        svc.pulse.scheduler.recover()
        svc.coordinator.tool_harness.herdr_bridge.resume_spool(svc._restore_delivery)
        t = threading.Thread(target=self._server.serve_forever, daemon=True)
        t.start()
        return t

    def serve_forever(self) -> None:
        self.start_in_background()
        assert self._server is not None
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def _prepare_socket_file(self) -> None:
        os.makedirs(os.path.dirname(self.socket_path), exist_ok=True)
        if os.path.exists(self.socket_path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.5)
                with _short_unix_socket_addr(self.socket_path) as conn_addr:
                    probe.connect(conn_addr)
                probe.close()
                raise RuntimeError(f"Another GemmaOS daemon is already listening on {self.socket_path}")
            except socket.error as err:
                probe.close()
                if err.errno in (errno.ECONNREFUSED, errno.ENOENT):
                    try:
                        os.unlink(self.socket_path)
                    except OSError:
                        pass
                else:
                    raise

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass
        self.service.close()


class BridgeClient:
    """Communicates over the UNIX socket when live, with seamless direct fallback."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        allow_direct_fallback: bool = True,
        subagent_exec_fn: Optional[ExecFn] = None,
    ) -> None:
        self.cfg = cfg
        self.allow_direct_fallback = allow_direct_fallback
        self.subagent_exec_fn = subagent_exec_fn

    def call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        req_id = f"rpc_{uuid.uuid4().hex[:8]}"
        if os.path.exists(self.cfg.socket_path):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            cancel_done = threading.Event()
            connected_and_sent = False
            try:
                timeout = self.cfg.socket_request_timeout_seconds
                if method in ("work_order_review", "pulse_pace_open_loops", "dashboard_reconcile"):
                    timeout = max(260, timeout)
                sock.settimeout(timeout)
                with _short_unix_socket_addr(self.cfg.socket_path) as conn_addr:
                    sock.connect(conn_addr)
                if cancel_event is not None:
                    def _watch_cancel() -> None:
                        while not cancel_done.is_set():
                            if cancel_event.is_set():
                                try:
                                    sock.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                                try:
                                    sock.close()
                                except OSError:
                                    pass
                                return
                            cancel_done.wait(timeout=0.03)

                    threading.Thread(target=_watch_cancel, daemon=True).start()

                req_obj: Dict[str, Any] = {"id": req_id, "method": method, "params": params or {}}
                if on_stream_chunk is not None:
                    req_obj["stream"] = True
                sock.sendall((json.dumps(req_obj) + "\n").encode("utf-8"))
                connected_and_sent = True
                with sock.makefile("rb") as rfile:
                    final_resp: Optional[Dict[str, Any]] = None
                    for raw_line in rfile:
                        if cancel_event is not None and cancel_event.is_set():
                            raise StreamAbortedByClientError("Cancelled by operator barge-in")
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        pkt = json.loads(line)
                        if "stream_chunk" in pkt:
                            if on_stream_chunk is not None and (cancel_event is None or not cancel_event.is_set()):
                                try:
                                    on_stream_chunk(str(pkt["stream_chunk"]))
                                except Exception:
                                    pass
                            continue
                        final_resp = pkt
                        break
                if cancel_event is not None and cancel_event.is_set():
                    raise StreamAbortedByClientError("Cancelled by operator barge-in")
                if final_resp is None:
                    raise socket.error("Empty response from GemmaOS UNIX socket")
                if not final_resp.get("ok"):
                    err = final_resp.get("error") or {}
                    raise RuntimeError(f"{err.get('type', 'RpcError')}: {err.get('message', 'Unknown error')}")
                result = dict(final_resp["result"])
                result["_transport"] = "unix_socket"
                return result
            except (socket.error, OSError):
                if cancel_event is not None and cancel_event.is_set():
                    raise StreamAbortedByClientError("Cancelled by operator barge-in")
                # Never re-run a request via direct fallback once the live daemon already received it!
                if connected_and_sent or not self.allow_direct_fallback:
                    raise
            finally:
                cancel_done.set()
                try:
                    sock.close()
                except OSError:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            raise StreamAbortedByClientError("Cancelled by operator barge-in")
        if not self.allow_direct_fallback:
            raise FileNotFoundError(f"UNIX socket not listening at {self.cfg.socket_path}")

        svc = GemmaOSService(self.cfg, subagent_exec_fn=self.subagent_exec_fn)
        try:
            res = dict(
                svc.handle(
                    method,
                    params,
                    on_stream_chunk=on_stream_chunk,
                    should_abort=(cancel_event.is_set if cancel_event is not None else None),
                )
            )
            res["_transport"] = "direct_sqlite_wal"
            return res
        finally:
            svc.close(defer_if_watchers_active=True)
