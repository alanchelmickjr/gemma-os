"""Interactive Conversational Session with Automatic Real-Time Correction Plasticity.

Implements Section 3 of docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md:
- Shared conversational engine for both terminal REPL (`gemma-os chat`) and
  Anker PowerConf full-duplex voice (`gemma-os voice`).
- Detects natural-language corrections ("no, don't do X, use Y instead") and
  fires real-time belief revision (`supersede_belief`) + `<5 ms` T1 contrastive
  metric training *before* generating the Executive response.
"""

import json
import re
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import GemmaOSConfig
from .coordinator import StreamAbortedByClientError, build_pipeline_waterfall
from .socket_bridge import BridgeClient
from .vault import scrub_potential_secrets

_CORRECTION_PREFIXES = (
    "no,",
    "no ",
    "wrong",
    "stop ",
    "don't ",
    "do not ",
    "never ",
    "actually,",
    "instead,",
    "fix that",
    "correction:",
)

ReplyFn = Callable[[str, Dict[str, Any]], str]


def is_conversational_correction(user_text: str) -> bool:
    stripped = user_text.strip().lower()
    if stripped.endswith("?"):
        return False
    if any(stripped.startswith(p) for p in _CORRECTION_PREFIXES):
        return True
    return " instead of " in stripped or " stop doing " in stripped


class ConversationalSession:
    """Stateful conversational loop coupled to GemmaOS's real-time salience graph."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        client: Optional[BridgeClient] = None,
        reply_fn: Optional[ReplyFn] = None,
        enable_thinking: bool = False,
        enable_sandbox_tools: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.client = client or BridgeClient(cfg)
        self.reply_fn = reply_fn
        self.enable_thinking = enable_thinking
        self.enable_sandbox_tools = (
            cfg.sandbox_tools_enabled if enable_sandbox_tools is None else bool(enable_sandbox_tools)
        )
        self.history: List[Tuple[str, str]] = []
        self.last_recalled_node_ids: List[str] = []
        self.last_recalled_nodes: List[Dict[str, Any]] = []
        self.last_frame: Optional[Dict[str, Any]] = None

    def relay_to_herdr_agent(self, target: str, message: str) -> Dict[str, Any]:
        """Relays an operator `/agy`, `/codex`, or `/claude` message through Gemma-Prime's purple hotline."""
        tgt = (target or "agy").strip().lower().lstrip("/")
        msg = (message or "").strip()
        if not msg:
            raise ValueError(f"Usage: /{tgt} <message for {tgt.upper()}@HERDR>")
        return self.client.call("relay_operator_to_agent", {"target": tgt, "message": msg})

    def handle_slash_command(self, raw_cmd: str) -> Tuple[bool, str]:
        """Handles operator /commands. Returns (should_exit, output_text)."""
        parts = raw_cmd.strip().split(maxsplit=2)
        cmd = parts[0].lower()

        if cmd in ("/quit", "/exit", "/q"):
            return True, "Closing GemmaOS chat session."

        _BUILTIN_CMDS = {
            "/quit", "/exit", "/q", "/status", "/train", "/vault", "/consolidate",
            "/rules", "/loops", "/think", "/sandbox", "/exec", "/web", "/rule",
            "/loop", "/close", "/frame", "/inbox", "/spine", "/help",
        }
        if cmd not in _BUILTIN_CMDS and re.match(r"^/[a-z0-9][a-z0-9_-]{0,31}$", cmd):
            tgt = cmd.lstrip("/")
            if len(parts) < 2:
                return False, f"Usage: /{tgt} <message> — sends your message via Gemma-Prime to {tgt.upper()}@HERDR"
            msg_body = raw_cmd.strip().split(maxsplit=1)[1]
            rel = self.relay_to_herdr_agent(tgt, msg_body)
            return False, str(rel.get("reply") or f"Relayed to {tgt} ({rel.get('call_id')})")

        if cmd == "/status":
            return False, json.dumps(self.client.call("status"), indent=2, sort_keys=True)

        if cmd == "/train":
            return False, json.dumps(self.client.call("training_status"), indent=2, sort_keys=True)

        if cmd == "/vault":
            vparts = raw_cmd.strip().split(maxsplit=4)
            if len(vparts) == 1 or vparts[1].lower() == "list":
                return False, json.dumps(self.client.call("vault_list"), indent=2, sort_keys=True)
            if vparts[1].lower() == "set" and len(vparts) >= 4:
                key_name = vparts[2]
                secret_val = vparts[3]
                desc = vparts[4] if len(vparts) >= 5 else ""
                res = self.client.call(
                    "vault_set",
                    {"key_name": key_name, "secret_value": secret_val, "description": desc},
                )
                return (
                    False,
                    f"Sealed '{res['key_name']}' in AES-256-GCM vault ({res['vault_mode_octal']}) -> {res['pointer_node_id']}",
                )
            return False, "Usage: /vault [list] | /vault set <key_name> <secret> [description]"

        if cmd == "/consolidate":
            consol = self.client.call("consolidate", {"export_jsonl": True})
            replay = self.client.call("train_cuda_replay", {"epochs": 12})
            return False, json.dumps({"consolidation": consol, "cuda_replay": replay}, indent=2)

        if cmd == "/rules":
            st = self.client.call("status")
            return False, json.dumps(st.get("active_rules", []), indent=2)

        if cmd == "/loops":
            st = self.client.call("status")
            return False, json.dumps(st.get("open_loops", []), indent=2)

        if cmd == "/think":
            arg = parts[1].lower() if len(parts) > 1 else "toggle"
            if arg in ("on", "true", "1"):
                self.enable_thinking = True
            elif arg in ("off", "false", "0"):
                self.enable_thinking = False
            else:
                self.enable_thinking = not self.enable_thinking
            return False, f"Executive native thinking mode: {'ON' if self.enable_thinking else 'OFF'}"

        if cmd == "/sandbox":
            arg = parts[1].lower() if len(parts) > 1 else "toggle"
            if arg in ("on", "true", "1"):
                self.enable_sandbox_tools = True
            elif arg in ("off", "false", "0"):
                self.enable_sandbox_tools = False
            else:
                self.enable_sandbox_tools = not self.enable_sandbox_tools
            return False, f"Bubblewrap Sandbox & LAN/Internet tools: {'ON' if self.enable_sandbox_tools else 'OFF'}"

        if cmd == "/exec" and len(parts) >= 2:
            shell_cmd = raw_cmd.strip().split(maxsplit=1)[1]
            res = self.client.call("sandbox_exec", {"command": shell_cmd})
            return False, json.dumps(res, indent=2, sort_keys=True)

        if cmd == "/web" and len(parts) >= 2:
            q = raw_cmd.strip().split(maxsplit=1)[1]
            res = self.client.call("web_search", {"query": q})
            return False, json.dumps(res, indent=2, sort_keys=True)

        if cmd == "/rule" and len(parts) == 3:
            res = self.client.call("add_rule", {"rule_id": parts[1], "summary": parts[2]})
            return False, f"Registered standing rule {res['rule_id']}."

        if cmd == "/loop" and len(parts) >= 2:
            summary = raw_cmd.strip().split(maxsplit=1)[1]
            res = self.client.call(
                "store_memory",
                {"kind": "OPEN_LOOP", "summary": summary, "commitment_loop": 1.0, "consequence": 0.7},
            )
            return False, f"Opened commitment loop {res['node_id']}."

        if cmd == "/close" and len(parts) >= 2:
            res_text = parts[2] if len(parts) == 3 else None
            self.client.call("close_loop", {"loop_id": parts[1], "resolution_summary": res_text})
            return False, f"Closed open loop {parts[1]}."

        if cmd == "/frame":
            focus = raw_cmd.strip().split(maxsplit=1)[1] if len(parts) >= 2 else "current scene"
            frame = self.client.call("attention_frame", {"query": focus})
            return False, json.dumps(frame, indent=2, sort_keys=True)

        if cmd == "/inbox":
            res = self.client.call("work_order_list", {"include_approved": False})
            return False, json.dumps(res, indent=2, sort_keys=True)

        if cmd == "/spine":
            board = self.client.call("spine_board", {"rescan": False})
            return False, json.dumps(
                {
                    "counts_by_state": board.get("counts_by_state"),
                    "active_focus": board.get("active_focus"),
                    "queued_for_agy": board.get("queued_for_agy"),
                    "pending_supervision": board.get("pending_supervision"),
                },
                indent=2,
                sort_keys=True,
            )

        return (
            False,
            "Commands: /agy <msg> | /codex <msg> | /claude <msg> | /status | /spine | /inbox | /frame [q] | "
            "/sandbox [on|off] | /exec <cmd> | /web <query> | /vault [list|set] | /rules | /rule <ID> <text> | "
            "/loops | /loop <text> | /close <ID> [why] | /think [on|off] | /train | /consolidate | /quit",
        )

    def process_turn(
        self,
        user_text: str,
        *,
        channel: str = "TEXT",
        upstream_timings: Optional[Dict[str, Any]] = None,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Processes one conversational turn with secret scrubbing, continuous RAM stream, and plasticity."""
        import time as _time

        raw_stripped = user_text.strip()
        if not raw_stripped:
            return {
                "reply": "",
                "trained_realtime": False,
                "secret_redacted": False,
                "tool_calls": [],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_ms": 0.0,
                "tokens_per_sec": 0.0,
            }

        turn_t0 = _time.monotonic()
        now_epoch = _time.time()
        cleaned = scrub_potential_secrets(raw_stripped)
        secret_redacted = cleaned != raw_stripped

        trained_realtime = False
        superseded_id: Optional[str] = None
        new_correction_id: Optional[str] = None
        executive_offline = False
        tool_calls: List[Dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        elapsed_ms = 0.0
        tokens_per_sec = 0.0
        turn_id = 0

        # Zero-flag real-time learning when operator corrects prior turn!
        # Never auto-retire CRITICAL_LOCKED memories, VAULT_REF pointers, RULES, or OPEN_LOOPS.
        t_plast0 = _time.monotonic()
        if is_conversational_correction(cleaned):
            mutable_old: Optional[str] = None
            candidates = []
            words = set(re.findall(r"[a-z0-9_]{4,}", cleaned.lower())) - {
                "never", "always", "instead", "that", "this", "with", "from", "have", "should", "wrong"}
            for item in self.last_recalled_nodes:
                cand_id = str(item.get("node_id") or "")
                cand_kind = str(item.get("kind") or "").upper()
                cand_prio = str(item.get("priority") or "").upper()
                if (
                    cand_id
                    and not cand_id.startswith("VAULT_REF:")
                    and cand_kind not in ("RULE", "PROCEDURAL", "OPEN_LOOP")
                    and cand_prio != "CRITICAL_LOCKED"
                ):
                    topic = set(re.findall(r"[a-z0-9_]{4,}", str(item.get("summary", "")).lower()))
                    if cand_id in cleaned or len(words & topic) >= 2:
                        candidates.append(cand_id)
            if len(candidates) == 1:
                mutable_old = candidates[0]

            if mutable_old is not None:
                try:
                    sup_res = self.client.call(
                        "supersede_belief",
                        {
                            "old_node_id": mutable_old,
                            "new_summary": cleaned,
                            "rationale": "Operator conversational correction superseding prior recalled belief.",
                        },
                    )
                    superseded_id = mutable_old
                    new_correction_id = sup_res["new_node_id"]
                    trained_realtime = True
                except Exception:
                    mutable_old = None

            if mutable_old is None:
                st_res = self.client.call(
                    "store_memory",
                    {
                        "kind": "CORRECTION",
                        "summary": cleaned,
                        "prediction_error": 0.85,
                        "consequence": 0.90,
                        "user_correction": 1.0,
                        "rule_touch": 0.70,
                    },
                )
                new_correction_id = st_res["node_id"]
                trained_realtime = True

        plasticity_ms = round((_time.monotonic() - t_plast0) * 1000.0, 2) if trained_realtime else 0.0

        # Build fresh pre-turn AttentionFrame (<3ms) reflecting any brand-new belief revision.
        # Defer recall reinforcement until _run_executive_turn_body packs & truncates recalls for TEXT/VOICE!
        t_frame0 = _time.monotonic()
        frame = self.client.call(
            "attention_frame",
            {"query": cleaned, "defer_reinforcement": self.reply_fn is None,
             "skip_ingest": bool(new_correction_id)},
        )
        if new_correction_id:
            frame["pre_ingested_node_id"] = new_correction_id
        session_frame_ms = round((_time.monotonic() - t_frame0) * 1000.0, 2)
        merged_upstream = dict(upstream_timings or {})
        merged_upstream["plasticity_ms"] = plasticity_ms
        merged_upstream["session_frame_ms"] = session_frame_ms
        pipeline_timings: Optional[Dict[str, Any]] = None
        self.last_frame = frame
        self.last_recalled_nodes = [
            dict(item) for item in frame.get("causal_recalls", []) if isinstance(item, dict)
        ]
        self.last_recalled_node_ids = [
            str(item["node_id"]) for item in self.last_recalled_nodes if "node_id" in item
        ]

        if self.reply_fn is not None:
            dialogue_lines: List[str] = []
            for prev_u, prev_a in self.history[-self.cfg.chat_history_max_turns :]:
                dialogue_lines.append(f"Operator: {prev_u}\nGemmaOS: {prev_a}")
            composed_prompt = (
                ("\n\n".join(dialogue_lines) + f"\n\nOperator: {cleaned}")
                if dialogue_lines
                else cleaned
            )
            reply_text = self.reply_fn(composed_prompt, frame)
            if on_stream_chunk is not None and reply_text.strip():
                on_stream_chunk(reply_text.strip())
            gen_ms = round(max(0.5, (_time.monotonic() - turn_t0) * 1000.0 - plasticity_ms - session_frame_ms), 1)
            elapsed_ms = round(max(1.0, (_time.monotonic() - turn_t0) * 1000.0), 1)
            completion_tokens = max(1, (len(reply_text) + 3) // 4)
            tokens_per_sec = round(completion_tokens * 1000.0 / elapsed_ms, 1)
            pipeline_timings = build_pipeline_waterfall(
                channel=channel,
                memory_frame_ms=0.1,
                llm_prefill_ms=round(gen_ms * 0.35, 1),
                llm_decode_ms=round(gen_ms * 0.65, 1),
                upstream_timings=merged_upstream,
            )
            appended = self.client.call(
                "chat_append_turn",
                {
                    "user_text": cleaned,
                    "reply_text": reply_text,
                    "channel": channel,
                    "frame_id": frame.get("frame_id"),
                    "completion_tokens": completion_tokens,
                    "elapsed_ms": elapsed_ms,
                    "tokens_per_sec": tokens_per_sec,
                    "recalled_count": len(self.last_recalled_node_ids),
                    "pinned_high_value": trained_realtime,
                    "pipeline_timings": pipeline_timings,
                },
            )
            turn_id = int(appended.get("turn_id", 0))
            now_epoch = float(appended.get("created_at_epoch", now_epoch))
        else:
            try:
                # Pass raw cleaned message: FreeRamContextManager inside run_executive_turn injects
                # the full timestamped continuous dialogue stream + RAM-pinned high-value episodes!
                exec_res = self.client.call(
                    "consult_architect",
                    {
                        "question": cleaned,
                        "attention_frame": frame,
                        "enable_thinking": self.enable_thinking,
                        "enable_sandbox_tools": self.enable_sandbox_tools,
                        "channel": channel,
                        "persist_to_stream": True,
                        "max_tokens": 360 if channel.upper() == "VOICE" else 1024,
                        "upstream_timings": merged_upstream,
                    },
                    on_stream_chunk=on_stream_chunk,
                    cancel_event=cancel_event,
                )
                reply_text = str(exec_res.get("content") or "").strip()
                tool_calls = list(exec_res.get("tool_calls") or [])
                prompt_tokens = int(exec_res.get("prompt_tokens", 0))
                completion_tokens = int(exec_res.get("completion_tokens", 0))
                elapsed_ms = float(exec_res.get("elapsed_ms", 0.0))
                tokens_per_sec = float(exec_res.get("tokens_per_sec", 0.0))
                turn_id = int(exec_res.get("turn_id", 0))
                now_epoch = float(exec_res.get("created_at_epoch", now_epoch))
                pipeline_timings = exec_res.get("pipeline_timings")
            except StreamAbortedByClientError:
                return {
                    "turn_id": 0,
                    "created_at_epoch": now_epoch,
                    "channel": channel.upper(),
                    "reply": "",
                    "aborted_by_barge_in": True,
                    "frame_id": frame.get("frame_id"),
                    "recalled_count": len(self.last_recalled_node_ids),
                    "trained_realtime": trained_realtime,
                    "superseded_node_id": superseded_id,
                    "correction_node_id": new_correction_id,
                    "secret_redacted": secret_redacted,
                    "executive_offline": False,
                    "tool_calls": [],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "elapsed_ms": round(max(1.0, (_time.monotonic() - turn_t0) * 1000.0), 1),
                    "tokens_per_sec": 0.0,
                    "pipeline_timings": None,
                }
            except Exception as exc:
                executive_offline = True
                recalls = frame.get("causal_recalls", [])
                top_summaries = "; ".join(str(r.get("summary", ""))[:90] for r in recalls[:3]) or "none"
                reply_text = (
                    f"[Executive 26B-A4B engine on {self.cfg.executive_host}:{self.cfg.executive_port} is on standby ({exc}). "
                    f"AttentionFrame {frame.get('frame_id')} curated with {len(recalls)} recall(s): {top_summaries}. "
                    "Engage 'IGNITE ENGINES' or run `gemma-os up` to wake CUDA0 inference.]"
                )
                elapsed_ms = round(max(1.0, (_time.monotonic() - turn_t0) * 1000.0), 1)

        if secret_redacted:
            reply_text = (
                "[VAULT GATE: Inline credential redacted before prompt/history. "
                "Use the Aetheric Crypto-Vault Lockbox or `/vault set <name> <secret>` to seal passwords safely.]\n\n"
                + reply_text
            )

        self.history.append((cleaned, reply_text))
        if len(self.history) > self.cfg.chat_history_max_turns:
            self.history = self.history[-self.cfg.chat_history_max_turns :]

        return {
            "turn_id": turn_id,
            "created_at_epoch": now_epoch,
            "channel": channel.upper(),
            "reply": reply_text,
            "frame_id": frame.get("frame_id"),
            "recalled_count": len(self.last_recalled_node_ids),
            "trained_realtime": trained_realtime,
            "superseded_node_id": superseded_id,
            "correction_node_id": new_correction_id,
            "secret_redacted": secret_redacted,
            "executive_offline": executive_offline,
            "tool_calls": tool_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed_ms": elapsed_ms,
            "tokens_per_sec": tokens_per_sec,
            "pipeline_timings": pipeline_timings,
        }


def run_interactive_chat_repl(cfg: GemmaOSConfig, *, enable_thinking: bool = False) -> int:
    session = ConversationalSession(cfg, enable_thinking=enable_thinking)
    sys.stdout.write(
        "GemmaOS Interactive Chat (type /help for commands, /quit to exit)\n"
        "Conversational corrections ('no, use X instead...') train memory in real time.\n\n"
    )
    sys.stdout.flush()

    while True:
        try:
            sys.stdout.write("you> ")
            sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("/"):
                should_exit, out = session.handle_slash_command(stripped)
                sys.stdout.write(f"{out}\n\n")
                sys.stdout.flush()
                if should_exit:
                    break
                continue

            turn = session.process_turn(stripped)
            if turn["trained_realtime"]:
                tag = (
                    f"[real-time plasticity: superseded {turn['superseded_node_id']} -> {turn['correction_node_id']}]"
                    if turn["superseded_node_id"]
                    else f"[real-time plasticity: stored high-salience correction {turn['correction_node_id']}]"
                )
                sys.stdout.write(f"{tag}\n")
            sys.stdout.write(f"gemma> {turn['reply']}\n\n")
            sys.stdout.flush()
        except KeyboardInterrupt:
            sys.stdout.write("\nExiting GemmaOS chat.\n")
            break
    return 0
