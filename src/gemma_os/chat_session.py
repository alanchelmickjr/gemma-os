"""Interactive Conversational Session with Automatic Real-Time Correction Plasticity.

Implements Section 3 of docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md:
- Shared conversational engine for both terminal REPL (`gemma-os chat`) and
  Anker PowerConf full-duplex voice (`gemma-os voice`).
- Detects natural-language corrections ("no, don't do X, use Y instead") and
  fires real-time belief revision (`supersede_belief`) + `<5 ms` T1 contrastive
  metric training *before* generating the Executive response.
"""

import json
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import GemmaOSConfig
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
        self.last_frame: Optional[Dict[str, Any]] = None

    def handle_slash_command(self, raw_cmd: str) -> Tuple[bool, str]:
        """Handles operator /commands. Returns (should_exit, output_text)."""
        parts = raw_cmd.strip().split(maxsplit=2)
        cmd = parts[0].lower()

        if cmd in ("/quit", "/exit", "/q"):
            return True, "Closing GemmaOS chat session."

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

        return (
            False,
            "Commands: /status | /frame [q] | /sandbox [on|off] | /exec <cmd> | /web <query> | "
            "/vault [list|set] | /rules | /rule <ID> <text> | /loops | /loop <text> | /close <ID> [why] | "
            "/think [on|off] | /train | /consolidate | /quit",
        )

    def process_turn(self, user_text: str) -> Dict[str, Any]:
        """Processes one conversational turn with secret scrubbing and real-time correction plasticity."""
        raw_stripped = user_text.strip()
        if not raw_stripped:
            return {"reply": "", "trained_realtime": False, "secret_redacted": False, "tool_calls": []}

        cleaned = scrub_potential_secrets(raw_stripped)
        secret_redacted = cleaned != raw_stripped

        trained_realtime = False
        superseded_id: Optional[str] = None
        new_correction_id: Optional[str] = None
        executive_offline = False
        tool_calls: List[Dict[str, Any]] = []

        # Zero-flag real-time learning when operator corrects prior turn!
        if is_conversational_correction(cleaned):
            if self.last_recalled_node_ids:
                target_old = self.last_recalled_node_ids[0]
                sup_res = self.client.call(
                    "supersede_belief",
                    {
                        "old_node_id": target_old,
                        "new_summary": cleaned,
                        "rationale": "Operator conversational correction superseding prior recalled belief.",
                    },
                )
                superseded_id = target_old
                new_correction_id = sup_res["new_node_id"]
                trained_realtime = True
            else:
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

        # Build fresh pre-turn AttentionFrame reflecting any brand-new belief revision
        frame = self.client.call("attention_frame", {"query": cleaned})
        self.last_frame = frame
        self.last_recalled_node_ids = [
            str(item["node_id"]) for item in frame.get("causal_recalls", [])
        ]

        # Compose bounded dialogue context + scrubbed current user turn
        dialogue_lines: List[str] = []
        for prev_u, prev_a in self.history[-self.cfg.chat_history_max_turns :]:
            dialogue_lines.append(f"Operator: {prev_u}\nGemmaOS: {prev_a}")
        composed_prompt = (
            ("\n\n".join(dialogue_lines) + f"\n\nOperator: {cleaned}")
            if dialogue_lines
            else cleaned
        )

        if self.reply_fn is not None:
            reply_text = self.reply_fn(composed_prompt, frame)
        else:
            try:
                exec_res = self.client.call(
                    "consult_architect",
                    {
                        "question": composed_prompt,
                        "attention_frame": frame,
                        "enable_thinking": self.enable_thinking,
                        "enable_sandbox_tools": self.enable_sandbox_tools,
                        "max_tokens": 1024,
                    },
                )
                reply_text = str(exec_res.get("content") or "").strip()
                tool_calls = list(exec_res.get("tool_calls") or [])
            except Exception as exc:
                executive_offline = True
                recalls = frame.get("causal_recalls", [])
                top_summaries = "; ".join(str(r.get("summary", ""))[:90] for r in recalls[:3]) or "none"
                reply_text = (
                    f"[Executive 26B-A4B engine on {self.cfg.executive_host}:{self.cfg.executive_port} is on standby ({exc}). "
                    f"AttentionFrame {frame.get('frame_id')} curated with {len(recalls)} recall(s): {top_summaries}. "
                    "Engage 'IGNITE ENGINES' or run `gemma-os up` to wake CUDA0 inference.]"
                )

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
            "reply": reply_text,
            "frame_id": frame.get("frame_id"),
            "recalled_count": len(self.last_recalled_node_ids),
            "trained_realtime": trained_realtime,
            "superseded_node_id": superseded_id,
            "correction_node_id": new_correction_id,
            "secret_redacted": secret_redacted,
            "executive_offline": executive_offline,
            "tool_calls": tool_calls,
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
