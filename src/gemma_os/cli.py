"""Unified CLI wrapper for GemmaOS (Socket Daemon, MCP Server, Memory & Frontier Dispatch)."""

import argparse
import json
import sys
from typing import List, Optional

from .config import GemmaOSConfig
from .mcp_server import GemmaOSMcpServer
from .socket_bridge import BridgeClient, UnixSocketDaemon


def _print_json(data: object) -> None:
    sys.stdout.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
    sys.stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemma-os",
        description="GemmaOS: Cooperative Dual-Model Memory, UNIX Socket & MCP Bridge.",
    )
    parser.add_argument("--dotenv", help="Optional path to .env file", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="Inspect proprioception, active rules, open loops, and endpoints")
    p_status.add_argument("--repo", default=None, help="Optional repository path")

    p_frame = sub.add_parser("frame", help="Curate and return a pre-turn AttentionFrame")
    p_frame.add_argument("query", help="Operator focus or question")
    p_frame.add_argument("--repo", default=None, help="Optional repository path")
    p_frame.add_argument("--exit-code", type=int, default=0, help="Last command exit code")
    p_frame.add_argument("--offline-steward", action="store_true", help="Skip HTTP call to Steward E4B")

    p_recall = sub.add_parser("recall", help="Recall ranked causal memories")
    p_recall.add_argument("query", help="Search query")
    p_recall.add_argument("--slots", type=int, default=6, help="Max recall slots")

    p_store = sub.add_parser("store", help="Store a memory node in SalienceMemoryGraph")
    p_store.add_argument("summary", help="Concise memory summary")
    p_store.add_argument(
        "--kind",
        default="EPISODE",
        choices=["EPISODE", "DECISION", "CORRECTION", "OPEN_LOOP", "CONCEPT"],
    )
    p_store.add_argument("--novelty", type=float, default=0.4)
    p_store.add_argument("--consequence", type=float, default=0.0)
    p_store.add_argument("--correction", type=float, default=0.0)
    p_store.add_argument("--loop", type=float, default=0.0)
    p_store.add_argument("--rule-touch", type=float, default=0.0)
    p_store.add_argument(
        "--priority",
        default="EPISODIC_STANDARD",
        choices=["CRITICAL_LOCKED", "OPERATIONAL_HIGH", "EPISODIC_STANDARD", "EPHEMERAL_NOISE"],
    )

    p_rule = sub.add_parser("rule", help="Add or update a non-decaying standing rule")
    p_rule.add_argument("rule_id", help="Rule identifier, e.g. R-001")
    p_rule.add_argument("summary", help="Rule text")

    p_sup = sub.add_parser("supersede", help="Cooperatively change a belief via SUPERSEDES edge")
    p_sup.add_argument("old_node_id", help="Node ID being superseded")
    p_sup.add_argument("new_summary", help="Updated truth/decision")
    p_sup.add_argument("--why", required=True, help="Rationale for changing mind")

    p_lin = sub.add_parser("lineage", help="Explain SUPERSEDES history of a node")
    p_lin.add_argument("node_id", help="Node ID")

    p_close = sub.add_parser("close-loop", help="Close an active OPEN_LOOP")
    p_close.add_argument("loop_id", help="Open loop node ID")
    p_close.add_argument("--resolution", default=None, help="Optional verification summary")

    sub.add_parser("consolidate", help="Run idle consolidation (prune decayed noise + export LoRA JSONL)")

    p_ask = sub.add_parser("ask", help="Consult local Gemma-4-26B-A4B Executive with live AttentionFrame")
    p_ask.add_argument("question", help="Architectural or ML question")
    p_ask.add_argument("--think", action="store_true", help="Enable native Gemma 4 reasoning trace")
    p_ask.add_argument("--max-tokens", type=int, default=1024)

    p_sub = sub.add_parser(
        "dispatch-subagent",
        help="Dispatch a gated SubagentWorkOrder from GemmaOS to Antigravity (agy) or Gemini CLI",
    )
    p_sub.add_argument("objective", help="Bounded objective for the frontier subagent")
    p_sub.add_argument("--provider", choices=["agy", "gemini"], default=None)
    p_sub.add_argument("--repo", default=None, help="Target repository root")
    p_sub.add_argument("--branch", default="feat/subagent-work", help="Required feature branch")
    p_sub.add_argument("--write", action="store_true", help="Grant WriteLease (default is read-only --mode plan)")
    p_sub.add_argument("--allow-path", action="append", default=[], help="Allowed path prefix when --write is set")

    sub.add_parser("train-status", help="Inspect real-time plasticity step count, EMA loss, and CUDA replay queue")

    p_tf = sub.add_parser("train-feedback", help="Run a <5ms T1 online contrastive training step")
    p_tf.add_argument("query", help="Context query")
    p_tf.add_argument("positive_node_id", help="Accepted / verified memory node ID")
    p_tf.add_argument("negative_node_id", help="Rejected / distractor memory node ID")

    p_tr = sub.add_parser("train-replay", help="Run T2 AdamW contrastive batch replay on Volta CUDA0")
    p_tr.add_argument("--epochs", type=int, default=12)

    sub.add_parser("train-rollback", help="Atomically roll back latest online parameter update")

    sub.add_parser("lora-status", help="Inspect T3 FP16 LoRA crystallization readiness and active adapter state")

    p_la = sub.add_parser("lora-activate", help="Validate FP16 GGUF LoRA adapter on SSD and hot-swap scale")
    p_la.add_argument("adapter_gguf", help="Path to FP16 GGUF LoRA adapter on verified SSD")
    p_la.add_argument("--scale", type=float, default=None, help="Adapter scale (default: LORA_ACTIVE_SCALE)")
    p_la.add_argument("--no-live", action="store_true", help="Stage for next Steward start without HTTP swap")

    p_lr = sub.add_parser("lora-rollback", help="Roll back active T3 LoRA adapter to previous verified state")
    p_lr.add_argument("--reason", default="CLI operator rollback", help="Audit reason")

    sub.add_parser("vault-list", help="List encrypted vault capability pointers (metadata only)")

    p_vs = sub.add_parser("vault-set", help="Seal a secret from stdin into AES-256-GCM vault and register graph pointer")
    p_vs.add_argument("key_name", help="Secret identifier, e.g. host_sudo_password")
    p_vs.add_argument("--desc", default="", help="Purpose description stored in memory pointer")

    p_vsudo = sub.add_parser("vault-sudo", help="Execute a command via sudo using vaulted credential over stdin")
    p_vsudo.add_argument("--key", default="host_sudo_password", help="Vault key name")
    p_vsudo.add_argument("sudo_argv", nargs=argparse.REMAINDER, help="Command arguments after --")

    p_up = sub.add_parser("up", help="Start independent 24/7 MasterOrchestrator (models + socket + consolidation)")
    p_up.add_argument("--foreground", action="store_true", help="Run supervisor in foreground")
    p_up.add_argument("--no-models", action="store_true", help="Supervise socket & consolidation without spawning llama-server")

    sub.add_parser("down", help="Gracefully stop running MasterOrchestrator and child servers")
    sub.add_parser("ps", help="Inspect MasterOrchestrator supervisor health and consolidation cycles")
    p_diag = sub.add_parser("diag", help="Internal cross-process flight recorder, contention & attention X-ray")
    p_diag.add_argument("--window", type=float, default=600.0, help="Lookback window in seconds")
    p_diag.add_argument("--events", type=int, default=35, help="Number of tail telemetry events to include")
    p_diag.add_argument("--attention", action="store_true", help="Include Graph-vs-Frame attention fidelity audit")
    p_diag.add_argument("--query", default=None, help="Optional query to evaluate in attention fidelity audit")

    p_rp = sub.add_parser(
        "red-phone",
        help="White House Red Phone Hotline: ring Gemma-Prime directly (always answers & logs to Command Deck)",
    )
    p_rp.add_argument("message", nargs="?", default=None, help="Direct message to Gemma-Prime (omit with --history)")
    p_rp.add_argument("--caller", default="AGY@HERDR", help="Caller handle shown on Red Phone")
    p_rp.add_argument("--history", action="store_true", help="Show recent Red Phone hotline call log")
    p_rp.add_argument("--limit", type=int, default=15, help="Max hotline entries when --history is set")
    p_rp.add_argument("--think", action="store_true", help="Enable Gemma 4 thinking trace on reply")

    p_pulse = sub.add_parser("pulse", help="Control & inspect Rust gemma-pulse 24/7 autonomous core & resume intake")
    p_pulse.add_argument(
        "pulse_action",
        nargs="?",
        default="status",
        choices=["status", "arm", "disarm", "poll-mail", "ingest"],
    )
    p_pulse.add_argument("--triage", action="store_true", help="Immediately run Steward E4B + 26B triage on ingested items")
    p_pulse.add_argument("--no-evaluate", action="store_true", help="Skip immediate 26B evaluation when --triage is set")

    p_pingest = sub.add_parser("pulse-ingest", help="Zero-latency push callback: ingest data/intake/inbox/ & triage immediately")
    p_pingest.add_argument("--no-evaluate", action="store_true", help="Run E4B triage only and defer 26B evaluation to gemma-pulse")

    p_chat = sub.add_parser("chat", help="Interactive conversational REPL with automatic real-time correction plasticity")
    p_chat.add_argument("--think", action="store_true", help="Enable Gemma 4 native thinking trace")

    p_voice = sub.add_parser("voice", help="Anker PowerConf hardware-AEC full-duplex voice assistant with <50ms barge-in")
    p_voice.add_argument("--probe", action="store_true", help="Verify PowerConf PulseAudio endpoints, Moonshine/Parakeet ASR, microWakeWord, Silero VAD, and Kokoro TTS, then exit")
    p_voice.add_argument("--managed", action="store_true", help="Run as managed background voice daemon publishing voice_state.json IPC")

    p_spine = sub.add_parser("spine", help="Inspect relational Project/Repo registry and AI PM Job Spine")
    p_spine.add_argument("--project", default=None, help="Filter by project_id")
    p_spine.add_argument("--rescan", action="store_true", help="Rescan workspace git repositories")

    p_inbox = sub.add_parser("inbox", help="Read manual-read AGY@HERDR Work-Order queue assigned by Gemma-Prime")
    p_inbox.add_argument("--all", action="store_true", help="Include approved Work Orders")

    p_claim = sub.add_parser("claim", help="Claim a queued Work Order as AGY@HERDR (-> IN_PROGRESS)")
    p_claim.add_argument("work_order_id", help="WO-XXX or TSK-XXX")
    p_claim.add_argument("--brief", required=True, help="Path to the private JSON brief for this dispatch")
    p_claim.add_argument("--note", default=None, help="Optional progress note")

    p_submit = sub.add_parser("submit", help="Submit completed AGY@HERDR Work Order (-> VERIFYING for Gemma-Prime supervision)")
    p_submit.add_argument("work_order_id", help="WO-XXX or TSK-XXX")
    p_submit.add_argument("--summary", required=True, help="Verification & implementation summary")
    p_submit.add_argument("--commit", required=True, help="Git commit SHA on main")
    p_submit.add_argument("--lease-token", required=True, help="Token returned by claim")

    p_dash = sub.add_parser("dashboard", help="Launch Space-Edge Steampunk Command Deck & Telemetry Dashboard HTTP server")
    p_dash.add_argument("--host", default=None, help="Bind host (default from DASHBOARD_HOST)")
    p_dash.add_argument("--port", type=int, default=None, help="Bind port (default from DASHBOARD_PORT)")

    p_sb = sub.add_parser("sandbox-exec", help="Execute a shell command inside Gemma's SSD-backed Bubblewrap sandbox")
    p_sb.add_argument("command", help="Shell command string to execute inside bwrap")
    p_sb.add_argument("--cwd", default=None, help="Working directory inside sandbox (default: /workspace)")

    p_so = sub.add_parser("symbol-outline", help="Extract structural Python, JS/TS, or Rust outline for a file or directory")
    p_so.add_argument("path", help="Target file or directory path")
    p_so.add_argument("--max-files", type=int, default=12, help="Max files when outlining a directory")

    p_nf = sub.add_parser("net-fetch", help="Fetch a LAN or Internet HTTP/HTTPS URL via GemmaOS network harness")
    p_nf.add_argument("url", help="Target http:// or https:// URL")
    p_nf.add_argument("--method", default="GET", choices=["GET", "POST", "HEAD"])

    p_ws = sub.add_parser("web-search", help="Search the live Internet via GemmaOS zero-key search harness")
    p_ws.add_argument("query", help="Web search query")
    p_ws.add_argument("--max-results", type=int, default=5)

    sub.add_parser("daemon", help="Run persistent 0600 UNIX domain socket daemon on SSD")
    sub.add_parser("mcp", help="Run Model Context Protocol (MCP) JSON-RPC 2.0 stdio server")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = GemmaOSConfig.from_env(dotenv_path=args.dotenv)

    if args.cmd == "up":
        from .orchestrator import MasterOrchestrator, launch_detached_orchestrator

        if args.foreground:
            orch = MasterOrchestrator(cfg, spawn_models=not args.no_models)
            orch.run_forever()
            return 0
        _print_json(launch_detached_orchestrator(cfg, no_models=args.no_models))
        return 0

    if args.cmd == "down":
        from .orchestrator import stop_orchestrator

        _print_json(stop_orchestrator(cfg))
        return 0

    if args.cmd == "ps":
        from .orchestrator import inspect_orchestrator_status

        _print_json(inspect_orchestrator_status(cfg))
        return 0

    if args.cmd == "diag":
        try:
            _print_json(
                BridgeClient(cfg, allow_direct_fallback=bool(args.attention)).call(
                    "attention_audit" if (args.attention and args.query) else "orchestrator_diagnostics",
                    {"query": args.query}
                    if (args.attention and args.query)
                    else {
                        "window_seconds": args.window,
                        "tail_events": args.events,
                        "include_attention_audit": bool(args.attention),
                        "query": args.query,
                    },
                )
            )
        except Exception:
            from .flight_recorder import analyze_recent_telemetry

            _print_json(
                analyze_recent_telemetry(
                    cfg,
                    window_seconds=args.window,
                    tail_events=args.events,
                )
            )
        return 0

    if args.cmd == "chat":
        from .chat_session import run_interactive_chat_repl

        return run_interactive_chat_repl(cfg, enable_thinking=args.think)

    if args.cmd == "voice":
        from .duplex_audio import run_full_duplex_voice_loop

        return run_full_duplex_voice_loop(cfg, probe_only=args.probe, managed=args.managed)

    if args.cmd == "dashboard":
        from .dashboard import run_dashboard_cli

        return run_dashboard_cli(cfg, host=args.host, port=args.port)

    if args.cmd == "daemon":
        daemon = UnixSocketDaemon(cfg)
        sys.stderr.write(f"GemmaOS UNIX socket daemon listening on {cfg.socket_path}\n")
        sys.stderr.flush()
        daemon.serve_forever()
        return 0

    if args.cmd == "mcp":
        server = GemmaOSMcpServer(cfg)
        server.serve_stdio()
        return 0

    client = BridgeClient(cfg)

    if args.cmd == "status":
        _print_json(client.call("status", {"repo_root": args.repo}))
    elif args.cmd == "frame":
        _print_json(
            client.call(
                "attention_frame",
                {
                    "query": args.query,
                    "repo_root": args.repo,
                    "last_exit_code": args.exit_code,
                    "use_live_steward_if_up": not args.offline_steward,
                },
            )
        )
    elif args.cmd == "recall":
        _print_json(client.call("recall", {"query": args.query, "max_slots": args.slots}))
    elif args.cmd == "store":
        _print_json(
            client.call(
                "store_memory",
                {
                    "kind": args.kind,
                    "summary": args.summary,
                    "priority": args.priority,
                    "prediction_error": args.novelty,
                    "consequence": args.consequence,
                    "user_correction": args.correction,
                    "commitment_loop": args.loop,
                    "rule_touch": args.rule_touch,
                },
            )
        )
    elif args.cmd == "rule":
        _print_json(client.call("add_rule", {"rule_id": args.rule_id, "summary": args.summary}))
    elif args.cmd == "supersede":
        _print_json(
            client.call(
                "supersede_belief",
                {
                    "old_node_id": args.old_node_id,
                    "new_summary": args.new_summary,
                    "rationale": args.why,
                },
            )
        )
    elif args.cmd == "lineage":
        _print_json(client.call("explain_lineage", {"node_id": args.node_id}))
    elif args.cmd == "close-loop":
        _print_json(
            client.call("close_loop", {"loop_id": args.loop_id, "resolution_summary": args.resolution})
        )
    elif args.cmd == "consolidate":
        _print_json(client.call("consolidate", {"export_jsonl": True}))
    elif args.cmd == "ask":
        _print_json(
            client.call(
                "consult_architect",
                {
                    "question": args.question,
                    "enable_thinking": args.think,
                    "max_tokens": args.max_tokens,
                },
            )
        )
    elif args.cmd == "dispatch-subagent":
        _print_json(
            client.call(
                "dispatch_frontier_subagent",
                {
                    "objective": args.objective,
                    "provider": args.provider,
                    "repo_root": args.repo,
                    "git_branch_required": args.branch,
                    "write_granted": args.write,
                    "allowed_paths": args.allow_path,
                },
            )
        )
    elif args.cmd == "train-status":
        _print_json(client.call("training_status"))
    elif args.cmd == "train-feedback":
        _print_json(
            client.call(
                "train_feedback",
                {
                    "query": args.query,
                    "positive_node_id": args.positive_node_id,
                    "negative_node_id": args.negative_node_id,
                },
            )
        )
    elif args.cmd == "train-replay":
        _print_json(client.call("train_cuda_replay", {"epochs": args.epochs}))
    elif args.cmd == "train-rollback":
        _print_json(client.call("rollback_training"))
    elif args.cmd == "lora-status":
        _print_json(client.call("lora_status"))
    elif args.cmd == "lora-activate":
        _print_json(
            client.call(
                "lora_activate",
                {
                    "adapter_gguf": args.adapter_gguf,
                    "scale": args.scale,
                    "apply_live": not args.no_live,
                },
            )
        )
    elif args.cmd == "lora-rollback":
        _print_json(client.call("lora_rollback", {"reason": args.reason}))
    elif args.cmd == "vault-list":
        _print_json(client.call("vault_list"))
    elif args.cmd == "vault-set":
        secret_in = sys.stdin.read().rstrip("\r\n")
        if not secret_in:
            raise ValueError("Provide secret value via stdin (never on argv)")
        _print_json(
            client.call(
                "vault_set",
                {"key_name": args.key_name, "secret_value": secret_in, "description": args.desc},
            )
        )
    elif args.cmd == "vault-sudo":
        argv_clean = list(args.sudo_argv)
        if argv_clean and argv_clean[0] == "--":
            argv_clean = argv_clean[1:]
        _print_json(client.call("vault_exec_sudo", {"key_name": args.key, "argv": argv_clean}))
    elif args.cmd == "sandbox-exec":
        _print_json(client.call("sandbox_exec", {"command": args.command, "cwd": args.cwd}))
    elif args.cmd == "symbol-outline":
        _print_json(client.call("symbol_outline", {"path": args.path, "max_files": args.max_files}))
    elif args.cmd == "net-fetch":
        _print_json(client.call("net_fetch", {"url": args.url, "method": args.method}))
    elif args.cmd == "web-search":
        _print_json(client.call("web_search", {"query": args.query, "max_results": args.max_results}))
    elif args.cmd == "spine":
        _print_json(client.call("spine_board", {"project_id": args.project, "rescan": args.rescan}))
    elif args.cmd == "inbox":
        _print_json(client.call("work_order_list", {"include_approved": args.all}))
    elif args.cmd == "claim":
        with open(args.brief, encoding="utf-8") as brief:
            claim_key = json.load(brief)["claim_key"]
        _print_json(
            client.call(
                "work_order_claim",
                {"work_order_id": args.work_order_id, "claim_key": claim_key, "note": args.note},
            )
        )
    elif args.cmd == "submit":
        _print_json(
            client.call(
                "work_order_submit",
                {"work_order_id": args.work_order_id, "summary": args.summary, "commit_sha": args.commit, "lease_token": args.lease_token},
            )
        )
    elif args.cmd == "red-phone":
        if args.history or not args.message:
            _print_json(client.call("red_phone_history", {"limit": args.limit}))
        else:
            _print_json(
                client.call(
                    "red_phone_to_gemma",
                    {
                        "message": args.message,
                        "caller": args.caller,
                        "enable_thinking": args.think,
                    },
                )
            )
    elif args.cmd == "pulse":
        if args.pulse_action == "status":
            _print_json(client.call("pulse_status"))
        elif args.pulse_action == "arm":
            _print_json(client.call("pulse_set_controls", {"armed": True, "paused": False}))
        elif args.pulse_action == "disarm":
            _print_json(client.call("pulse_set_controls", {"armed": False}))
        elif args.pulse_action == "poll-mail":
            _print_json(client.call("pulse_set_controls", {"request_mail_poll": True}))
        elif args.pulse_action == "ingest":
            if getattr(args, "triage", False):
                _print_json(
                    client.call(
                        "pulse_ingest_and_triage",
                        {
                            "triage": True,
                            "evaluate": not bool(getattr(args, "no_evaluate", False)),
                            "manual_override": True,
                        },
                    )
                )
            else:
                _print_json(client.call("pulse_ingest_inbox", {"manual_override": True}))
    elif args.cmd == "pulse-ingest":
        _print_json(
            client.call(
                "pulse_ingest_and_triage",
                {
                    "triage": True,
                    "evaluate": not bool(getattr(args, "no_evaluate", False)),
                    "manual_override": True,
                },
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
