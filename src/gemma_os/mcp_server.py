"""Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server for GemmaOS.

Exposes GemmaOS's AttentionFrame, SalienceMemoryGraph, belief-revision
('changing its mind' via SUPERSEDES), and local 26B-A4B Executive consultation
as native MCP tools to Antigravity (agy), Gemini CLI, Claude Code, and Codex.

Supports both newline-delimited JSON-RPC (standard modern MCP stdio) and
Content-Length framed JSON-RPC automatically on the same stream.
"""

import json
import sys
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from .config import GemmaOSConfig
from .socket_bridge import BridgeClient

_SERVER_INFO = {
    "name": "gemma-os",
    "version": "0.1.0",
}

_MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "gemma_status",
        "description": (
            "Inspect GemmaOS's live proprioceptive state (git branch, SSD/RAM free MiB, thermals), "
            "active enforced rules, open commitment loops, and local Steward/Executive model availability."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_root": {"type": "string", "description": "Optional repository root path to probe."}
            },
        },
    },
    {
        "name": "gemma_attention_frame",
        "description": (
            "Build and return a pre-turn cooperative AttentionFrame ('the current scene') combining "
            "live proprioception, enforced rules, open loops, and salience-ranked causal graph recalls."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Current operator message or task focus."},
                "repo_root": {"type": "string", "description": "Optional workspace path."},
                "last_exit_code": {"type": "integer", "description": "Exit code of last command (0 if healthy)."},
                "write_lease_active": {"type": "boolean", "description": "Whether a bounded WriteLease is active."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "gemma_recall",
        "description": (
            "Query GemmaOS's salience-weighted temporal & causal graph with proprioceptive "
            "state congruence and 1-hop spreading activation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search topic, symbol, error, or concept."},
                "max_slots": {"type": "integer", "description": "Maximum memories to return."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "gemma_store_memory",
        "description": (
            "Store a salient EPISODE, DECISION, CORRECTION, OPEN_LOOP, or CONCEPT in GemmaOS's "
            "temporal graph. Unanchored subjective importance is clamped by Invariant I."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["EPISODE", "DECISION", "CORRECTION", "OPEN_LOOP", "CONCEPT"],
                },
                "priority": {
                    "type": "string",
                    "enum": ["CRITICAL_LOCKED", "OPERATIONAL_HIGH", "EPISODIC_STANDARD", "EPHEMERAL_NOISE"],
                    "description": "Retention priority tier (default: EPISODIC_STANDARD).",
                },
                "summary": {"type": "string", "description": "Concise factual/causal summary."},
                "prediction_error": {"type": "number", "description": "Novelty/surprise in [0, 1]."},
                "consequence": {"type": "number", "description": "Fault/outcome severity in [0, 1]."},
                "user_correction": {"type": "number", "description": "Operator correction signal in [0, 1]."},
                "commitment_loop": {"type": "number", "description": "Open commitment weight in [0, 1]."},
                "rule_touch": {"type": "number", "description": "Standing rule relevance in [0, 1]."},
            },
            "required": ["kind", "summary"],
        },
    },
    {
        "name": "gemma_add_rule",
        "description": "Register or update an operator standing rule (locked at decay=0 until superseded).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rule_id": {"type": "string", "description": "Short identifier such as R-003."},
                "summary": {"type": "string", "description": "Clear, enforceable rule text."},
            },
            "required": ["rule_id", "summary"],
        },
    },
    {
        "name": "gemma_supersede_belief",
        "description": (
            "Cooperatively change GemmaOS's mind: insert an updated belief/decision, link a "
            "SUPERSEDES edge to old_node_id, and retire the outdated node from active recall while keeping lineage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_node_id": {"type": "string", "description": "Node ID being superseded."},
                "new_summary": {"type": "string", "description": "Updated factual/architectural truth."},
                "rationale": {"type": "string", "description": "Why the belief changed."},
            },
            "required": ["old_node_id", "new_summary", "rationale"],
        },
    },
    {
        "name": "gemma_explain_lineage",
        "description": "Trace backward along SUPERSEDES edges to see how and why a belief evolved.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "Current or historical node ID."}
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "gemma_close_loop",
        "description": "Resolve an active OPEN_LOOP commitment and record optional verification summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "loop_id": {"type": "string", "description": "Node ID of the open loop."},
                "resolution_summary": {"type": "string", "description": "How the loop was verified/closed."},
            },
            "required": ["loop_id"],
        },
    },
    {
        "name": "gemma_consolidate",
        "description": (
            "Run an idle memory consolidation cycle: prune decayed low-salience chatter and export "
            "locked high-salience corrections to LoRA SFT JSONL on the SSD."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "export_jsonl": {"type": "boolean", "description": "Export unexported LoRA SFT tuples."}
            },
        },
    },
    {
        "name": "gemma_consult_architect",
        "description": (
            "Consult local GemmaOS (Steward E4B + Executive 26B-A4B MoE on Volta CUDA0) with "
            "automatic GPU bus arbitration and live AttentionFrame grounding."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Code/ML architecture or debugging question."},
                "enable_thinking": {"type": "boolean", "description": "Enable Gemma 4 native reasoning chain."},
                "max_tokens": {"type": "integer", "description": "Maximum generation tokens."},
            },
            "required": ["question"],
        },
    },
    {
        "name": "gemma_training_status",
        "description": "Inspect GemmaOS real-time plasticity step count, EMA ranking loss, weight bounds, and pending Volta CUDA triplets.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gemma_train_feedback",
        "description": "Execute a real-time (<5 ms) T1 online contrastive plasticity step promoting positive_node_id over negative_node_id for query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "positive_node_id": {"type": "string"},
                "negative_node_id": {"type": "string"},
            },
            "required": ["query", "positive_node_id", "negative_node_id"],
        },
    },
    {
        "name": "gemma_train_cuda_replay",
        "description": "Run T2 multi-epoch AdamW contrastive batch replay on NVIDIA Volta CUDA0 under SingleBusGpuArbiter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "epochs": {"type": "integer", "description": "Number of AdamW optimization epochs."}
            },
        },
    },
    {
        "name": "gemma_rollback_training",
        "description": "Atomically roll back the latest real-time metric parameter update in SQLite.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gemma_lora_status",
        "description": "Inspect T3 FP16 LoRA adapter crystallization readiness, manifests, and active Steward adapter state.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gemma_lora_activate",
        "description": "Validate an FP16 GGUF LoRA adapter on SSD (rejecting BF16 on Volta sm_72) and safely hot-swap scale.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter_gguf": {"type": "string", "description": "SSD path to FP16 GGUF LoRA adapter."},
                "scale": {"type": "number", "description": "Optional adapter scale in [0.0, 4.0]."},
                "apply_live": {"type": "boolean", "description": "Attempt live POST /lora-adapters swap."},
            },
            "required": ["adapter_gguf"],
        },
    },
    {
        "name": "gemma_lora_rollback",
        "description": "Atomically roll back active T3 LoRA adapter to previous verified state or base model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "Rollback rationale."}
            },
        },
    },
    {
        "name": "gemma_vault_list",
        "description": "List available credential capability pointers (VAULT_REF:<key>) in GemmaOS's AES-256-GCM vault (metadata only; never returns plaintext secrets).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gemma_vault_exec_sudo",
        "description": "Execute an authorized host administration command via sudo using the vaulted credential over stdin without exposing the password.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "argv": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Command and arguments to pass to sudo.",
                },
                "key_name": {"type": "string", "description": "Vault credential key (default: host_sudo_password)."},
            },
            "required": ["argv"],
        },
    },
    {
        "name": "gemma_sandbox_exec",
        "description": (
            "Execute a shell/git/python/LAN command inside Gemma's isolated SSD-backed Linux Bubblewrap (bwrap) "
            "sandbox (/workspace & /tmp on SSD, vault/dotfiles hidden, repos read-only unless leased, --share-net)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run inside Bubblewrap."},
                "cwd": {"type": "string", "description": "Optional working directory (default: /workspace)."},
                "timeout_sec": {"type": "number", "description": "Optional per-command timeout in seconds."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "gemma_repo_read",
        "description": "Read a repository file slice or list directory entries safely inside GemmaOS sandbox boundaries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repository file or directory path."},
                "start_line": {"type": "integer", "description": "1-indexed start line (default: 1)."},
                "end_line": {"type": "integer", "description": "1-indexed end line (default: 160)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "gemma_symbol_outline",
        "description": (
            "Extract a compact architectural symbol & idiom outline for Python (.py), TypeScript/JavaScript "
            "(.ts/.tsx/.js/package.json), Rust (.rs/Cargo.toml), or an entire directory."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File or directory path."},
                "max_files": {"type": "integer", "description": "Max files when outlining a directory (default: 12)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "gemma_net_fetch",
        "description": "Fetch any LAN (192.168.*/10.*/100.*/localhost) or Internet HTTP/HTTPS URL with HTML-to-text extraction and secret scrubbing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP or HTTPS URL to fetch."},
                "method": {"type": "string", "enum": ["GET", "POST", "HEAD"], "description": "HTTP method."},
                "body": {"type": "string", "description": "Optional POST body."},
            },
            "required": ["url"],
        },
    },
    {
        "name": "gemma_web_search",
        "description": "Search the live Internet (DuckDuckGo Lite + Wikipedia fallback) and return clean titles, URLs, and snippets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Web search query."},
                "max_results": {"type": "integer", "description": "Maximum results (1-10, default: 5)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "gemma_spine_board",
        "description": "Inspect GemmaOS's relational Project/Repo registry and AI PM Job Spine task board.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "Optional project filter (e.g. proj_gemma_os)."},
                "rescan": {"type": "boolean", "description": "Rescan workspace directories for git repositories."},
            },
        },
    },
    {
        "name": "gemma_task_create",
        "description": "Create a task or subordinate subtask in GemmaOS's relational AI PM Job Spine tied to a Project/Repo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "project_id": {"type": "string"},
                "parent_task_id": {"type": "string", "description": "Optional parent epic task_id (e.g. TSK-019)."},
                "depends_on": {"type": "array", "items": {"type": "string"}, "description": "Prerequisite task_ids that must be DONE first."},
                "description": {"type": "string"},
                "acceptance_check": {"type": "string", "description": "Executable test or verification command."},
                "state": {"type": "string", "enum": ["BACKLOG", "READY", "IN_PROGRESS", "VERIFYING", "BLOCKED", "DONE"]},
                "priority": {"type": "string", "enum": ["P0_CRITICAL", "P1_HIGH", "P2_NORMAL", "P3_LOW"]},
                "assignee": {"type": "string", "enum": ["GEMMA_26B", "STEWARD_E4B", "FRONTIER_SUBAGENT", "OPERATOR"]},
            },
            "required": ["title"],
        },
    },
    {
        "name": "gemma_task_update",
        "description": "Update a task state/priority/description/dependencies/note on GemmaOS's AI PM Job Spine.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "title": {"type": "string"},
                "project_id": {"type": "string"},
                "parent_task_id": {"type": "string"},
                "depends_on": {"type": "array", "items": {"type": "string"}},
                "description": {"type": "string"},
                "acceptance_check": {"type": "string"},
                "state": {"type": "string", "enum": ["BACKLOG", "READY", "IN_PROGRESS", "VERIFYING", "BLOCKED", "DONE"]},
                "priority": {"type": "string", "enum": ["P0_CRITICAL", "P1_HIGH", "P2_NORMAL", "P3_LOW"]},
                "assignee": {"type": "string", "enum": ["GEMMA_26B", "STEWARD_E4B", "FRONTIER_SUBAGENT", "OPERATOR"]},
                "note": {"type": "string"},
                "artifact_or_commit": {"type": "string"},
                "lease_token": {"type": "string"},
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "gemma_work_order_inbox",
        "description": "Manual-read queue of coding Work Orders assigned by Gemma-Prime to Antigravity (AGY@HERDR).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["QUEUED", "CLAIMED", "SUBMITTED", "APPROVED", "CHANGES_REQUESTED"]},
                "include_approved": {"type": "boolean"},
            },
        },
    },
    {
        "name": "gemma_work_order_claim",
        "description": "Claim a queued Work Order as AGY@HERDR (flips Job Spine task to IN_PROGRESS and logs active owner).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "work_order_id": {"type": "string", "description": "WO-XXX or TSK-XXX identifier."},
                "claimed_by": {"type": "string", "description": "Worker label (default: AGY@HERDR)."},
                "note": {"type": "string"},
            },
            "required": ["work_order_id"],
        },
    },
    {
        "name": "gemma_work_order_submit",
        "description": "Submit completed AGY@HERDR implementation (commit SHA, changed paths & test summary) -> VERIFYING for Gemma-Prime review.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "work_order_id": {"type": "string"},
                "summary": {"type": "string"},
                "commit_sha": {"type": "string"},
                "changed_paths": {"type": "array", "items": {"type": "string"}},
                "actor": {"type": "string"},
            },
            "required": ["work_order_id", "summary"],
        },
    },
    {
        "name": "gemma_work_order_assign",
        "description": "Queue a bounded coding Work Order into AGY_INBOX.md for manual read in herdr (stays READY until claimed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "title": {"type": "string"},
                "objective": {"type": "string"},
                "project_id": {"type": "string"},
                "allowed_paths": {"type": "array", "items": {"type": "string"}},
                "git_branch_required": {"type": "string"},
                "acceptance_check": {"type": "string"},
            },
        },
    },
    {
        "name": "gemma_work_order_review",
        "description": "Supervise a SUBMITTED Work Order against git branch/path gates and APPROVE (-> DONE) or REQUEST_CHANGES (-> READY).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "work_order_id": {"type": "string"},
                "decision": {"type": "string", "enum": ["APPROVE", "REQUEST_CHANGES"]},
                "notes": {"type": "string"},
            },
            "required": ["work_order_id", "decision"],
        },
    },
    {
        "name": "gemma_orchestrator_diagnostics",
        "description": "Internal cross-process flight recorder, KV-epoch hit ratio, Steward FIFO queue, GPU lock, and overlap/race analyzer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_seconds": {"type": "number", "description": "Lookback window in seconds (default: 600)."},
                "tail_events": {"type": "integer", "description": "Recent telemetry events to include (default: 35)."},
            },
        },
    },
    {
        "name": "gemma_herdr_status",
        "description": "Inspect live local Herdr workspaces, panes, and coding agents (agy, codex, claude) with lifecycle states.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gemma_herdr_heal",
        "description": "Recover or restart a crashed headless Herdr server cleanly on the host outside Bubblewrap (strips nested HERDR_ENV).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_sec": {"type": "number", "description": "Max seconds to wait for herdr.sock bind (default: 6.0)."}
            },
        },
    },
    {
        "name": "gemma_herdr_read",
        "description": "Read recent unwrapped terminal output from a Herdr coding agent ('agy', 'codex') or pane ID ('w7:p5').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Agent kind ('agy', 'codex'), agent name, or pane ID ('w7:p5')."},
                "lines": {"type": "integer", "description": "Lines of recent unwrapped output (default: 80)."},
            },
            "required": ["target"],
        },
    },
    {
        "name": "gemma_herdr_prompt",
        "description": "Send a PM/Pacer directive into an idle/done Herdr coding agent pane (refuses safely if blocked or actively working).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Agent kind ('agy', 'codex'), agent name, or pane ID."},
                "prompt": {"type": "string", "description": "Prompt text to send to the agent."},
                "wait": {"type": "boolean", "description": "Wait for settled idle/done/blocked state."},
                "timeout_ms": {"type": "integer", "description": "Wait timeout in ms (default: 30000)."},
            },
            "required": ["target", "prompt"],
        },
    },
    {
        "name": "gemma_consolidate_day",
        "description": "Write a persistent dated Daily Chronicle on SSD, store a CRITICAL_LOCKED compounding decision node, and export LoRA lessons.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "High-level daily synthesis summary."},
                "milestones": {"type": "array", "items": {"type": "string"}, "description": "Key milestones & learnings."},
                "date": {"type": "string", "description": "Optional YYYY-MM-DD date override."},
            },
            "required": ["summary"],
        },
    },
    {
        "name": "gemma_red_phone",
        "description": (
            "White House Red Phone Hotline to local Gemma-Prime (26B-A4B): Gemma-Prime always answers, "
            "persists the call to red_phone_hotline.jsonl on SSD, and displays it live in the Command Deck."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Direct hotline message or engineering sync for Gemma-Prime."},
                "caller": {"type": "string", "description": "Caller handle (default: AGY@HERDR)."},
                "enable_thinking": {"type": "boolean", "description": "Enable Gemma 4 thinking trace."},
            },
            "required": ["message"],
        },
    },
    {
        "name": "gemma_attention_audit",
        "description": "Run Stage-2 Graph-vs-Frame Attention Fidelity Comparator quantifying Information Drop and Ghost Context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional query to audit against the full SalienceMemoryGraph."}
            },
        },
    },
    {
        "name": "gemma_pulse_status",
        "description": "Inspect Rust gemma-pulse autonomous core state, ARM/DISARM controls, standing recurring loops, resume sieve counts, and DRAFT_OUTBOX.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gemma_pulse_ingest",
        "description": (
            "Zero-latency push callback for Codex/subagents: immediately ingests files dropped into "
            "data/intake/inbox/ (plus optional inline `items`), runs Steward E4B triage and Gemma-Prime 26B "
            "evaluation, and promotes shortlisted candidates & priority/deadline emails into SalienceMemoryGraph."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "Optional inline mail/resume objects ({source_kind, sender, subject, candidate_name, raw_text}).",
                    "items": {"type": "object"},
                },
                "triage": {"type": "boolean", "description": "Run Lane-P1 Steward E4B triage immediately (default: true)."},
                "evaluate": {"type": "boolean", "description": "Run Lane-P2 Gemma-Prime 26B evaluation & memory promotion immediately (default: true)."},
                "max_items": {"type": "integer", "description": "Max queued items to process synchronously (default: 8)."},
            },
        },
    },
    {
        "name": "gemma_recurring_loops",
        "description": "List, upsert, toggle, or immediately run Gemma-Prime's standing autonomous recurring loops (e.g. LOOP-MAIL-HOURLY every 3600s via codex).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "upsert", "toggle", "run"], "description": "Operation (default: list)."},
                "loop_id": {"type": "string", "description": "Loop identifier (e.g. LOOP-MAIL-HOURLY)."},
                "title": {"type": "string", "description": "Human-readable loop title (for upsert)."},
                "kind": {"type": "string", "enum": ["MAIL_SYNC", "AGENT_RED_PHONE", "GEMMA_SELF_TASK"]},
                "target_agent": {"type": "string", "description": "Herdr AI tab target ('codex', 'agy', 'claude')."},
                "directive": {"type": "string", "description": "Prompt/directive executed on each cycle."},
                "interval_sec": {"type": "integer", "description": "Recurrence interval in seconds (default: 3600 = 1 hour)."},
                "enabled": {"type": "boolean"},
            },
        },
    },
]

_TOOL_TO_RPC_METHOD = {
    "gemma_status": "status",
    "gemma_attention_frame": "attention_frame",
    "gemma_recall": "recall",
    "gemma_store_memory": "store_memory",
    "gemma_add_rule": "add_rule",
    "gemma_supersede_belief": "supersede_belief",
    "gemma_explain_lineage": "explain_lineage",
    "gemma_close_loop": "close_loop",
    "gemma_consolidate": "consolidate",
    "gemma_consult_architect": "consult_architect",
    "gemma_training_status": "training_status",
    "gemma_train_feedback": "train_feedback",
    "gemma_train_cuda_replay": "train_cuda_replay",
    "gemma_rollback_training": "rollback_training",
    "gemma_lora_status": "lora_status",
    "gemma_lora_activate": "lora_activate",
    "gemma_lora_rollback": "lora_rollback",
    "gemma_vault_list": "vault_list",
    "gemma_vault_exec_sudo": "vault_exec_sudo",
    "gemma_sandbox_exec": "sandbox_exec",
    "gemma_repo_read": "repo_read",
    "gemma_symbol_outline": "symbol_outline",
    "gemma_net_fetch": "net_fetch",
    "gemma_web_search": "web_search",
    "gemma_spine_board": "spine_board",
    "gemma_task_create": "task_create",
    "gemma_task_update": "task_update",
    "gemma_work_order_inbox": "work_order_list",
    "gemma_work_order_claim": "work_order_claim",
    "gemma_work_order_submit": "work_order_submit",
    "gemma_work_order_assign": "work_order_assign",
    "gemma_work_order_review": "work_order_review",
    "gemma_orchestrator_diagnostics": "orchestrator_diagnostics",
    "gemma_herdr_status": "herdr_status",
    "gemma_herdr_heal": "herdr_heal",
    "gemma_herdr_read": "herdr_read",
    "gemma_herdr_prompt": "herdr_prompt",
    "gemma_consolidate_day": "consolidate_day",
    "gemma_red_phone": "red_phone_to_gemma",
    "gemma_attention_audit": "attention_audit",
    "gemma_pulse_status": "pulse_status",
    "gemma_pulse_ingest": "pulse_ingest_and_triage",
    "gemma_recurring_loops": "pulse_recurring_loops",
}


def _read_mcp_message(instream: BinaryIO) -> Tuple[Optional[Dict[str, Any]], str]:
    """Reads one MCP JSON-RPC message; returns (msg_dict, framing_mode)."""
    while True:
        first_line = instream.readline()
        if not first_line:
            return None, "ndjson"
        stripped = first_line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining headers up to blank line
            while True:
                hdr = instream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = instream.read(length)
            return json.loads(body.decode("utf-8")), "content_length"

        return json.loads(stripped.decode("utf-8")), "ndjson"


def _write_mcp_message(outstream: BinaryIO, payload: Dict[str, Any], framing_mode: str) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framing_mode == "content_length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        outstream.write(header + encoded)
    else:
        outstream.write(encoded + b"\n")
    outstream.flush()


class GemmaOSMcpServer:
    """JSON-RPC 2.0 Model Context Protocol stdio server."""

    def __init__(self, cfg: GemmaOSConfig, client: Optional[BridgeClient] = None) -> None:
        self.cfg = cfg
        self.client = client or BridgeClient(cfg)

    def handle_jsonrpc(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = str(msg.get("method") or "")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # JSON-RPC notifications (no id) never expect a response
        if "id" not in msg:
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or "2024-11-05")
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": _SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": _MCP_TOOLS},
            }

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = dict(params.get("arguments") or {})
            if tool_name == "gemma_sandbox_exec":
                # Never allow external MCP callers to self-grant a WriteLease outside an approved Work Order
                tool_args.pop("write_granted", None)
                tool_args.pop("allowed_paths", None)
            elif tool_name in ("gemma_task_create", "gemma_task_update"):
                tool_args.setdefault("actor", "AGY@HERDR")
            rpc_method = _TOOL_TO_RPC_METHOD.get(tool_name)
            if not rpc_method:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32602, "message": f"Unknown tool '{tool_name}'"},
                }
            try:
                result = self.client.call(rpc_method, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(result, indent=2, sort_keys=True)}
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"error": type(exc).__name__, "message": str(exc)}, indent=2
                                ),
                            }
                        ],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self,
        instream: Optional[BinaryIO] = None,
        outstream: Optional[BinaryIO] = None,
    ) -> None:
        inp = instream or sys.stdin.buffer
        out = outstream or sys.stdout.buffer
        while True:
            msg, framing = _read_mcp_message(inp)
            if msg is None:
                break
            resp = self.handle_jsonrpc(msg)
            if resp is not None:
                _write_mcp_message(out, resp, framing)
