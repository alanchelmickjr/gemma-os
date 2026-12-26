"""Built-in Read-Only GemmaOS Diagnostic MCP Stdio Server (`gemma_diag`).

Provides Gemma-Prime's OutboundMcpClientHub (`mcp_list` / `mcp_call`) with an
out-of-the-box JSON-RPC 2.0 stdio MCP server strictly scoped to `gemma-os`:
- `sqlite_graph_stats`: Read-only SQLite WAL graph, dialogue stream, Job Spine,
  and plasticity table telemetry.
- `git_branch_health`: Live `gemma-os` branch, HEAD SHA, working-tree cleanliness,
  and recent commit log.
- `ssd_storage_audit`: Verified SSD free/total capacity, `TMPDIR` boundary check
  (`R-001`), and `data/` + `logs/` footprint summary.
"""

import json
import os
import sqlite3
import subprocess
import sys
import time
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from .config import GemmaOSConfig
from .mcp_server import _read_mcp_message, _write_mcp_message
from .vault import scrub_potential_secrets

_DIAG_SERVER_INFO = {
    "name": "gemma-os-diag",
    "version": "0.1.0",
}

_DIAG_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "sqlite_graph_stats",
        "description": (
            "Read-only telemetry of GemmaOS's SQLite WAL memory graph: node counts by kind "
            "and priority tier, causal edges, dialogue turns, Job Spine task states, and plasticity steps."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "git_branch_health",
        "description": (
            "Inspect the gemma-os git repository branch, short HEAD SHA, working-tree modified count, "
            "and latest commits."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_limit": {
                    "type": "integer",
                    "description": "Number of recent commits to return (1-15, default: 5).",
                }
            },
        },
    },
    {
        "name": "ssd_storage_audit",
        "description": (
            "Verify SSD filesystem free capacity, R-001 TMPDIR boundary compliance, "
            "and gemma-os data/log directory sizes."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _resolve_gemma_os_repo_root(cfg: GemmaOSConfig) -> str:
    candidate = os.path.join(cfg.storage_root, "gemma-os")
    if os.path.isdir(os.path.join(candidate, ".git")):
        return os.path.realpath(candidate)
    pkg_repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    return pkg_repo


def _dir_footprint(path: str) -> Dict[str, int]:
    files = 0
    total_bytes = 0
    if not os.path.isdir(path):
        return {"file_count": 0, "total_bytes": 0}
    for root, _, filenames in os.walk(path):
        for fname in filenames:
            fpath = os.path.join(root, fname)
            try:
                if not os.path.islink(fpath):
                    total_bytes += os.path.getsize(fpath)
                    files += 1
            except OSError:
                continue
    return {"file_count": files, "total_bytes": total_bytes}


def collect_sqlite_graph_stats(cfg: GemmaOSConfig) -> Dict[str, Any]:
    db_path = cfg.memory_graph_db_path
    wal_path = f"{db_path}-wal"
    if not os.path.isfile(db_path):
        return {
            "db_exists": False,
            "db_path": db_path,
            "checked_at_epoch": time.time(),
        }

    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=3.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        nodes_by_kind: Dict[str, int] = {}
        nodes_by_priority: Dict[str, int] = {}
        active_rules = 0
        open_loops = 0
        if "memory_nodes" in tables:
            for r in conn.execute(
                "SELECT kind, detail_json FROM memory_nodes WHERE status NOT IN ('SUPERSEDED', 'PRUNED')"
            ):
                k = str(r["kind"])
                nodes_by_kind[k] = nodes_by_kind.get(k, 0) + 1
                prio = "EPISODIC_STANDARD"
                if r["detail_json"]:
                    try:
                        prio = str(json.loads(r["detail_json"]).get("priority") or prio)
                    except (ValueError, TypeError):
                        pass
                nodes_by_priority[prio] = nodes_by_priority.get(prio, 0) + 1
            active_rules = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memory_nodes WHERE kind='RULE' AND status='ACTIVE'"
                ).fetchone()[0]
            )
            open_loops = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memory_nodes WHERE status='OPEN_LOOP'"
                ).fetchone()[0]
            )

        edge_count = (
            int(conn.execute("SELECT COUNT(*) FROM causal_edges").fetchone()[0])
            if "causal_edges" in tables
            else 0
        )
        turn_count = (
            int(conn.execute("SELECT COUNT(*) FROM temporal_dialogue_stream").fetchone()[0])
            if "temporal_dialogue_stream" in tables
            else 0
        )
        consolidation_candidates = (
            int(conn.execute("SELECT COUNT(*) FROM consolidation_candidates").fetchone()[0])
            if "consolidation_candidates" in tables
            else 0
        )
        tasks_by_state: Dict[str, int] = {}
        if "job_tasks" in tables:
            for r in conn.execute("SELECT state, COUNT(*) AS cnt FROM job_tasks GROUP BY state"):
                tasks_by_state[str(r["state"])] = int(r["cnt"])

        work_orders_by_status: Dict[str, int] = {}
        if "work_orders" in tables:
            for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM work_orders GROUP BY status"):
                work_orders_by_status[str(r["status"])] = int(r["cnt"])

        plasticity: Dict[str, Any] = {}
        if "learned_parameters" in tables:
            prow = conn.execute(
                "SELECT version, step_count, ema_loss FROM learned_parameters LIMIT 1"
            ).fetchone()
            if prow is not None:
                plasticity = {
                    "version": int(prow["version"]),
                    "step_count": int(prow["step_count"]),
                    "ema_loss": round(float(prow["ema_loss"]), 6),
                }
    finally:
        conn.close()

    return {
        "db_exists": True,
        "db_path": db_path,
        "db_bytes": os.path.getsize(db_path),
        "wal_bytes": os.path.getsize(wal_path) if os.path.isfile(wal_path) else 0,
        "nodes_by_kind": nodes_by_kind,
        "nodes_by_priority": nodes_by_priority,
        "active_rules": active_rules,
        "open_loops": open_loops,
        "edge_count": edge_count,
        "dialogue_turns": turn_count,
        "consolidation_candidates": consolidation_candidates,
        "tasks_by_state": tasks_by_state,
        "work_orders_by_status": work_orders_by_status,
        "plasticity": plasticity,
        "checked_at_epoch": time.time(),
    }


def collect_git_branch_health(cfg: GemmaOSConfig, *, log_limit: int = 5) -> Dict[str, Any]:
    repo_root = _resolve_gemma_os_repo_root(cfg)
    limit = max(1, min(15, int(log_limit)))
    if not os.path.exists(os.path.join(repo_root, ".git")):
        return {"ok": False, "repo_root": repo_root, "error": "gemma-os .git directory not found"}

    def _git(args: List[str]) -> str:
        out = subprocess.check_output(
            ["git", "-C", repo_root] + args,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        return scrub_potential_secrets(out.decode("utf-8", errors="replace").strip())

    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    head_sha = _git(["rev-parse", "--short=8", "HEAD"])
    porcelain = _git(["status", "--porcelain"])
    dirty_lines = [ln for ln in porcelain.splitlines() if ln.strip()]
    commits = [ln for ln in _git(["log", f"-n{limit}", "--oneline"]).splitlines() if ln.strip()]

    return {
        "ok": True,
        "repo_root": repo_root,
        "branch": branch,
        "head_sha": head_sha,
        "clean_working_tree": len(dirty_lines) == 0,
        "modified_entry_count": len(dirty_lines),
        "recent_commits": commits,
        "checked_at_epoch": time.time(),
    }


def collect_ssd_storage_audit(cfg: GemmaOSConfig) -> Dict[str, Any]:
    storage_real = os.path.realpath(cfg.storage_root)
    tmpdir_env = os.environ.get("TMPDIR", "")
    tmp_real = os.path.realpath(tmpdir_env) if tmpdir_env else ""
    ssd_compliant = bool(
        tmp_real
        and (tmp_real == storage_real or tmp_real.startswith(storage_real.rstrip(os.sep) + os.sep))
    )

    total_gib = 0.0
    avail_gib = 0.0
    if os.path.isdir(storage_real):
        st = os.statvfs(storage_real)
        total_gib = round((st.f_blocks * st.f_frsize) / float(1024 ** 3), 2)
        avail_gib = round((st.f_bavail * st.f_frsize) / float(1024 ** 3), 2)

    return {
        "storage_root": storage_real,
        "storage_mounted": os.path.isdir(storage_real),
        "total_gib": total_gib,
        "avail_gib": avail_gib,
        "tmpdir": tmpdir_env,
        "ssd_boundary_compliant": ssd_compliant,
        "data_dir_footprint": _dir_footprint(cfg.data_dir),
        "log_dir_footprint": _dir_footprint(cfg.log_dir),
        "checked_at_epoch": time.time(),
    }


class BuiltinDiagMcpServer:
    """Read-only JSON-RPC 2.0 MCP stdio server for local gemma-os diagnostics."""

    def __init__(self, cfg: Optional[GemmaOSConfig] = None) -> None:
        self.cfg = cfg or GemmaOSConfig.from_env()

    def handle_jsonrpc(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if "id" not in msg:
            return None
        msg_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}

        if method == "initialize":
            proto = str(params.get("protocolVersion") or "2024-11-05")
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": _DIAG_SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": _DIAG_TOOLS}}

        if method == "tools/call":
            tname = str(params.get("name") or "").strip()
            targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                if tname == "sqlite_graph_stats":
                    payload = collect_sqlite_graph_stats(self.cfg)
                elif tname == "git_branch_health":
                    payload = collect_git_branch_health(
                        self.cfg, log_limit=int(targs.get("log_limit", 5))
                    )
                elif tname == "ssd_storage_audit":
                    payload = collect_ssd_storage_audit(self.cfg)
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {"code": -32602, "message": f"Unknown diagnostic tool '{tname}'"},
                    }
                safe_txt = scrub_potential_secrets(json.dumps(payload, indent=2, sort_keys=True))
                safe_obj = json.loads(safe_txt)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": safe_txt}],
                        "structuredContent": safe_obj,
                        "isError": False,
                    },
                }
            except Exception as exc:
                err_txt = scrub_potential_secrets(str(exc))
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": err_txt}],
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


def main() -> int:
    BuiltinDiagMcpServer().serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
