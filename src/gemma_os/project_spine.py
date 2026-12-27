"""Relational Project/Repository Registry & AI PM Job Spine for GemmaOS.

Implements docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md:
- First-class `projects` registry auto-discovering local git repositories across
  `/home/robot` and `${GEMMA_OS_STORAGE_ROOT}` with live branch & HEAD SHA tracking.
- Structured `job_tasks` & `job_runs` Kanban/Job Spine (`BACKLOG`, `READY`,
  `IN_PROGRESS`, `VERIFYING`, `BLOCKED`, `DONE`) linked relationally to `project_id`,
  `parent_task_id`, and causal `memory_nodes`.
- Relational `project_memory_links` tying memories, rules, and architectural decisions
  directly to specific repositories.
"""

import json
import os
import re
import subprocess
import time
import uuid
from typing import Any, Dict, List, Optional

from .config import GemmaOSConfig
from .gates import GateViolationError, StorageBoundaryGate, SubagentWorkOrder, SubagentWorkOrderGate, WriteLease
from .memory_graph import SalienceMemoryGraph
from .vault import scrub_potential_secrets

TASK_STATES = ("BACKLOG", "READY", "IN_PROGRESS", "VERIFYING", "BLOCKED", "DONE")
TASK_PRIORITIES = ("P0_CRITICAL", "P1_HIGH", "P2_NORMAL", "P3_LOW")
TASK_ASSIGNEES = ("GEMMA_26B", "STEWARD_E4B", "FRONTIER_SUBAGENT", "OPERATOR")
WORK_ORDER_STATUSES = ("QUEUED", "CLAIMED", "SUBMITTED", "APPROVED", "CHANGES_REQUESTED")

_ASSIGNEE_ALIASES = {
    "AGY": "FRONTIER_SUBAGENT",
    "AGY_HERDR": "FRONTIER_SUBAGENT",
    "AGY@HERDR": "FRONTIER_SUBAGENT",
    "ANTIGRAVITY": "FRONTIER_SUBAGENT",
    "HERDR": "FRONTIER_SUBAGENT",
    "GEMMA": "GEMMA_26B",
    "GEMMA_PRIME": "GEMMA_26B",
    "GEMMA-PRIME": "GEMMA_26B",
    "STEWARD": "STEWARD_E4B",
    "ALAN": "OPERATOR",
}

_ASSIGNEE_DISPLAY = {
    "GEMMA_26B": "GEMMA-PRIME",
    "STEWARD_E4B": "STEWARD-E4B",
    "FRONTIER_SUBAGENT": "AGY@HERDR",
    "OPERATOR": "ALAN",
}


def normalize_task_assignee(raw: Optional[str]) -> str:
    token = (raw or "GEMMA_26B").strip().upper()
    return _ASSIGNEE_ALIASES.get(token, token)


def append_work_order_log(cfg: GemmaOSConfig, msg: str) -> None:
    gate = StorageBoundaryGate(cfg)
    os.makedirs(cfg.log_dir, exist_ok=True)
    log_path = os.path.join(cfg.log_dir, "work_orders.log")
    gate.assert_allowed_storage_path(log_path, purpose="write work_orders audit log")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    safe = scrub_potential_secrets(msg.replace("\n", " ")[:420])
    try:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] [SPINE] {safe}\n")
    except OSError:
        pass

_SPINE_DDL = """
CREATE TABLE IF NOT EXISTS projects (
    project_id       TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    repo_path        TEXT NOT NULL,
    default_branch   TEXT NOT NULL DEFAULT 'main',
    last_seen_branch TEXT,
    last_head_sha    TEXT,
    test_command     TEXT,
    status           TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','PAUSED','ARCHIVED')),
    summary          TEXT,
    updated_at_epoch REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS job_tasks (
    task_id            TEXT PRIMARY KEY,
    project_id         TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
    parent_task_id     TEXT REFERENCES job_tasks(task_id) ON DELETE SET NULL,
    title              TEXT NOT NULL,
    description        TEXT,
    state              TEXT NOT NULL DEFAULT 'READY' CHECK (state IN ('BACKLOG','READY','IN_PROGRESS','VERIFYING','BLOCKED','DONE')),
    priority           TEXT NOT NULL DEFAULT 'P1_HIGH' CHECK (priority IN ('P0_CRITICAL','P1_HIGH','P2_NORMAL','P3_LOW')),
    assignee           TEXT NOT NULL DEFAULT 'GEMMA_26B' CHECK (assignee IN ('GEMMA_26B','STEWARD_E4B','FRONTIER_SUBAGENT','OPERATOR')),
    linked_node_id     TEXT REFERENCES memory_nodes(node_id) ON DELETE SET NULL,
    acceptance_check   TEXT,
    last_artifact      TEXT,
    created_at_epoch   REAL NOT NULL,
    updated_at_epoch   REAL NOT NULL,
    completed_at_epoch REAL
);

CREATE INDEX IF NOT EXISTS idx_job_tasks_state_prio
    ON job_tasks(state, priority, updated_at_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_job_tasks_project
    ON job_tasks(project_id, state);

CREATE TABLE IF NOT EXISTS job_runs (
    run_id             TEXT PRIMARY KEY,
    task_id            TEXT NOT NULL REFERENCES job_tasks(task_id) ON DELETE CASCADE,
    actor              TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('RUNNING','SUCCEEDED','FAILED')),
    summary            TEXT,
    artifact_or_commit TEXT,
    started_at_epoch   REAL NOT NULL,
    finished_at_epoch  REAL
);

CREATE INDEX IF NOT EXISTS idx_job_runs_task
    ON job_runs(task_id, started_at_epoch DESC);

CREATE TABLE IF NOT EXISTS project_memory_links (
    project_id       TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    node_id          TEXT NOT NULL REFERENCES memory_nodes(node_id) ON DELETE CASCADE,
    relation         TEXT NOT NULL DEFAULT 'GROUNDED_IN',
    created_at_epoch REAL NOT NULL,
    PRIMARY KEY (project_id, node_id)
);

CREATE TABLE IF NOT EXISTS work_orders (
    work_order_id        TEXT PRIMARY KEY,
    task_id              TEXT NOT NULL REFERENCES job_tasks(task_id) ON DELETE CASCADE,
    project_id           TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
    repo_path            TEXT NOT NULL,
    git_branch_required  TEXT NOT NULL,
    objective            TEXT NOT NULL,
    allowed_paths_json   TEXT NOT NULL DEFAULT '[]',
    forbidden_paths_json TEXT NOT NULL DEFAULT '[".env","/tmp"]',
    acceptance_check     TEXT,
    status               TEXT NOT NULL DEFAULT 'QUEUED' CHECK (status IN ('QUEUED','CLAIMED','SUBMITTED','APPROVED','CHANGES_REQUESTED')),
    assigned_by          TEXT NOT NULL DEFAULT 'GEMMA-PRIME',
    claimed_by           TEXT,
    submission_summary   TEXT,
    commit_sha           TEXT,
    changed_paths_json   TEXT,
    supervisor_notes     TEXT,
    created_at_epoch     REAL NOT NULL,
    updated_at_epoch     REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_work_orders_task
    ON work_orders(task_id, updated_at_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_work_orders_status
    ON work_orders(status, updated_at_epoch DESC);
"""

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify_project_id(name: str) -> str:
    slug = _SLUG_RE.sub("_", name.strip().lower()).strip("_")
    return f"proj_{slug or 'workspace'}"


def _probe_git_branch_and_sha(repo_dir: str) -> tuple:
    branch = None
    sha = None
    try:
        b_out = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode("utf-8", errors="replace").strip()
        if b_out:
            branch = b_out
        s_out = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "--short=8", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode("utf-8", errors="replace").strip()
        if s_out:
            sha = s_out
    except (OSError, subprocess.SubprocessError):
        pass
    return branch, sha


class ProjectJobSpine:
    """Thread-safe Relational Project/Repo Registry & AI PM Job Spine sharing SalienceMemoryGraph SQLite WAL."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        graph: SalienceMemoryGraph,
        *,
        auto_scan_dirs: Optional[List[str]] = None,
    ) -> None:
        self.cfg = cfg
        self.graph = graph
        self.auto_scan_dirs = (
            list(auto_scan_dirs)
            if auto_scan_dirs is not None
            else [os.path.join(cfg.storage_root, "gemma-os")]
        )
        with self.graph._lock:
            self.graph._conn.executescript(_SPINE_DDL)
            self.graph._conn.commit()

    def upsert_project(
        self,
        *,
        name: str,
        repo_path: str,
        project_id: Optional[str] = None,
        default_branch: str = "main",
        test_command: Optional[str] = None,
        status: str = "ACTIVE",
        summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_name = scrub_potential_secrets(name.strip())
        if not clean_name:
            raise ValueError("Project 'name' cannot be empty")
        pid = (project_id or _slugify_project_id(clean_name)).strip()
        st = status.strip().upper()
        if st not in ("ACTIVE", "PAUSED", "ARCHIVED"):
            raise ValueError(f"Invalid project status '{status}'")

        real_repo = os.path.realpath(repo_path) if os.path.exists(repo_path) else os.path.abspath(repo_path)
        branch, sha = _probe_git_branch_and_sha(real_repo) if os.path.isdir(real_repo) else (None, None)
        now_ts = time.time()

        with self.graph._lock:
            self.graph._conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, repo_path, default_branch, last_seen_branch,
                    last_head_sha, test_command, status, summary, updated_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name = excluded.name,
                    repo_path = excluded.repo_path,
                    last_seen_branch = COALESCE(excluded.last_seen_branch, projects.last_seen_branch),
                    last_head_sha = COALESCE(excluded.last_head_sha, projects.last_head_sha),
                    test_command = COALESCE(excluded.test_command, projects.test_command),
                    status = excluded.status,
                    summary = COALESCE(excluded.summary, projects.summary),
                    updated_at_epoch = excluded.updated_at_epoch
                """,
                (
                    pid,
                    clean_name,
                    real_repo,
                    default_branch,
                    branch,
                    sha,
                    scrub_potential_secrets(test_command) if test_command else None,
                    st,
                    scrub_potential_secrets(summary) if summary else None,
                    now_ts,
                ),
            )
            self.graph._conn.commit()
            row = self.graph._conn.execute("SELECT * FROM projects WHERE project_id = ?", (pid,)).fetchone()
            return self._row_to_project(row)

    def scan_workspace_repos(self, roots: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Auto-discovers local git repositories across scan roots (deduplicated by realpath)."""
        target_roots = roots if roots is not None else self.auto_scan_dirs
        seen_real: set = set()
        discovered: List[Dict[str, Any]] = []

        for root in target_roots:
            if not root or not os.path.isdir(root):
                continue
            # Check root itself + 1st-level non-hidden children
            candidates = [root]
            try:
                for entry in sorted(os.listdir(root)):
                    if entry.startswith("."):
                        continue
                    candidates.append(os.path.join(root, entry))
            except OSError:
                pass

            for cand in candidates:
                if not os.path.isdir(cand):
                    continue
                real_c = os.path.realpath(cand)
                if real_c in seen_real:
                    continue
                if os.path.exists(os.path.join(real_c, ".git")):
                    seen_real.add(real_c)
                    base = os.path.basename(real_c)
                    test_cmd = None
                    if os.path.isfile(os.path.join(real_c, "scripts", "run_test.py")):
                        test_cmd = "python3 -B scripts/run_test.py --"
                    elif os.path.isdir(os.path.join(real_c, "tests")) and os.path.isfile(
                        os.path.join(real_c, "pyproject.toml")
                    ):
                        test_cmd = "python3 -B -m unittest discover -s tests -v"
                    proj = self.upsert_project(
                        name=base,
                        repo_path=real_c,
                        test_command=test_cmd,
                    )
                    discovered.append(proj)
        return discovered

    def list_projects(self, *, rescan: bool = False) -> List[Dict[str, Any]]:
        if rescan:
            self.scan_workspace_repos()
        with self.graph._lock:
            rows = self.graph._conn.execute(
                "SELECT * FROM projects ORDER BY status ASC, updated_at_epoch DESC, name ASC"
            ).fetchall()
            return [self._row_to_project(r) for r in rows]

    def _next_task_id_locked(self) -> str:
        rows = self.graph._conn.execute("SELECT task_id FROM job_tasks").fetchall()
        max_num = 0
        for r in rows:
            m = re.match(r"^TSK-(\d+)$", str(r["task_id"]))
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"TSK-{max_num + 1:03d}"

    def create_task(
        self,
        *,
        title: str,
        project_id: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        description: Optional[str] = None,
        state: str = "READY",
        priority: str = "P1_HIGH",
        assignee: str = "GEMMA_26B",
        linked_node_id: Optional[str] = None,
        acceptance_check: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_title = scrub_potential_secrets((title or "").strip())
        if not clean_title:
            raise ValueError("Task 'title' cannot be empty")
        st = (state or "READY").strip().upper()
        if st not in TASK_STATES:
            raise ValueError(f"Invalid task state '{state}'; expected {TASK_STATES}")
        prio = (priority or "P1_HIGH").strip().upper()
        if prio not in TASK_PRIORITIES:
            raise ValueError(f"Invalid task priority '{priority}'; expected {TASK_PRIORITIES}")
        who = normalize_task_assignee(assignee)
        if who not in TASK_ASSIGNEES:
            raise ValueError(f"Invalid task assignee '{assignee}'; expected {TASK_ASSIGNEES}")

        now_ts = time.time()
        comp_ts = now_ts if st == "DONE" else None

        with self.graph._lock:
            tid = (task_id or self._next_task_id_locked()).strip()
            eff_proj = project_id.strip() if (project_id and project_id.strip()) else None
            if eff_proj is not None:
                exists = self.graph._conn.execute(
                    "SELECT 1 FROM projects WHERE project_id = ?", (eff_proj,)
                ).fetchone()
                if not exists:
                    eff_proj = None

            self.graph._conn.execute(
                """
                INSERT INTO job_tasks (
                    task_id, project_id, parent_task_id, title, description,
                    state, priority, assignee, linked_node_id, acceptance_check,
                    created_at_epoch, updated_at_epoch, completed_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    eff_proj,
                    parent_task_id,
                    clean_title,
                    scrub_potential_secrets(description) if description else None,
                    st,
                    prio,
                    who,
                    linked_node_id,
                    scrub_potential_secrets(acceptance_check) if acceptance_check else None,
                    now_ts,
                    now_ts,
                    comp_ts,
                ),
            )
            self.graph._conn.commit()
            append_work_order_log(
                self.cfg,
                f"Created task {tid} [{st} | {prio} | {_ASSIGNEE_DISPLAY.get(who, who)}]: {clean_title}",
            )
            return self._fetch_enriched_task_locked(tid)

    def update_task(
        self,
        task_id: str,
        *,
        state: Optional[str] = None,
        priority: Optional[str] = None,
        assignee: Optional[str] = None,
        project_id: Optional[str] = None,
        title: Optional[str] = None,
        note: Optional[str] = None,
        artifact_or_commit: Optional[str] = None,
        actor: str = "GEMMA_26B",
    ) -> Dict[str, Any]:
        tid = (task_id or "").strip()
        if not tid:
            raise ValueError("'task_id' is required")
        now_ts = time.time()

        with self.graph._lock:
            cur = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            if cur is None:
                raise KeyError(f"Task '{tid}' not found in Job Spine")

            new_state = (state or cur["state"]).strip().upper()
            if new_state not in TASK_STATES:
                raise ValueError(f"Invalid task state '{new_state}'")
            new_prio = (priority or cur["priority"]).strip().upper()
            if new_prio not in TASK_PRIORITIES:
                raise ValueError(f"Invalid task priority '{new_prio}'")
            new_who = normalize_task_assignee(assignee) if assignee else str(cur["assignee"]).strip().upper()
            if new_who not in TASK_ASSIGNEES:
                raise ValueError(f"Invalid task assignee '{new_who}'")
            new_title = scrub_potential_secrets(title.strip()) if (title and title.strip()) else str(cur["title"])
            new_proj = project_id if project_id is not None else cur["project_id"]
            new_art = (
                scrub_potential_secrets(artifact_or_commit.strip())
                if (artifact_or_commit and artifact_or_commit.strip())
                else cur["last_artifact"]
            )
            comp_ts = now_ts if new_state == "DONE" else (None if new_state != "DONE" else cur["completed_at_epoch"])

            new_desc = cur["description"]
            if note and note.strip():
                safe_note = scrub_potential_secrets(note.strip())
                stamp = time.strftime("%H:%M:%S", time.localtime(now_ts))
                new_desc = f"{new_desc}\n[{stamp}] {safe_note}".strip() if new_desc else f"[{stamp}] {safe_note}"

            self.graph._conn.execute(
                """
                UPDATE job_tasks
                   SET state = ?,
                       priority = ?,
                       assignee = ?,
                       project_id = ?,
                       title = ?,
                       description = ?,
                       last_artifact = ?,
                       updated_at_epoch = ?,
                       completed_at_epoch = ?
                 WHERE task_id = ?
                """,
                (
                    new_state,
                    new_prio,
                    new_who,
                    new_proj,
                    new_title,
                    new_desc,
                    new_art,
                    now_ts,
                    comp_ts,
                    tid,
                ),
            )

            run_status = "SUCCEEDED" if new_state == "DONE" else ("FAILED" if new_state == "BLOCKED" else "RUNNING")
            run_id = f"run_{uuid.uuid4().hex[:10]}"
            self.graph._conn.execute(
                """
                INSERT INTO job_runs (
                    run_id, task_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    tid,
                    scrub_potential_secrets(actor)[:40],
                    run_status,
                    scrub_potential_secrets(note or f"State -> {new_state}")[:240],
                    new_art,
                    now_ts,
                    now_ts if run_status in ("SUCCEEDED", "FAILED") else None,
                ),
            )
            self.graph._conn.commit()

            append_work_order_log(
                self.cfg,
                f"{actor} updated {tid} -> state={new_state} assignee={_ASSIGNEE_DISPLAY.get(new_who, new_who)}"
                + (f" ({note[:140]})" if note else ""),
            )
            return self._fetch_enriched_task_locked(tid)

    def link_memory_to_project(
        self,
        project_id: str,
        node_id: str,
        relation: str = "GROUNDED_IN",
    ) -> Dict[str, Any]:
        with self.graph._lock:
            self.graph._conn.execute(
                """
                INSERT OR REPLACE INTO project_memory_links (project_id, node_id, relation, created_at_epoch)
                VALUES (?, ?, ?, ?)
                """,
                (project_id.strip(), node_id.strip(), relation.strip().upper(), time.time()),
            )
            self.graph._conn.commit()
        return {"ok": True, "project_id": project_id.strip(), "node_id": node_id.strip(), "relation": relation.strip().upper()}

    def list_tasks(
        self,
        *,
        project_id: Optional[str] = None,
        state: Optional[str] = None,
        include_done: bool = True,
        limit: int = 80,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if project_id and project_id.strip():
            clauses.append("t.project_id = ?")
            params.append(project_id.strip())
        if state and state.strip():
            clauses.append("t.state = ?")
            params.append(state.strip().upper())
        elif not include_done:
            clauses.append("t.state != 'DONE'")

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(200, int(limit))))

        with self.graph._lock:
            rows = self.graph._conn.execute(
                f"""
                SELECT t.*, p.name AS project_name, p.last_seen_branch AS project_branch
                  FROM job_tasks t
                  LEFT JOIN projects p ON p.project_id = t.project_id
                  {where_sql}
                 ORDER BY
                   CASE t.state
                     WHEN 'IN_PROGRESS' THEN 0
                     WHEN 'VERIFYING'   THEN 1
                     WHEN 'BLOCKED'     THEN 2
                     WHEN 'READY'       THEN 3
                     WHEN 'BACKLOG'     THEN 4
                     ELSE 5
                   END ASC,
                   t.priority ASC,
                   t.updated_at_epoch DESC
                 LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [self._enrich_task_row_locked(r) for r in rows]

    @property
    def work_orders_dir(self) -> str:
        return os.path.join(self.cfg.data_dir, "work_orders")

    @property
    def agy_inbox_path(self) -> str:
        return os.path.join(self.work_orders_dir, "AGY_INBOX.md")

    def _next_work_order_id_locked(self) -> str:
        rows = self.graph._conn.execute("SELECT work_order_id FROM work_orders").fetchall()
        max_num = 0
        for r in rows:
            m = re.match(r"^WO-(\d+)$", str(r["work_order_id"]))
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"WO-{max_num + 1:03d}"

    def _enrich_task_row_locked(self, row: Any) -> Dict[str, Any]:
        task = self._row_to_task(row)
        tid = task["task_id"]
        run_row = self.graph._conn.execute(
            """
            SELECT run_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
              FROM job_runs
             WHERE task_id = ?
             ORDER BY started_at_epoch DESC
             LIMIT 1
            """,
            (tid,),
        ).fetchone()
        if run_row is not None:
            task["latest_run"] = {
                "run_id": str(run_row["run_id"]),
                "actor": str(run_row["actor"]),
                "status": str(run_row["status"]),
                "summary": run_row["summary"],
                "artifact_or_commit": run_row["artifact_or_commit"],
                "started_at_epoch": float(run_row["started_at_epoch"]),
                "finished_at_epoch": float(run_row["finished_at_epoch"]) if run_row["finished_at_epoch"] is not None else None,
            }
        else:
            task["latest_run"] = None

        wo_row = self.graph._conn.execute(
            """
            SELECT * FROM work_orders
             WHERE task_id = ?
             ORDER BY updated_at_epoch DESC
             LIMIT 1
            """,
            (tid,),
        ).fetchone()
        task["work_order"] = self._row_to_work_order(wo_row) if wo_row is not None else None
        return task

    def _fetch_enriched_task_locked(self, tid: str) -> Dict[str, Any]:
        row = self.graph._conn.execute(
            """
            SELECT t.*, p.name AS project_name, p.last_seen_branch AS project_branch
              FROM job_tasks t
              LEFT JOIN projects p ON p.project_id = t.project_id
             WHERE t.task_id = ?
            """,
            (tid,),
        ).fetchone()
        return self._enrich_task_row_locked(row)

    @staticmethod
    def _row_to_work_order(row: Any) -> Dict[str, Any]:
        return {
            "work_order_id": str(row["work_order_id"]),
            "task_id": str(row["task_id"]),
            "project_id": row["project_id"],
            "repo_path": str(row["repo_path"]),
            "git_branch_required": str(row["git_branch_required"]),
            "objective": str(row["objective"]),
            "allowed_paths": json.loads(row["allowed_paths_json"] or "[]"),
            "forbidden_paths": json.loads(row["forbidden_paths_json"] or '[]'),
            "acceptance_check": row["acceptance_check"],
            "status": str(row["status"]),
            "assigned_by": str(row["assigned_by"]),
            "claimed_by": row["claimed_by"],
            "submission_summary": row["submission_summary"],
            "commit_sha": row["commit_sha"],
            "changed_paths": json.loads(row["changed_paths_json"] or "[]"),
            "supervisor_notes": row["supervisor_notes"],
            "created_at_epoch": float(row["created_at_epoch"]),
            "updated_at_epoch": float(row["updated_at_epoch"]),
        }

    def _sync_inbox_files_locked(self, updated_wo: Optional[Dict[str, Any]] = None) -> str:
        gate = StorageBoundaryGate(self.cfg)
        os.makedirs(self.work_orders_dir, exist_ok=True)
        gate.assert_allowed_storage_path(self.agy_inbox_path, purpose="write AGY_INBOX.md")

        if updated_wo is not None:
            wo_json_path = os.path.join(self.work_orders_dir, f"{updated_wo['work_order_id']}.json")
            gate.assert_allowed_storage_path(wo_json_path, purpose="write work order JSON")
            with open(wo_json_path, "w", encoding="utf-8") as jfh:
                json.dump(updated_wo, jfh, indent=2, sort_keys=True)

        rows = self.graph._conn.execute(
            """
            SELECT * FROM work_orders
             ORDER BY
               CASE status
                 WHEN 'CLAIMED'           THEN 0
                 WHEN 'CHANGES_REQUESTED' THEN 1
                 WHEN 'QUEUED'            THEN 2
                 WHEN 'SUBMITTED'         THEN 3
                 ELSE 4
               END ASC,
               updated_at_epoch DESC
             LIMIT 40
            """
        ).fetchall()
        orders = [self._row_to_work_order(r) for r in rows]

        lines: List[str] = [
            "# Gemma-Prime -> Antigravity (`herdr`) Manual-Read Work-Order Inbox",
            "",
            f"- **Updated:** `{time.strftime('%Y-%m-%d %H:%M:%S %Z')}`",
            "- **Protocol:** Manual-read cooperative queue (zero hidden background subprocesses).",
            "  1. **Claim** before editing (`gemma_work_order_claim` or `ProjectJobSpine.claim_work_order`) so `SPINE & PM` shows `IN_PROGRESS` under `AGY@HERDR`.",
            "  2. **Execute & Commit Atomically** inside `allowed_paths` on `git_branch_required` (commit liberally for each independent logic change; strictly use SSD `TMPDIR`).",
            "  3. **Progressive Outside Review (`codex` -> fix/commit -> `claude /review` -> fix/commit):** Test every reviewer assumption empirically with a grain of salt; commit Codex fixes BEFORE dispatching Claude so reviews stay progressive, never repetitive.",
            "  4. **Test Green, Push & Submit:** Run the full SSD test suite (and build if applicable), push only tested green iterations, and submit commit SHA + test summary (`gemma_work_order_submit`) -> `VERIFYING` for **Gemma-Prime** supervision.",
            "",
        ]
        active_orders = [o for o in orders if o["status"] != "APPROVED"]
        if not active_orders:
            lines.append("_No pending or active Work Orders in the queue._")
        else:
            for o in active_orders:
                stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(o["updated_at_epoch"]))
                allowed = ", ".join(f"`{p}`" for p in o["allowed_paths"]) if o["allowed_paths"] else "_repo-scoped_"
                lines.extend(
                    [
                        f"## `{o['work_order_id']}` (Task `{o['task_id']}`) — **{o['status']}**",
                        f"- **Assigned By:** `{o['assigned_by']}` | **Claimed By:** `{o['claimed_by'] or 'UNCLAIMED (awaiting manual read)'}` | **Updated:** `{stamp}`",
                        f"- **Repository:** `{o['repo_path']}` (Required Branch: `{o['git_branch_required']}`)",
                        f"- **Allowed Paths:** {allowed}",
                        f"- **Objective:** {o['objective']}",
                    ]
                )
                if o.get("acceptance_check"):
                    lines.append(f"- **Acceptance / Test Check:** `{o['acceptance_check']}`")
                if o.get("supervisor_notes"):
                    lines.append(f"- **Gemma-Prime Supervisor Notes:** {o['supervisor_notes']}")
                if o.get("submission_summary"):
                    lines.append(
                        f"- **Latest Submission (`{o.get('commit_sha') or 'uncommitted'}`):** {o['submission_summary']}"
                    )
                lines.append("")

        tmp_md = f"{self.agy_inbox_path}.{os.getpid()}.tmp"
        with open(tmp_md, "w", encoding="utf-8") as mfh:
            mfh.write("\n".join(lines).rstrip() + "\n")
        os.replace(tmp_md, self.agy_inbox_path)
        return self.agy_inbox_path

    def _resolve_work_order_row_locked(self, wo_or_task_id: str) -> Any:
        key = (wo_or_task_id or "").strip().upper()
        if not key:
            raise ValueError("work_order_id or task_id is required")
        row = self.graph._conn.execute(
            "SELECT * FROM work_orders WHERE UPPER(work_order_id) = ?", (key,)
        ).fetchone()
        if row is not None:
            return row
        row = self.graph._conn.execute(
            "SELECT * FROM work_orders WHERE UPPER(task_id) = ? ORDER BY updated_at_epoch DESC LIMIT 1",
            (key,),
        ).fetchone()
        if row is None:
            raise KeyError(f"No Work Order found matching '{wo_or_task_id}'")
        return row

    def assign_work_order(
        self,
        *,
        objective: Optional[str] = None,
        task_id: Optional[str] = None,
        title: Optional[str] = None,
        project_id: Optional[str] = None,
        allowed_paths: Optional[List[str]] = None,
        git_branch_required: Optional[str] = None,
        acceptance_check: Optional[str] = None,
        priority: str = "P1_HIGH",
        assigned_by: str = "GEMMA-PRIME",
    ) -> Dict[str, Any]:
        """Queues a bounded Work Order for manual read by AGY@HERDR (stays READY until claimed)."""
        now_ts = time.time()
        with self.graph._lock:
            t_row = None
            if task_id and task_id.strip():
                t_row = self.graph._conn.execute(
                    "SELECT * FROM job_tasks WHERE task_id = ?", (task_id.strip().upper(),)
                ).fetchone()
                if t_row is None:
                    raise KeyError(f"Task '{task_id}' not found")

            eff_obj = scrub_potential_secrets(
                (objective or (t_row["description"] if t_row and t_row["description"] else "") or (title or (t_row["title"] if t_row else ""))).strip()
            )
            if not eff_obj:
                raise ValueError("Work Order 'objective' (or 'title') cannot be empty")

            eff_proj_id = (project_id or (t_row["project_id"] if t_row else None) or "proj_gemma_os").strip()
            p_row = self.graph._conn.execute(
                "SELECT * FROM projects WHERE project_id = ?", (eff_proj_id,)
            ).fetchone()
            repo_path = (
                str(p_row["repo_path"])
                if p_row is not None
                else os.path.join(self.cfg.storage_root, "gemma-os")
            )
            cur_branch, _ = _probe_git_branch_and_sha(repo_path) if os.path.isdir(repo_path) else (None, None)
            req_branch = (git_branch_required or "").strip()
            if not req_branch:
                if not self.cfg.block_main_branch_push:
                    req_branch = cur_branch if (cur_branch and cur_branch != "HEAD") else "main"
                elif cur_branch and cur_branch not in ("main", "master", "HEAD"):
                    req_branch = cur_branch
                else:
                    req_branch = "feat/agy-work-order"
            if self.cfg.block_main_branch_push and req_branch in ("main", "master"):
                raise GateViolationError("Work Orders cannot target protected branch 'main'/'master'")

            eff_check = scrub_potential_secrets(
                (
                    acceptance_check
                    or (t_row["acceptance_check"] if t_row and t_row["acceptance_check"] else None)
                    or (p_row["test_command"] if p_row and p_row["test_command"] else None)
                    or "python3 -B -m unittest discover -s tests"
                ).strip()
            )
            clean_allowed = [str(p).strip() for p in (allowed_paths or ["src/", "tests/", "docs/", "scripts/"]) if str(p).strip()]
            forbidden = [".env", "/tmp", "data/vault.aes256gcm", "data/.vault.key"]

            if t_row is None:
                eff_title = scrub_potential_secrets((title or eff_obj[:110]).strip())
                created_task = self.create_task(
                    title=eff_title,
                    project_id=eff_proj_id if p_row is not None else None,
                    description=eff_obj,
                    state="READY",
                    priority=priority,
                    assignee="FRONTIER_SUBAGENT",
                    acceptance_check=eff_check,
                )
                tid = created_task["task_id"]
            else:
                tid = str(t_row["task_id"])
                self.graph._conn.execute(
                    """
                    UPDATE job_tasks
                       SET assignee = 'FRONTIER_SUBAGENT',
                           state = CASE WHEN state = 'IN_PROGRESS' THEN 'READY' ELSE state END,
                           acceptance_check = COALESCE(?, acceptance_check),
                           updated_at_epoch = ?
                     WHERE task_id = ?
                    """,
                    (eff_check, now_ts, tid),
                )

            wo_id = self._next_work_order_id_locked()
            self.graph._conn.execute(
                """
                INSERT INTO work_orders (
                    work_order_id, task_id, project_id, repo_path, git_branch_required,
                    objective, allowed_paths_json, forbidden_paths_json, acceptance_check,
                    status, assigned_by, claimed_by, created_at_epoch, updated_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, NULL, ?, ?)
                """,
                (
                    wo_id,
                    tid,
                    eff_proj_id if p_row is not None else None,
                    repo_path,
                    req_branch,
                    eff_obj,
                    json.dumps(clean_allowed),
                    json.dumps(forbidden),
                    eff_check,
                    scrub_potential_secrets(assigned_by)[:40],
                    now_ts,
                    now_ts,
                ),
            )
            run_id = f"run_{uuid.uuid4().hex[:10]}"
            self.graph._conn.execute(
                """
                INSERT INTO job_runs (
                    run_id, task_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
                ) VALUES (?, ?, ?, 'SUCCEEDED', ?, ?, ?, ?)
                """,
                (
                    run_id,
                    tid,
                    scrub_potential_secrets(assigned_by)[:40],
                    f"Queued {wo_id} -> AGY@HERDR (manual read in AGY_INBOX.md)",
                    wo_id,
                    now_ts,
                    now_ts,
                ),
            )
            self.graph._conn.commit()

            wo_row = self.graph._conn.execute(
                "SELECT * FROM work_orders WHERE work_order_id = ?", (wo_id,)
            ).fetchone()
            wo_dict = self._row_to_work_order(wo_row)
            inbox_path = self._sync_inbox_files_locked(wo_dict)
            task_dict = self._fetch_enriched_task_locked(tid)

        append_work_order_log(
            self.cfg,
            f"{assigned_by} queued {wo_id} ({tid} -> AGY@HERDR) [READY / AWAITING MANUAL READ]: {eff_obj[:140]}",
        )
        return {
            "ok": True,
            "work_order": wo_dict,
            "task": task_dict,
            "inbox_path": inbox_path,
        }

    def list_work_orders(
        self,
        *,
        status: Optional[str] = None,
        include_approved: bool = False,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if status and status.strip():
            clauses.append("status = ?")
            params.append(status.strip().upper())
        elif not include_approved:
            clauses.append("status != 'APPROVED'")
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        with self.graph._lock:
            rows = self.graph._conn.execute(
                f"SELECT * FROM work_orders {where_sql} ORDER BY updated_at_epoch DESC LIMIT 50",
                tuple(params),
            ).fetchall()
            orders = [self._row_to_work_order(r) for r in rows]
            if not os.path.isfile(self.agy_inbox_path):
                self._sync_inbox_files_locked()
        return {
            "ok": True,
            "inbox_path": self.agy_inbox_path,
            "count": len(orders),
            "work_orders": orders,
        }

    def claim_work_order(
        self,
        work_order_or_task_id: str,
        *,
        claimed_by: str = "AGY@HERDR",
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Marks a queued Work Order CLAIMED by AGY@HERDR and transitions task to IN_PROGRESS."""
        now_ts = time.time()
        who_claim = scrub_potential_secrets((claimed_by or "AGY@HERDR").strip())[:48]
        with self.graph._lock:
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo_id = str(wo_row["work_order_id"])
            tid = str(wo_row["task_id"])
            self.graph._conn.execute(
                """
                UPDATE work_orders
                   SET status = 'CLAIMED',
                       claimed_by = ?,
                       updated_at_epoch = ?
                 WHERE work_order_id = ?
                """,
                (who_claim, now_ts, wo_id),
            )
            self.graph._conn.execute(
                """
                UPDATE job_tasks
                   SET state = 'IN_PROGRESS',
                       assignee = 'FRONTIER_SUBAGENT',
                       last_artifact = ?,
                       updated_at_epoch = ?
                 WHERE task_id = ?
                """,
                (wo_id, now_ts, tid),
            )
            summary = f"Claimed {wo_id} in herdr" + (f": {scrub_potential_secrets(note)}" if note else "")
            self.graph._conn.execute(
                """
                INSERT INTO job_runs (
                    run_id, task_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
                ) VALUES (?, ?, ?, 'RUNNING', ?, ?, ?, NULL)
                """,
                (f"run_{uuid.uuid4().hex[:10]}", tid, who_claim, summary[:240], wo_id, now_ts),
            )
            self.graph._conn.commit()
            updated_wo = self._row_to_work_order(
                self.graph._conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (wo_id,)).fetchone()
            )
            self._sync_inbox_files_locked(updated_wo)
            task_dict = self._fetch_enriched_task_locked(tid)

        append_work_order_log(self.cfg, f"{who_claim} CLAIMED {wo_id} ({tid}) -> IN_PROGRESS")
        return {"ok": True, "work_order": updated_wo, "task": task_dict}

    def submit_work_order(
        self,
        work_order_or_task_id: str,
        *,
        summary: str,
        commit_sha: Optional[str] = None,
        changed_paths: Optional[List[str]] = None,
        actor: str = "AGY@HERDR",
    ) -> Dict[str, Any]:
        """Submits completed AGY@HERDR coding work -> VERIFYING for Gemma-Prime supervision."""
        clean_sum = scrub_potential_secrets((summary or "").strip())
        if not clean_sum:
            raise ValueError("Submission 'summary' is required")
        now_ts = time.time()
        who = scrub_potential_secrets((actor or "AGY@HERDR").strip())[:48]

        with self.graph._lock:
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo_id = str(wo_row["work_order_id"])
            tid = str(wo_row["task_id"])
            repo_path = str(wo_row["repo_path"])

        eff_sha = (commit_sha or "").strip() or None
        eff_paths: List[str] = [str(p).strip() for p in (changed_paths or []) if str(p).strip()]
        if os.path.isdir(repo_path):
            if not eff_sha:
                _, eff_sha = _probe_git_branch_and_sha(repo_path)
            if not eff_paths and eff_sha:
                try:
                    out = subprocess.check_output(
                        ["git", "-C", repo_path, "show", "--name-only", "--pretty=format:", eff_sha],
                        stderr=subprocess.DEVNULL,
                        timeout=2.5,
                    ).decode("utf-8", errors="replace")
                    eff_paths = [ln.strip() for ln in out.splitlines() if ln.strip()]
                except (OSError, subprocess.SubprocessError):
                    pass

        with self.graph._lock:
            self.graph._conn.execute(
                """
                UPDATE work_orders
                   SET status = 'SUBMITTED',
                       claimed_by = COALESCE(claimed_by, ?),
                       submission_summary = ?,
                       commit_sha = ?,
                       changed_paths_json = ?,
                       updated_at_epoch = ?
                 WHERE work_order_id = ?
                """,
                (who, clean_sum, eff_sha, json.dumps(eff_paths), now_ts, wo_id),
            )
            self.graph._conn.execute(
                """
                UPDATE job_tasks
                   SET state = 'VERIFYING',
                       last_artifact = COALESCE(?, ?),
                       updated_at_epoch = ?
                 WHERE task_id = ?
                """,
                (eff_sha, wo_id, now_ts, tid),
            )
            self.graph._conn.execute(
                """
                INSERT INTO job_runs (
                    run_id, task_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
                ) VALUES (?, ?, ?, 'RUNNING', ?, ?, ?, ?)
                """,
                (
                    f"run_{uuid.uuid4().hex[:10]}",
                    tid,
                    who,
                    f"Submitted {wo_id} for Gemma-Prime supervision: {clean_sum}"[:240],
                    eff_sha or wo_id,
                    now_ts,
                    now_ts,
                ),
            )
            self.graph._conn.commit()
            updated_wo = self._row_to_work_order(
                self.graph._conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (wo_id,)).fetchone()
            )
            self._sync_inbox_files_locked(updated_wo)
            task_dict = self._fetch_enriched_task_locked(tid)

        append_work_order_log(
            self.cfg,
            f"{who} SUBMITTED {wo_id} ({tid}, commit={eff_sha or 'working-tree'}, files={len(eff_paths)}) "
            f"-> VERIFYING: {clean_sum[:130]}",
        )
        return {"ok": True, "work_order": updated_wo, "task": task_dict}

    def review_work_order(
        self,
        work_order_or_task_id: str,
        *,
        decision: str,
        notes: str = "",
        reviewer: str = "GEMMA-PRIME",
    ) -> Dict[str, Any]:
        """Gemma-Prime supervisor review: checks SubagentWorkOrderGate diff/branch rules and approves or requests changes."""
        verdict = (decision or "").strip().upper()
        if verdict in ("APPROVE", "APPROVED", "DONE", "PASS"):
            want_approve = True
        elif verdict in ("REQUEST_CHANGES", "CHANGES_REQUESTED", "REJECT", "REVISE"):
            want_approve = False
        else:
            raise ValueError("decision must be 'APPROVE' or 'REQUEST_CHANGES'")

        now_ts = time.time()
        clean_notes = scrub_potential_secrets((notes or "").strip())
        who_rev = scrub_potential_secrets((reviewer or "GEMMA-PRIME").strip())[:48]

        with self.graph._lock:
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo = self._row_to_work_order(wo_row)

        repo_path = wo["repo_path"]
        active_branch, _ = _probe_git_branch_and_sha(repo_path) if os.path.isdir(repo_path) else (wo["git_branch_required"], None)
        gate_ok = True
        gate_err = ""
        if want_approve:
            gate = SubagentWorkOrderGate(self.cfg)
            order_obj = SubagentWorkOrder(
                work_order_id=wo["work_order_id"],
                issued_by_frame_id="spine_supervision",
                objective=wo["objective"],
                git_branch_required=wo["git_branch_required"],
                repo_root=repo_path,
                write_lease=WriteLease(
                    lease_id=f"lease_{wo['work_order_id']}",
                    repo_root=repo_path,
                    allowed_paths=list(wo["allowed_paths"]),
                    forbidden_paths=list(wo["forbidden_paths"]),
                    granted=True,
                ),
            )
            try:
                gate.verify_returned_changes(
                    order_obj,
                    changed_paths=list(wo["changed_paths"]),
                    active_branch=active_branch,
                )
            except GateViolationError as exc:
                gate_ok = False
                gate_err = str(exc)

        final_approved = bool(want_approve and gate_ok)
        new_wo_status = "APPROVED" if final_approved else "CHANGES_REQUESTED"
        new_task_state = "DONE" if final_approved else "READY"
        eff_notes = clean_notes
        if not gate_ok:
            eff_notes = f"[GATE BLOCKED: {gate_err}] {clean_notes}".strip()

        with self.graph._lock:
            tid = wo["task_id"]
            wo_id = wo["work_order_id"]
            self.graph._conn.execute(
                """
                UPDATE work_orders
                   SET status = ?,
                       supervisor_notes = ?,
                       updated_at_epoch = ?
                 WHERE work_order_id = ?
                """,
                (new_wo_status, eff_notes, now_ts, wo_id),
            )
            self.graph._conn.execute(
                """
                UPDATE job_tasks
                   SET state = ?,
                       updated_at_epoch = ?,
                       completed_at_epoch = ?
                 WHERE task_id = ?
                """,
                (new_task_state, now_ts, now_ts if final_approved else None, tid),
            )
            self.graph._conn.execute(
                """
                INSERT INTO job_runs (
                    run_id, task_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"run_{uuid.uuid4().hex[:10]}",
                    tid,
                    who_rev,
                    "SUCCEEDED" if final_approved else "FAILED",
                    f"Supervisor {new_wo_status} {wo_id}: {eff_notes or 'Verified'}"[:240],
                    wo.get("commit_sha") or wo_id,
                    now_ts,
                    now_ts,
                ),
            )
            self.graph._conn.commit()
            updated_wo = self._row_to_work_order(
                self.graph._conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (wo_id,)).fetchone()
            )
            self._sync_inbox_files_locked(updated_wo)
            task_dict = self._fetch_enriched_task_locked(tid)

        append_work_order_log(
            self.cfg,
            f"{who_rev} supervised {wo['work_order_id']} ({wo['task_id']}) -> {new_wo_status} "
            f"(task={new_task_state}): {eff_notes[:140] or 'Verified clean'}",
        )
        return {
            "ok": True,
            "approved": final_approved,
            "gate_passed": gate_ok,
            "gate_error": gate_err or None,
            "work_order": updated_wo,
            "task": task_dict,
        }

    def get_board_snapshot(self, *, project_id: Optional[str] = None) -> Dict[str, Any]:
        projects = self.list_projects(rescan=False)
        tasks = self.list_tasks(project_id=project_id, include_done=True, limit=100)
        counts: Dict[str, int] = {s: 0 for s in TASK_STATES}
        for t in tasks:
            st = str(t["state"])
            counts[st] = counts.get(st, 0) + 1
        active_focus = [
            {
                "task_id": t["task_id"],
                "project": t.get("project_name") or t.get("project_id") or "global",
                "state": t["state"],
                "priority": t["priority"],
                "assignee": t["assignee_label"],
                "work_order_id": (t.get("work_order") or {}).get("work_order_id"),
                "work_order_status": (t.get("work_order") or {}).get("status"),
                "claimed_by": (t.get("work_order") or {}).get("claimed_by"),
                "title": t["title"],
            }
            for t in tasks
            if t["state"] in ("IN_PROGRESS", "VERIFYING", "BLOCKED", "READY")
        ][:8]
        wo_snap = self.list_work_orders(include_approved=False)
        pending_supervision = [
            w for w in wo_snap["work_orders"] if w["status"] == "SUBMITTED"
        ]
        queued_for_agy = [
            w for w in wo_snap["work_orders"] if w["status"] in ("QUEUED", "CHANGES_REQUESTED")
        ]
        return {
            "projects": projects,
            "tasks": tasks,
            "work_orders": wo_snap["work_orders"],
            "agy_inbox_path": self.agy_inbox_path,
            "pending_supervision": pending_supervision,
            "queued_for_agy": queued_for_agy,
            "counts_by_state": counts,
            "active_count": sum(v for k, v in counts.items() if k != "DONE"),
            "done_count": counts.get("DONE", 0),
            "active_focus": active_focus,
        }

    @staticmethod
    def _row_to_project(row: Any) -> Dict[str, Any]:
        return {
            "project_id": str(row["project_id"]),
            "name": str(row["name"]),
            "repo_path": str(row["repo_path"]),
            "default_branch": str(row["default_branch"]),
            "last_seen_branch": row["last_seen_branch"],
            "last_head_sha": row["last_head_sha"],
            "test_command": row["test_command"],
            "status": str(row["status"]),
            "summary": row["summary"],
            "updated_at_epoch": float(row["updated_at_epoch"]),
        }

    @staticmethod
    def _row_to_task(row: Any) -> Dict[str, Any]:
        keys = set(row.keys())
        raw_who = str(row["assignee"])
        return {
            "task_id": str(row["task_id"]),
            "project_id": row["project_id"],
            "project_name": row["project_name"] if "project_name" in keys else None,
            "project_branch": row["project_branch"] if "project_branch" in keys else None,
            "parent_task_id": row["parent_task_id"],
            "title": str(row["title"]),
            "description": row["description"],
            "state": str(row["state"]),
            "priority": str(row["priority"]),
            "assignee": raw_who,
            "assignee_label": _ASSIGNEE_DISPLAY.get(raw_who, raw_who),
            "linked_node_id": row["linked_node_id"],
            "acceptance_check": row["acceptance_check"],
            "last_artifact": row["last_artifact"],
            "created_at_epoch": float(row["created_at_epoch"]),
            "updated_at_epoch": float(row["updated_at_epoch"]),
            "completed_at_epoch": float(row["completed_at_epoch"]) if row["completed_at_epoch"] is not None else None,
        }
