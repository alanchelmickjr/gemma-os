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

import os
import re
import subprocess
import time
import uuid
from typing import Any, Dict, List, Optional

from .config import GemmaOSConfig
from .memory_graph import SalienceMemoryGraph
from .vault import scrub_potential_secrets

TASK_STATES = ("BACKLOG", "READY", "IN_PROGRESS", "VERIFYING", "BLOCKED", "DONE")
TASK_PRIORITIES = ("P0_CRITICAL", "P1_HIGH", "P2_NORMAL", "P3_LOW")
TASK_ASSIGNEES = ("GEMMA_26B", "STEWARD_E4B", "FRONTIER_SUBAGENT", "OPERATOR")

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
            else [os.path.expanduser("~"), cfg.storage_root]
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
        who = (assignee or "GEMMA_26B").strip().upper()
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
            row = self.graph._conn.execute(
                """
                SELECT t.*, p.name AS project_name, p.last_seen_branch AS project_branch
                  FROM job_tasks t
                  LEFT JOIN projects p ON p.project_id = t.project_id
                 WHERE t.task_id = ?
                """,
                (tid,),
            ).fetchone()
            return self._row_to_task(row)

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
            new_who = (assignee or cur["assignee"]).strip().upper()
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

            row = self.graph._conn.execute(
                """
                SELECT t.*, p.name AS project_name, p.last_seen_branch AS project_branch
                  FROM job_tasks t
                  LEFT JOIN projects p ON p.project_id = t.project_id
                 WHERE t.task_id = ?
                """,
                (tid,),
            ).fetchone()
            return self._row_to_task(row)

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
            return [self._row_to_task(r) for r in rows]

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
                "assignee": t["assignee"],
                "title": t["title"],
            }
            for t in tasks
            if t["state"] in ("IN_PROGRESS", "VERIFYING", "BLOCKED", "READY")
        ][:8]
        return {
            "projects": projects,
            "tasks": tasks,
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
            "assignee": str(row["assignee"]),
            "linked_node_id": row["linked_node_id"],
            "acceptance_check": row["acceptance_check"],
            "last_artifact": row["last_artifact"],
            "created_at_epoch": float(row["created_at_epoch"]),
            "updated_at_epoch": float(row["updated_at_epoch"]),
            "completed_at_epoch": float(row["completed_at_epoch"]) if row["completed_at_epoch"] is not None else None,
        }
