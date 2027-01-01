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

import contextlib
import json
import os
import re
import subprocess
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

from . import agent_pen
from .config import GemmaOSConfig
from .gates import GateViolationError, StorageBoundaryGate, SubagentWorkOrder, SubagentWorkOrderGate, WriteLease
from .memory_graph import SalienceMemoryGraph
from .pm_evidence import EvidenceSteward, digest, git, repository_head, submitted_diff, run_check
from .vault import scrub_potential_secrets

TASK_STATES = ("BACKLOG", "READY", "IN_PROGRESS", "VERIFYING", "BLOCKED", "DONE")
TASK_PRIORITIES = ("P0_CRITICAL", "P1_HIGH", "P2_NORMAL", "P3_LOW")
TASK_ASSIGNEES = ("GEMMA_26B", "STEWARD_E4B", "FRONTIER_SUBAGENT", "OPERATOR")
DEFAULT_DECISION = "Do the cited requirements support this coding task, scope and acceptance check? Identify blockers."
WORK_ORDER_STATUSES = ("QUEUED", "CLAIMED", "SUBMITTED", "APPROVED", "CHANGES_REQUESTED", "CANCELLED")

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
CREATE TABLE IF NOT EXISTS pm_documents (
    ref TEXT PRIMARY KEY, url TEXT NOT NULL, body TEXT NOT NULL, retrieved_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pm_calls (
    call_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES job_tasks(task_id),
    work_order_id TEXT,
    attempt_id TEXT,
    stage TEXT NOT NULL,
    generation INTEGER NOT NULL,
    target TEXT NOT NULL,
    pane TEXT,
    revision TEXT NOT NULL,
    prompt TEXT NOT NULL,
    state TEXT NOT NULL,
    reply TEXT,
    updated REAL NOT NULL,
    UNIQUE (task_id, generation, stage)
);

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

CREATE TABLE IF NOT EXISTS task_attempts (
    attempt_id             TEXT PRIMARY KEY,
    task_id                TEXT NOT NULL REFERENCES job_tasks(task_id) ON DELETE CASCADE,
    work_order_id          TEXT,
    owner                  TEXT NOT NULL,
    lease_token            TEXT NOT NULL,
    lease_expires_epoch    REAL NOT NULL,
    status                 TEXT NOT NULL CHECK (status IN ('ACTIVE','SUBMITTED','VERIFIED','FAILED','EXPIRED','SUPERSEDED')),
    context_snapshot_json  TEXT,
    artifact_sha           TEXT,
    verification_cmd       TEXT,
    verification_exit_code INTEGER,
    verification_output    TEXT,
    created_at_epoch       REAL NOT NULL,
    updated_at_epoch       REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_task_attempts_task
    ON task_attempts(task_id, updated_at_epoch DESC);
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
        self.steward = EvidenceSteward(graph)
        self.graph = graph
        self.auto_scan_dirs = (
            list(auto_scan_dirs)
            if auto_scan_dirs is not None
            else [os.path.join(cfg.storage_root, "gemma-os")]
        )
        with self.graph._lock:
            self.graph._conn.executescript(_SPINE_DDL)
            call_cols = {r["name"] for r in self.graph._conn.execute("PRAGMA table_info(pm_calls)")}
            for column in ("claim_hash", "tab_label", "terminal_id"):
                if column not in call_cols:
                    self.graph._conn.execute(f"ALTER TABLE pm_calls ADD COLUMN {column} TEXT")
            jt_cols = {
                str(r["name"])
                for r in self.graph._conn.execute("PRAGMA table_info(job_tasks)").fetchall()
            }
            for col_name, col_ddl in (
                ("evidence_json", "TEXT"),
                ("decision_question", "TEXT"),
                ("generation", "INTEGER NOT NULL DEFAULT 0"),
                ("dependency_hold", "INTEGER NOT NULL DEFAULT 0"),
                ("depends_on_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("lease_owner", "TEXT"),
                ("lease_token", "TEXT"),
                ("lease_expires_epoch", "REAL NOT NULL DEFAULT 0.0"),
                ("active_attempt_id", "TEXT"),
            ):
                if col_name not in jt_cols:
                    self.graph._conn.execute(f"ALTER TABLE job_tasks ADD COLUMN {col_name} {col_ddl}")
            wo_cols = {
                str(r["name"])
                for r in self.graph._conn.execute("PRAGMA table_info(work_orders)").fetchall()
            }
            for col_name, col_ddl in (
                ("cancelled_at", "REAL"),
                ("base_sha", "TEXT"),
                ("attempt_id", "TEXT"),
                ("lease_token", "TEXT"),
                ("context_snapshot_json", "TEXT"),
            ):
                if col_name not in wo_cols:
                    self.graph._conn.execute(f"ALTER TABLE work_orders ADD COLUMN {col_name} {col_ddl}")
            self.graph._conn.commit()

    @contextlib.contextmanager
    def _immediate_tx(self) -> Iterator[None]:
        """Acquires both the in-process RLock and SQLite WAL cross-process BEGIN IMMEDIATE write lock."""
        with self.graph._lock:
            started_tx = not self.graph._conn.in_transaction
            if started_tx:
                self.graph._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                if started_tx and self.graph._conn.in_transaction:
                    self.graph._conn.commit()
            except Exception:
                if started_tx and self.graph._conn.in_transaction:
                    self.graph._conn.rollback()
                raise

    def _normalize_depends_on_locked(self, task_id: str, depends_on: Optional[List[str]]) -> List[str]:
        if not depends_on:
            return []
        cleaned: List[str] = []
        seen: set = set()
        for raw in depends_on:
            dep = str(raw or "").strip().upper()
            if not dep or dep in seen:
                continue
            if dep == task_id:
                raise ValueError(f"Task '{task_id}' cannot depend on itself")
            row = self.graph._conn.execute("SELECT task_id FROM job_tasks WHERE task_id = ?", (dep,)).fetchone()
            if row is None:
                raise KeyError(f"Prerequisite task '{dep}' not found in Job Spine")
            seen.add(dep)
            cleaned.append(dep)
        # DFS cycle check across depends_on graph
        adj: Dict[str, List[str]] = {}
        for r in self.graph._conn.execute("SELECT task_id, depends_on_json FROM job_tasks").fetchall():
            adj[str(r["task_id"])] = json.loads(r["depends_on_json"] or "[]")
        adj[task_id] = list(cleaned)
        stack = list(cleaned)
        visited: set = set()
        while stack:
            cur = stack.pop()
            if cur == task_id:
                raise ValueError(f"Dependency cycle detected involving task '{task_id}'")
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adj.get(cur, []))
        return cleaned

    def _check_schedule(self, tid, parent, deps):
        # Each epic waits on its children. A dependency must never point back up that chain.
        edges = {tid: set(deps)}
        rows = self.graph._conn.execute("SELECT task_id,parent_task_id,depends_on_json FROM job_tasks").fetchall()
        for task_id, old_parent, old_deps in rows:
            if task_id != tid:
                edges[task_id] = set(json.loads(old_deps))
        for task_id, old_parent, _ in rows:
            if old_parent and task_id != tid:
                edges.setdefault(old_parent, set()).add(task_id)
        if parent:
            edges.setdefault(parent, set()).add(tid)
        stack, visited = list(edges[tid]), set()
        while stack:
            node = stack.pop()
            if node == tid:
                raise GateViolationError("A prerequisite would make an epic wait on itself")
            if node not in visited:
                visited.add(node)
                stack.extend(edges.get(node, ()))

    def _unfinished_prerequisites_locked(self, depends_on_ids: List[str]) -> List[str]:
        unmet: List[str] = []
        for dep in depends_on_ids:
            r = self.graph._conn.execute("SELECT state FROM job_tasks WHERE task_id = ?", (dep,)).fetchone()
            if r is None or str(r["state"]) != "DONE":
                unmet.append(dep)
        return unmet

    def _auto_unblock_dependents_locked(self, completed_tid: str, now_ts: float) -> List[str]:
        """Promotes BLOCKED tasks whose depends_on prerequisites are all DONE -> READY (never touches BACKLOG)."""
        unblocked: List[str] = []
        rows = self.graph._conn.execute(
            "SELECT task_id, depends_on_json FROM job_tasks WHERE state = 'BLOCKED' AND dependency_hold=1"
        ).fetchall()
        for r in rows:
            deps = json.loads(r["depends_on_json"] or "[]")
            if completed_tid in deps and not self._unfinished_prerequisites_locked(deps):
                cand_id = str(r["task_id"])
                self.graph._conn.execute(
                    "UPDATE job_tasks SET state = 'READY', dependency_hold=0, updated_at_epoch = ? WHERE task_id = ?",
                    (now_ts, cand_id),
                )
                unblocked.append(cand_id)
        return unblocked

    def _check_parent(self, tid, parent, project_id):
        seen = {tid}
        while parent:
            if parent in seen:
                raise ValueError("Epic parent cycle")
            seen.add(parent)
            row = self.graph._conn.execute(
                "SELECT * FROM job_tasks WHERE task_id=?", (parent,)).fetchone()
            if not row or row["project_id"] != project_id or row["state"] == "DONE":
                raise GateViolationError("Parent must be an open task in the same project")
            parent = row["parent_task_id"]

    def _assert_eligible(self, task):
        self._check_parent(task["task_id"], task["parent_task_id"], task["project_id"])
        parent = task["parent_task_id"]
        while parent:
            row = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id=?", (parent,)).fetchone()
            if row["state"] not in ("READY", "IN_PROGRESS"):
                raise GateViolationError(f"Parent {parent} is on hold")
            parent = row["parent_task_id"]
        project = self.graph._conn.execute(
            "SELECT * FROM projects WHERE project_id=?", (task["project_id"],)).fetchone()
        if not project or project["status"] != "ACTIVE":
            raise GateViolationError("An active registered project is required")
        if self._unfinished_prerequisites_locked(json.loads(task["depends_on_json"])):
            raise GateViolationError("Unfinished prerequisites")
        if not self.steward.current(task):
            raise GateViolationError("Missing or stale task evidence. Recheck the source before dispatch")
        return self._assert_safe_repo_path(project["repo_path"])

    def _assert_done_gate_locked(self, row, *, reviewed=False, operator=False, rollup=False):
        tid = row["task_id"]
        if self._unfinished_prerequisites_locked(json.loads(row["depends_on_json"])):
            raise GateViolationError(f"{tid} has unfinished prerequisites")
        db = self.graph._conn
        if db.execute("SELECT 1 FROM job_tasks WHERE parent_task_id=? AND state!='DONE'", (tid,)).fetchone():
            raise GateViolationError(f"{tid} has open children")
        if reviewed or rollup:
            self._assert_eligible(row)
            return
        if (not operator or row["assignee"] != "OPERATOR" or row["acceptance_check"] or
                db.execute("SELECT 1 FROM work_orders WHERE task_id=?", (tid,)).fetchone()):
            raise GateViolationError("Coding tasks require independent review and a verified attempt")

    def _finish_runs(self, tid, ok, now):
        self.graph._conn.execute(
            "UPDATE job_runs SET status=?,finished_at_epoch=COALESCE(finished_at_epoch,?) "
            "WHERE task_id=? AND status='RUNNING'",
            ("SUCCEEDED" if ok else "FAILED", now, tid))

    def _reblock(self, tid, now):
        db = self.graph._conn
        rows = db.execute("SELECT * FROM job_tasks WHERE state IN ('READY','VERIFYING','IN_PROGRESS','DONE')").fetchall()
        for row in rows:
            if tid not in json.loads(row["depends_on_json"]):
                continue
            if row["state"] != "READY":
                raise GateViolationError(f"Pause or reopen dependent {row['task_id']} first")
            db.execute("UPDATE job_tasks SET state='BLOCKED',dependency_hold=1,updated_at_epoch=?,"
                       "generation=generation+1 WHERE task_id=?", (now, row["task_id"]))

    def _assert_safe_repo_path(self, repo_path: str) -> str:
        raw = (repo_path or "").strip()
        if not raw:
            raise ValueError("Project 'repo_path' cannot be empty")
        abs_p = os.path.abspath(raw)
        if os.path.exists(abs_p):
            real_p = os.path.realpath(abs_p)
        else:
            parent_real = os.path.realpath(os.path.dirname(abs_p))
            real_p = os.path.join(parent_real, os.path.basename(abs_p))

        forbidden_tokens = ("vault.aes256gcm", ".vault.key", "gos.sock", "codex_home_backup")
        for cand in (abs_p, real_p):
            parts = cand.split(os.sep)
            for tok in forbidden_tokens:
                if tok in parts or os.path.basename(cand) == tok:
                    raise GateViolationError(f"Project repo_path '{repo_path}' touches protected credential boundary")

        data_real = os.path.realpath(self.cfg.data_dir)
        if real_p == data_real or real_p.startswith(data_real.rstrip(os.sep) + os.sep):
            raise GateViolationError(f"Project repo_path '{repo_path}' cannot point inside GemmaOS data_dir")

        host_home = os.path.abspath(os.path.expanduser("~"))
        host_home_real = os.path.realpath(host_home)
        for home_base in {host_home, host_home_real}:
            hp = home_base.rstrip(os.sep) + os.sep
            for cand in (abs_p, real_p):
                if cand == home_base:
                    raise GateViolationError(f"Project repo_path '{repo_path}' must be a specific repository subdirectory")
                if cand.startswith(hp):
                    first_seg = cand[len(hp) :].split(os.sep, 1)[0]
                    if first_seg.startswith("."):
                        raise GateViolationError(f"Project repo_path '{repo_path}' blocked: hidden dot-directory")

        for sys_prefix in ("/etc", "/root", "/proc", "/sys", "/dev", "/tmp", "/var", "/boot", "/usr", "/bin", "/sbin"):
            if real_p == sys_prefix or real_p.startswith(sys_prefix + os.sep):
                raise GateViolationError(f"Project repo_path '{repo_path}' blocked: restricted system path '{sys_prefix}'")

        storage_real = os.path.realpath(self.cfg.storage_root)
        in_storage = real_p == storage_real or real_p.startswith(storage_real.rstrip(os.sep) + os.sep)
        in_home_repo = False
        for home_base in {host_home, host_home_real}:
            hp = home_base.rstrip(os.sep) + os.sep
            if abs_p.startswith(hp):
                first_seg = abs_p[len(hp) :].split(os.sep, 1)[0]
                if first_seg and not first_seg.startswith("."):
                    in_home_repo = True
        if not (in_storage or in_home_repo):
            raise GateViolationError(
                f"Project repo_path '{repo_path}' is outside authorized SSD storage_root or workspace directories"
            )
        return real_p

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

        real_repo = self._assert_safe_repo_path(repo_path)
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
                    with self.graph._lock:
                        existing = self.graph._conn.execute(
                            "SELECT * FROM projects WHERE repo_path=? OR project_id=? ORDER BY repo_path=? DESC LIMIT 1",
                            (real_c, _slugify_project_id(base), real_c)).fetchone()
                        if existing and existing["repo_path"] != real_c:
                            continue
                    proj = self.upsert_project(
                        name=existing["name"] if existing else base,
                        project_id=existing["project_id"] if existing else None,
                        status=existing["status"] if existing else "ACTIVE",
                        repo_path=real_c,
                        test_command=existing["test_command"] if existing else test_cmd,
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
        depends_on: Optional[List[str]] = None,
        description: Optional[str] = None,
        state: str = "READY",
        priority: str = "P1_HIGH",
        assignee: str = "GEMMA_26B",
        linked_node_id: Optional[str] = None,
        acceptance_check: Optional[str] = None,
        last_artifact: Optional[str] = None,
        task_id: Optional[str] = None,
        actor: str = "GEMMA_26B",
        source_ref: Optional[str] = None,
        decision_question: Optional[str] = None,
        operator: bool = False,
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

        with self._immediate_tx():
            tid = (task_id or self._next_task_id_locked()).strip().upper()
            eff_parent = parent_task_id.strip().upper() if (parent_task_id and parent_task_id.strip()) else None
            eff_proj = (project_id or "").strip() or None
            self._check_parent(tid, eff_parent, eff_proj)
            deps_clean = self._normalize_depends_on_locked(tid, depends_on)
            self._check_schedule(tid, eff_parent, deps_clean)
            unmet_deps = self._unfinished_prerequisites_locked(deps_clean)
            description = scrub_potential_secrets((description or "").strip()) or None
            acceptance_check = scrub_potential_secrets((acceptance_check or "").strip()) or None
            evidence = self.steward.task_evidence(
                eff_proj, clean_title, description, acceptance_check, source_ref, confirmed=operator)
            if who == "FRONTIER_SUBAGENT" and not operator and not (decision_question or "").strip():
                decision_question = DEFAULT_DECISION
            if st in ("DONE", "VERIFYING", "IN_PROGRESS"):
                raise GateViolationError("Start with a proposal or a ready task, then claim it")
            if st == "READY" and not evidence and not (operator and who == "OPERATOR"):
                st = "BACKLOG"
            dep_hold = st == "READY" and bool(unmet_deps)
            if dep_hold:
                st = "BLOCKED"

            self.graph._conn.execute(
                """
                INSERT INTO job_tasks (
                    evidence_json, decision_question, dependency_hold,
                    task_id, project_id, parent_task_id, depends_on_json, title, description,
                    state, priority, assignee, linked_node_id, acceptance_check, last_artifact,
                    created_at_epoch, updated_at_epoch, completed_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    json.dumps(evidence) if evidence else None,
                    scrub_potential_secrets((decision_question or "").strip())[:600] or None,
                    int(dep_hold),
                    tid,
                    eff_proj,
                    eff_parent,
                    json.dumps(deps_clean),
                    clean_title,
                    scrub_potential_secrets(description) if description else None,
                    st,
                    prio,
                    who,
                    linked_node_id,
                    scrub_potential_secrets(acceptance_check) if acceptance_check else None,
                    scrub_potential_secrets(last_artifact) if last_artifact and operator else None,
                    now_ts,
                    now_ts,
                    None,
                ),
            )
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
        parent_task_id: Optional[str] = None,
        depends_on: Optional[List[str]] = None,
        description: Optional[str] = None,
        acceptance_check: Optional[str] = None,
        title: Optional[str] = None,
        note: Optional[str] = None,
        artifact_or_commit: Optional[str] = None,
        lease_token: Optional[str] = None,
        actor: str = "GEMMA_26B",
        source_ref: Optional[str] = None,
        decision_question: Optional[str] = None,
        operator: bool = False,
    ) -> Dict[str, Any]:
        tid = (task_id or "").strip().upper()
        if not tid:
            raise ValueError("'task_id' is required")
        now_ts = time.time()

        with self._immediate_tx():
            cur = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            if cur is None:
                raise KeyError(f"Task '{tid}' not found in Job Spine")

            actor_up = (actor or "").strip().upper()
            cur_tok = cur["lease_token"]
            cur_exp = float(cur["lease_expires_epoch"] or 0.0)
            cur_owner = str(cur["lease_owner"] or "").strip()
            if lease_token is not None and cur_tok and lease_token != cur_tok:
                raise GateViolationError(f"Stale lease_token rejected on {tid} (expected active owner '{cur_owner}')")
            if (
                cur_tok
                and cur_exp > now_ts
                and cur_owner
                and actor_up not in ("ALAN", "OPERATOR", "GEMMA_26B", "GEMMA-PRIME", cur_owner.upper())
            ):
                raise GateViolationError(f"Task {tid} is actively leased by '{cur_owner}'; foreign write fenced")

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
            new_parent = (
                (parent_task_id.strip().upper() or None)
                if parent_task_id is not None
                else cur["parent_task_id"]
            )
            if new_parent != cur["parent_task_id"] or new_proj != cur["project_id"] or new_state != "DONE":
                self._check_parent(tid, new_parent, new_proj)
            deps_clean = (
                self._normalize_depends_on_locked(tid, depends_on)
                if depends_on is not None
                else json.loads(cur["depends_on_json"] or "[]")
            )
            self._check_schedule(tid, new_parent, deps_clean)
            was_done = str(cur["state"] or "").strip().upper() == "DONE"
            transitioning_to_done = new_state == "DONE" and not was_done
            reopening_from_done = was_done and new_state != "DONE"

            new_art = (
                scrub_potential_secrets(artifact_or_commit.strip())
                if (artifact_or_commit and artifact_or_commit.strip())
                else cur["last_artifact"]
            )
            new_check = (
                scrub_potential_secrets(acceptance_check.strip())
                if (acceptance_check and acceptance_check.strip())
                else cur["acceptance_check"]
            )
            check_changed = str(new_check or "").strip() != str(cur["acceptance_check"] or "").strip()

            if reopening_from_done or check_changed:
                self.graph._conn.execute(
                    "UPDATE task_attempts SET status = 'SUPERSEDED', updated_at_epoch = ? WHERE task_id = ? AND status = 'VERIFIED'",
                    (now_ts, tid),
                )

            new_desc = scrub_potential_secrets(description.strip()) if description is not None else cur["description"]
            db = self.graph._conn
            new_question = (scrub_potential_secrets(decision_question.strip())[:600]
                            if decision_question is not None else cur["decision_question"])
            brief_changed = (check_changed or new_desc != cur["description"] or new_title != cur["title"]
                            or new_proj != cur["project_id"] or new_parent != cur["parent_task_id"]
                            or deps_clean != json.loads(cur["depends_on_json"])
                            or new_who != cur["assignee"] or source_ref is not None)
            if new_who == "FRONTIER_SUBAGENT" and not new_question and brief_changed and not operator:
                new_question = DEFAULT_DECISION
            if not operator and cur["decision_question"] and new_question != cur["decision_question"]:
                raise GateViolationError("An open architectural decision can only be replaced by the operator")
            spec_changed = brief_changed or new_question != cur["decision_question"]
            has_order = db.execute("SELECT 1 FROM work_orders WHERE task_id=? AND cancelled_at IS NULL AND status!='APPROVED'", (tid,)).fetchone()
            if not operator and (reopening_from_done or
                    (cur["assignee"] == "OPERATOR" and (spec_changed or new_state != cur["state"]))):
                raise GateViolationError("Use the dashboard to reopen or revise operator work")
            if not operator and artifact_or_commit:
                raise GateViolationError("An artifact is recorded by verified submission")
            if spec_changed and (has_order or (was_done and not reopening_from_done)):
                raise GateViolationError("Cannot edit an open contract or a completed specification")
            if transitioning_to_done:
                if spec_changed:
                    raise GateViolationError("Do not edit the task during completion")
                self._assert_done_gate_locked(cur, operator=operator)
            if reopening_from_done:
                self._reblock(tid, now_ts)
            if new_state in ("IN_PROGRESS", "VERIFYING") and new_state != cur["state"]:
                if not (operator and new_who == "OPERATOR" and new_state == "IN_PROGRESS"):
                    raise GateViolationError("Claim work through its lease")
            if cur["state"] in ("IN_PROGRESS", "VERIFYING") and (spec_changed or new_state != cur["state"]) and not operator:
                raise GateViolationError("A model cannot reset active work")
            if cur["state"] == "VERIFYING" and new_state != cur["state"]:
                raise GateViolationError("Review the submitted work order")
            if has_order and not operator and new_state != cur["state"]:
                raise GateViolationError("Only the operator can hold or resume assigned work")
            if cur["state"] == "BLOCKED" and not cur["dependency_hold"] and not operator and new_state != "BLOCKED":
                raise GateViolationError("Operator hold")
            evidence = json.loads(cur["evidence_json"] or "null")
            if brief_changed or (operator and state == "READY" and not has_order):
                evidence = self.steward.task_evidence(new_proj, new_title, new_desc, new_check,
                                                     source_ref, confirmed=operator)
            if new_state == "READY" and not evidence and not (operator and new_who == "OPERATOR"):
                raise GateViolationError("READY requires a sourced description and an executable check")
            unmet_deps = self._unfinished_prerequisites_locked(deps_clean)
            dep_hold = cur["dependency_hold"] if state is None else 0
            if new_state == "READY" and unmet_deps:
                new_state, dep_hold = "BLOCKED", 1
            if new_state in ("IN_PROGRESS", "VERIFYING") and unmet_deps:
                raise GateViolationError("Unfinished prerequisite")
            comp_ts = (cur["completed_at_epoch"] or now_ts) if new_state == "DONE" else None
            bump = int(spec_changed or reopening_from_done or new_state != cur["state"])
            db.execute("UPDATE job_tasks SET evidence_json=?,decision_question=?,dependency_hold=?,"
                       "generation=generation+? WHERE task_id=?",
                       (json.dumps(evidence) if evidence else None, new_question, dep_hold, bump, tid))
            revoke_lease = new_state in ("BACKLOG", "READY", "BLOCKED")
            clear_lease = revoke_lease or new_state == "DONE"
            clear_active_att = revoke_lease or reopening_from_done
            revoked_wos: List[str] = []
            if revoke_lease:
                self.graph._conn.execute(
                    "UPDATE task_attempts SET status = 'SUPERSEDED', updated_at_epoch = ? WHERE task_id = ? AND status = 'ACTIVE'",
                    (now_ts, tid),
                )
                claimed_wo_rows = self.graph._conn.execute(
                    "SELECT work_order_id FROM work_orders WHERE task_id = ? AND status = 'CLAIMED'",
                    (tid,),
                ).fetchall()
                revoked_wos = [str(r["work_order_id"]) for r in claimed_wo_rows]
                if revoked_wos:
                    self.graph._conn.execute(
                        """
                        UPDATE work_orders
                           SET status = 'QUEUED',
                               claimed_by = NULL,
                               lease_token = NULL,
                               attempt_id = NULL,
                               updated_at_epoch = ?
                         WHERE task_id = ? AND status = 'CLAIMED'
                        """,
                        (now_ts, tid),
                    )

            self.graph._conn.execute(
                """
                UPDATE job_tasks
                   SET state = ?,
                       priority = ?,
                       assignee = ?,
                       project_id = ?,
                       parent_task_id = ?,
                       depends_on_json = ?,
                       title = ?,
                       description = ?,
                       acceptance_check = ?,
                       last_artifact = ?,
                       lease_owner = CASE WHEN ? THEN NULL ELSE lease_owner END,
                       lease_token = CASE WHEN ? THEN NULL ELSE lease_token END,
                       lease_expires_epoch = CASE WHEN ? THEN 0.0 ELSE lease_expires_epoch END,
                       active_attempt_id = CASE WHEN ? THEN NULL ELSE active_attempt_id END,
                       updated_at_epoch = ?,
                       completed_at_epoch = ?
                 WHERE task_id = ?
                """,
                (
                    new_state,
                    new_prio,
                    new_who,
                    new_proj,
                    new_parent,
                    json.dumps(deps_clean),
                    new_title,
                    new_desc,
                    new_check,
                    new_art,
                    1 if clear_lease else 0,
                    1 if clear_lease else 0,
                    1 if clear_lease else 0,
                    1 if clear_active_att else 0,
                    now_ts,
                    comp_ts,
                    tid,
                ),
            )
            if transitioning_to_done:
                self._auto_unblock_dependents_locked(tid, now_ts)
            for r_wo_id in revoked_wos:
                r_wo_row = self.graph._conn.execute(
                    "SELECT * FROM work_orders WHERE work_order_id = ?", (r_wo_id,)
                ).fetchone()
                if r_wo_row is not None:
                    self._sync_inbox_files_locked(self._row_to_work_order(r_wo_row))

            if new_state != "IN_PROGRESS":
                self._finish_runs(tid, new_state == "DONE", now_ts)
            run_status = "RUNNING" if new_state == "IN_PROGRESS" else "SUCCEEDED"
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
        sub_rows = self.graph._conn.execute(
            "SELECT task_id FROM job_tasks WHERE parent_task_id = ? ORDER BY task_id ASC",
            (tid,),
        ).fetchall()
        task["pm_calls"] = [dict(r) for r in self.graph._conn.execute(
            "SELECT call_id,stage,target,tab_label,state,reply,revision,updated FROM pm_calls "
            "WHERE task_id=? AND generation=? ORDER BY updated DESC", (tid, row["generation"]))]
        task["subtask_ids"] = [str(sr["task_id"]) for sr in sub_rows]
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
        keys = set(row.keys())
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
            "status": "CANCELLED" if row["cancelled_at"] is not None else str(row["status"]),
            "assigned_by": str(row["assigned_by"]),
            "claimed_by": row["claimed_by"],
            "attempt_id": row["attempt_id"] if "attempt_id" in keys else None,
            "base_sha": row["base_sha"],
            "context_snapshot": json.loads(row["context_snapshot_json"]) if ("context_snapshot_json" in keys and row["context_snapshot_json"]) else None,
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
            "  1. Use gemma_work_order_claim with work_order_id and the private claim_key in the current AGY brief.",
            "     The dashboard can issue a manual brief. Do not publish the key or lease token.",
            "  2. **Execute & Commit Atomically** inside `allowed_paths` on `git_branch_required` (commit liberally for each independent logic change; strictly use SSD `TMPDIR`).",
            "  3. Test on SSD and commit on local main. Never push. Submit the SHA, summary and claim lease_token.",
            "  4. Gemma coordinates independent code review, scope/drift checks (plus optional verification) and bwrap acceptance. Reclaim to revise.",
            "",
        ]
        active_orders = [o for o in orders if o["status"] not in ("APPROVED", "CANCELLED")]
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
        """Queue exactly one work order from an approved, immutable brief."""
        now_ts = time.time()
        db = self.graph._conn
        with self._immediate_tx():
            if not task_id:
                raise GateViolationError("Create and source a task before assignment")
            tid = task_id.strip().upper()
            task = db.execute("SELECT * FROM job_tasks WHERE task_id=?", (tid,)).fetchone()
            if not task or task["state"] != "READY" or task["assignee"] != "FRONTIER_SUBAGENT":
                raise GateViolationError("Only ready coding tasks can be assigned")
            if db.execute("SELECT 1 FROM job_tasks WHERE parent_task_id=?", (tid,)).fetchone():
                raise GateViolationError("Assign an epic's child, not the parent")
            repo_path = self._assert_eligible(task)
            eff_proj_id = task["project_id"]
            eff_obj = task["description"]
            eff_check = task["acceptance_check"]
            req_branch = "main"
            if ((objective and objective.strip() != eff_obj) or (project_id and project_id != eff_proj_id)
                    or (git_branch_required and git_branch_required != req_branch)
                    or (acceptance_check and acceptance_check != eff_check)):
                raise GateViolationError("Assignment cannot override the verified task contract or main")
            base = repository_head(repo_path)
            if git(repo_path, "status", "--porcelain", "--untracked-files=all"):
                raise GateViolationError("Start work from a clean project checkout")
            if task["decision_question"]:
                decision = db.execute(
                    "SELECT reply FROM pm_calls WHERE task_id=? AND generation=? AND stage='DECIDE' "
                    "AND target IN ('codex','claude') AND state='APPROVE' AND revision=?",
                    (tid, task["generation"], base)).fetchone()
                if not decision:
                    raise GateViolationError("Pending decision for this revision")
            if db.execute("SELECT 1 FROM work_orders WHERE repo_path=? AND cancelled_at IS NULL AND status!='APPROVED'", (repo_path,)).fetchone():
                raise GateViolationError("This repository already has an open work order")
            clean_allowed = [str(p).strip() for p in (allowed_paths if allowed_paths is not None
                                                      else ["src/", "tests/", "docs/", "scripts/"])]
            forbidden = [".env", "/tmp", "data", "logs", ".git"]
            for path in clean_allowed:
                parts = path.rstrip("/").split("/")
                if (any(not x or x.startswith(".") for x in parts) or parts[0] in forbidden or
                        os.path.commonpath([repo_path, os.path.realpath(os.path.join(repo_path, path))]) != repo_path):
                    raise GateViolationError(f"Invalid work scope {path}")
            if not clean_allowed:
                raise GateViolationError("Provide a bounded work scope")

            wo_id = self._next_work_order_id_locked()
            self.graph._conn.execute(
                """
                INSERT INTO work_orders (
                    base_sha, work_order_id, task_id, project_id, repo_path, git_branch_required,
                    objective, allowed_paths_json, forbidden_paths_json, acceptance_check,
                    status, assigned_by, claimed_by, created_at_epoch, updated_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, NULL, ?, ?)
                """,
                (
                    base,
                    wo_id,
                    tid,
                    eff_proj_id,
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
        if (status or "").strip().upper() == "CANCELLED":
            clauses.append("cancelled_at IS NOT NULL")
        elif status and status.strip():
            clauses.append("cancelled_at IS NULL AND status = ?")
            params.append(status.strip().upper())
        elif not include_approved:
            clauses.append("cancelled_at IS NULL AND status != 'APPROVED'")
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

    def claim_task_lease(
        self,
        task_id: str,
        *,
        owner: str = "AGY@HERDR",
        lease_ttl_sec: float = 1800.0,
        work_order_id: Optional[str] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically claims an exclusive lease + versioned attempt_id + frozen context snapshot on a task."""
        tid = (task_id or "").strip().upper()
        if not tid:
            raise ValueError("'task_id' is required")
        who = scrub_potential_secrets((owner or "AGY@HERDR").strip())[:48]
        ttl = max(30.0, min(86400.0, float(lease_ttl_sec)))
        now_ts = time.time()
        exp_ts = now_ts + ttl

        with self._immediate_tx():
            cur = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            if cur is None:
                raise KeyError(f"Task '{tid}' not found in Job Spine")
            cur_state = str(cur["state"] or "").strip().upper()
            self._assert_eligible(cur)
            if work_order_id is None and self.graph._conn.execute(
                    "SELECT 1 FROM work_orders WHERE task_id=? AND cancelled_at IS NULL AND status!='APPROVED'", (tid,)).fetchone():
                raise GateViolationError("Claim the work order directly")
            if work_order_id is None and cur["assignee"] == "FRONTIER_SUBAGENT":
                raise GateViolationError("Coding tasks require a work order")
            if cur_state not in ("READY", "IN_PROGRESS"):
                raise GateViolationError(
                    f"Cannot claim lease on {tid} in state '{cur_state}' (must be READY or expired/owned IN_PROGRESS)"
                )
            deps = json.loads(cur["depends_on_json"] or "[]")
            unmet = self._unfinished_prerequisites_locked(deps)
            if unmet:
                raise GateViolationError(
                    f"Cannot claim lease on {tid}: prerequisite task(s) not DONE: {unmet}"
                )
            cur_owner = str(cur["lease_owner"] or "").strip()
            cur_tok = str(cur["lease_token"] or "").strip()
            cur_exp = float(cur["lease_expires_epoch"] or 0.0)
            if cur_state == "IN_PROGRESS" and not cur_tok:
                raise GateViolationError("Existing work has no recoverable lease")
            if cur_tok and cur_exp > now_ts:
                raise GateViolationError(
                    f"Atomic lease conflict on {tid}: already leased by '{cur_owner}' until {cur_exp:.0f}"
                )
            # Reconcile any prior ACTIVE attempts on this task before issuing the new attempt generation
            if cur_tok and cur_exp <= now_ts:
                self.graph._conn.execute(
                    "UPDATE task_attempts SET status = 'EXPIRED', updated_at_epoch = ? WHERE task_id = ? AND status = 'ACTIVE'",
                    (now_ts, tid),
                )
            else:
                self.graph._conn.execute(
                    "UPDATE task_attempts SET status = 'SUPERSEDED', updated_at_epoch = ? WHERE task_id = ? AND status = 'ACTIVE'",
                    (now_ts, tid),
                )

            attempt_id = f"att_{uuid.uuid4().hex[:10]}"
            lease_token = f"lease_{uuid.uuid4().hex[:12]}"
            ctx_snap = {
                "task_id": tid,
                "project_id": cur["project_id"],
                "parent_task_id": cur["parent_task_id"],
                "depends_on": deps,
                "title": cur["title"],
                "description": cur["description"],
                "acceptance_check": cur["acceptance_check"],
                "work_order_id": work_order_id,
                "evidence": json.loads(cur["evidence_json"]),
                "generation": cur["generation"],
                "snapshot_epoch": round(now_ts, 3),
            }
            if isinstance(extra_context, dict):
                ctx_snap.update(extra_context)
            ctx_snap["review_stages"] = agent_pen.active_review_stages(self._load_pulse_controls_dict())
            ctx_json = json.dumps(ctx_snap, sort_keys=True)

            self.graph._conn.execute(
                """
                INSERT INTO task_attempts (
                    attempt_id, task_id, work_order_id, owner, lease_token, lease_expires_epoch,
                    status, context_snapshot_json, created_at_epoch, updated_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?)
                """,
                (attempt_id, tid, work_order_id, who, lease_token, exp_ts, ctx_json, now_ts, now_ts),
            )
            self.graph._conn.execute(
                """
                UPDATE job_tasks
                   SET state = 'IN_PROGRESS',
                       lease_owner = ?,
                       lease_token = ?,
                       lease_expires_epoch = ?,
                       active_attempt_id = ?,
                       updated_at_epoch = ?
                 WHERE task_id = ?
                """,
                (who, lease_token, exp_ts, attempt_id, now_ts, tid),
            )
            return {
                "ok": True,
                "task_id": tid,
                "attempt_id": attempt_id,
                "lease_token": lease_token,
                "lease_owner": who,
                "lease_expires_epoch": exp_ts,
                "context_snapshot": ctx_snap,
            }

    def renew_task_lease(
        self,
        task_id: str,
        *,
        owner: str,
        lease_token: str,
        lease_ttl_sec: float = 1800.0,
    ) -> Dict[str, Any]:
        """Owner-only lease renewal validating active lease_token before extending expiry."""
        tid = (task_id or "").strip().upper()
        who = scrub_potential_secrets((owner or "").strip())[:48]
        tok = (lease_token or "").strip()
        now_ts = time.time()
        new_exp = now_ts + max(30.0, min(86400.0, float(lease_ttl_sec)))
        with self._immediate_tx():
            cur = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            if cur is None:
                raise KeyError(f"Task '{tid}' not found")
            if str(cur["lease_token"] or "") != tok or str(cur["lease_owner"] or "").upper() != who.upper():
                raise GateViolationError(f"Lease renewal rejected on {tid}: invalid owner or stale lease_token")
            if float(cur["lease_expires_epoch"] or 0.0) <= now_ts:
                raise GateViolationError(f"Lease renewal rejected on {tid}: lease already expired")
            self.graph._conn.execute(
                "UPDATE job_tasks SET lease_expires_epoch = ?, updated_at_epoch = ? WHERE task_id = ?",
                (new_exp, now_ts, tid),
            )
            if cur["active_attempt_id"]:
                self.graph._conn.execute(
                    "UPDATE task_attempts SET lease_expires_epoch = ?, updated_at_epoch = ? WHERE attempt_id = ?",
                    (new_exp, now_ts, cur["active_attempt_id"]),
                )
            return {"ok": True, "task_id": tid, "lease_token": tok, "lease_expires_epoch": new_exp}

    def reconcile_dispatch(self, task_id, action, *, call_id=None, work_order_id=None):
        """Explicit operator recovery. Never convert a delivery receipt to an approval."""
        db = self.graph._conn
        with self._immediate_tx():
            task = db.execute("SELECT * FROM job_tasks WHERE task_id=?", (task_id,)).fetchone()
            if not task or task["state"] == "DONE":
                raise GateViolationError("Only pending tasks can be reconciled")
            now = time.time()
            if action == "retry_call":
                call = db.execute("SELECT * FROM pm_calls WHERE call_id=? AND task_id=? AND generation=?",
                                  (call_id, task_id, task["generation"])).fetchone()
                if (not call or call["state"] not in ("SENDING", "SENT", "UNCERTAIN", "CHANGES", "HOLD", "MANUAL")
                        or task["state"] not in ("READY", "VERIFYING")):
                    raise GateViolationError("No current unresolved request")
                db.execute("UPDATE pm_calls SET state='SUPERSEDED',updated=? WHERE call_id=?", (now, call_id))
                db.execute("UPDATE job_tasks SET generation=generation+1,updated_at_epoch=? WHERE task_id=?",
                           (now, task_id))
            elif action == "cancel_order":
                order = db.execute("SELECT * FROM work_orders WHERE task_id=? AND work_order_id=? "
                                   "AND status!='APPROVED' AND cancelled_at IS NULL", (task_id, work_order_id)).fetchone()
                if not order:
                    raise GateViolationError("No matching open order")
                db.execute("UPDATE work_orders SET cancelled_at=?,updated_at_epoch=?,lease_token=NULL "
                           "WHERE work_order_id=?", (now, now, work_order_id))
                db.execute("UPDATE pm_calls SET state='SUPERSEDED',updated=? WHERE task_id=? AND generation=? "
                           "AND state='QUEUED'", (now, task_id, task["generation"]))
                db.execute("UPDATE task_attempts SET status='SUPERSEDED',updated_at_epoch=? "
                           "WHERE work_order_id=? AND status IN ('ACTIVE','SUBMITTED')", (now, work_order_id))
                db.execute("UPDATE job_tasks SET generation=generation+1,updated_at_epoch=?,state='BLOCKED',"
                           "dependency_hold=0,lease_owner=NULL,lease_token=NULL,lease_expires_epoch=0,"
                           "active_attempt_id=NULL WHERE task_id=?", (now, task_id))
                self._finish_runs(task_id, False, now)
                self._sync_inbox_files_locked(self._row_to_work_order(self._resolve_work_order_row_locked(work_order_id)))
            else:
                raise ValueError("Unknown recovery action")
            append_work_order_log(self.cfg, f"Operator {action} {task_id} {call_id or work_order_id}")
            return {"ok": True, "task": self._fetch_enriched_task_locked(task_id)}

    def claim_dispatched_order(self, order_id, claim_key, **kwargs):
        """Only an AGY brief carries the single-use claim capability. Labels confer no authority."""
        with self._immediate_tx():
            db = self.graph._conn
            order = self._resolve_work_order_row_locked(order_id)
            call = db.execute(
                "SELECT c.* FROM pm_calls c JOIN job_tasks t ON c.task_id=t.task_id AND c.generation=t.generation "
                "WHERE c.work_order_id=? AND c.stage='BUILD' AND c.target='agy' AND c.claim_hash=? "
                "AND c.state IN ('SENT','SENDING','UNCERTAIN','MANUAL') AND t.state='READY'",
                (order["work_order_id"], digest(str(claim_key or "")))).fetchone()
            if not call or not claim_key:
                raise GateViolationError("Use the single-use claim key in the current AGY brief")
            result = self.claim_work_order(order_id, claimed_by="AGY@HERDR", **kwargs)
            db.execute("UPDATE pm_calls SET state='CLAIMED',claim_hash=NULL,attempt_id=?,updated=? "
                       "WHERE call_id=?", (result["attempt_id"], time.time(), call["call_id"]))
            return result

    def claim_work_order(
        self,
        work_order_or_task_id: str,
        *,
        claimed_by: str = "AGY@HERDR",
        note: Optional[str] = None,
        lease_ttl_sec: float = 1800.0,
    ) -> Dict[str, Any]:
        """Atomically claims a queued Work Order with exclusive task lease + attempt_id + context snapshot."""
        now_ts = time.time()
        who_claim = scrub_potential_secrets((claimed_by or "AGY@HERDR").strip())[:48]
        with self._immediate_tx():
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo_id = str(wo_row["work_order_id"])
            tid = str(wo_row["task_id"])
            if wo_row["cancelled_at"] is not None:
                raise GateViolationError("Order cancelled")
            cur_wo_status = str(wo_row["status"])
            cur_claimed_by = str(wo_row["claimed_by"] or "").strip()
            if cur_wo_status not in ("QUEUED", "CHANGES_REQUESTED", "CLAIMED"):
                raise GateViolationError(f"Cannot claim {wo_id} in {cur_wo_status}")
            if cur_wo_status == "CLAIMED" and cur_claimed_by and cur_claimed_by.upper() != who_claim.upper():
                t_chk = self.graph._conn.execute("SELECT lease_expires_epoch FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
                if t_chk and float(t_chk["lease_expires_epoch"] or 0.0) > now_ts:
                    raise GateViolationError(
                        f"Atomic claim conflict: {wo_id} ({tid}) is already claimed by '{cur_claimed_by}'"
                    )
            if cur_wo_status == "QUEUED" and not wo_row["commit_sha"]:
                if repository_head(wo_row["repo_path"]) != wo_row["base_sha"]:
                    raise GateViolationError("Reconcile work committed since assignment before reclaiming")
            lease_res = self.claim_task_lease(
                tid,
                owner=who_claim,
                lease_ttl_sec=lease_ttl_sec,
                work_order_id=wo_id,
                extra_context={
                    "base_sha": wo_row["base_sha"],
                    "objective": wo_row["objective"],
                    "repo_path": wo_row["repo_path"],
                    "git_branch_required": wo_row["git_branch_required"],
                    "allowed_paths": json.loads(wo_row["allowed_paths_json"] or "[]"),
                    "forbidden_paths": json.loads(wo_row["forbidden_paths_json"] or "[]"),
                    "acceptance_check": wo_row["acceptance_check"],
                },
            )
            self._finish_runs(tid, False, now_ts)
            att_id = lease_res["attempt_id"]
            l_tok = lease_res["lease_token"]
            ctx_json = json.dumps(lease_res["context_snapshot"], sort_keys=True)
            self.graph._conn.execute(
                """
                UPDATE work_orders
                   SET status = 'CLAIMED',
                       claimed_by = ?,
                       attempt_id = ?,
                       lease_token = ?,
                       context_snapshot_json = ?,
                       updated_at_epoch = ?
                 WHERE work_order_id = ?
                """,
                (who_claim, att_id, l_tok, ctx_json, now_ts, wo_id),
            )
            self.graph._conn.execute(
                """
                UPDATE job_tasks
                   SET assignee = 'FRONTIER_SUBAGENT',
                       last_artifact = ?,
                       updated_at_epoch = ?
                 WHERE task_id = ?
                """,
                (wo_id, now_ts, tid),
            )
            summary = f"Claimed {wo_id} ({att_id}) in herdr" + (f": {scrub_potential_secrets(note)}" if note else "")
            self.graph._conn.execute(
                """
                INSERT INTO job_runs (
                    run_id, task_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
                ) VALUES (?, ?, ?, 'RUNNING', ?, ?, ?, NULL)
                """,
                (f"run_{uuid.uuid4().hex[:10]}", tid, who_claim, summary[:240], wo_id, now_ts),
            )
            updated_wo = self._row_to_work_order(
                self.graph._conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (wo_id,)).fetchone()
            )
            self._sync_inbox_files_locked(updated_wo)
            task_dict = self._fetch_enriched_task_locked(tid)

        append_work_order_log(self.cfg, f"{who_claim} CLAIMED {wo_id} ({tid}, attempt={att_id}) -> IN_PROGRESS")
        return {
            "ok": True,
            "work_order": updated_wo,
            "task": task_dict,
            "attempt_id": att_id,
            "lease_token": l_tok,
        }

    def submit_work_order(
        self,
        work_order_or_task_id: str,
        *,
        summary: str,
        commit_sha: Optional[str] = None,
        changed_paths: Optional[List[str]] = None,
        lease_token: Optional[str] = None,
        attempt_id: Optional[str] = None,
        actor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submits completed AGY@HERDR coding work -> VERIFYING for Gemma-Prime supervision."""
        clean_sum = scrub_potential_secrets((summary or "").strip())
        if not clean_sum:
            raise ValueError("Submission 'summary' is required")
        now_ts = time.time()
        explicit_actor = scrub_potential_secrets(actor.strip())[:48] if (actor and actor.strip()) else None
        who = explicit_actor or "AGY@HERDR"

        def _validate_submit_ownership_locked(t_row: Any, wo_r: Any) -> Tuple[Optional[str], str]:
            if wo_r["cancelled_at"] is not None or wo_r["status"] != "CLAIMED" or not t_row or t_row["state"] != "IN_PROGRESS":
                raise GateViolationError("Claim or reclaim the work order before submitting")
            if not lease_token or lease_token != t_row["lease_token"] or lease_token != wo_r["lease_token"]:
                raise GateViolationError("Missing or stale claim token")
            if (t_row["lease_expires_epoch"] <= time.time() or not t_row["active_attempt_id"]
                    or t_row["active_attempt_id"] != wo_r["attempt_id"]
                    or (attempt_id and attempt_id != t_row["active_attempt_id"])
                    or (explicit_actor and explicit_actor != t_row["lease_owner"])):
                raise GateViolationError("Expired or mismatched submission")
            if self._assert_eligible(t_row) != wo_r["repo_path"]:
                raise GateViolationError("Project location changed")
            return t_row["active_attempt_id"], t_row["lease_owner"]

        with self._immediate_tx():
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo_id = str(wo_row["work_order_id"])
            tid = str(wo_row["task_id"])
            repo_path = str(wo_row["repo_path"])
            t_cur = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            expected_att, who = _validate_submit_ownership_locked(t_cur, wo_row)

        # Never trust worker-supplied changed_paths or a branch name.
        eff_sha, eff_paths = submitted_diff(repo_path, wo_row["base_sha"], (commit_sha or "").strip())
        if eff_sha == wo_row["commit_sha"]:
            raise GateViolationError("Changes requested. Submit a new commit")

        with self._immediate_tx():
            wo_row_now = self._resolve_work_order_row_locked(wo_id)
            t_cur_now = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            target_att, who = _validate_submit_ownership_locked(t_cur_now, wo_row_now)
            if expected_att and target_att != expected_att:
                raise GateViolationError(
                    f"Concurrent re-lease detected while preparing submission on {wo_id} ({expected_att} -> {target_att})"
                )
            self.graph._conn.execute(
                """
                UPDATE work_orders
                   SET status = 'SUBMITTED',
                       claimed_by = COALESCE(claimed_by, ?),
                       attempt_id = COALESCE(?, attempt_id),
                       submission_summary = ?,
                       commit_sha = ?,
                       changed_paths_json = ?,
                       updated_at_epoch = ?
                 WHERE work_order_id = ?
                """,
                (who, target_att, clean_sum, eff_sha, json.dumps(eff_paths), now_ts, wo_id),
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
            self._finish_runs(tid, True, now_ts)
            if target_att:
                self.graph._conn.execute(
                    """
                    UPDATE task_attempts
                       SET status = 'SUBMITTED',
                           artifact_sha = COALESCE(?, artifact_sha),
                           updated_at_epoch = ?
                     WHERE attempt_id = ?
                    """,
                    (eff_sha, now_ts, target_att),
                )
            self.graph._conn.execute(
                """
                INSERT INTO job_runs (
                    run_id, task_id, actor, status, summary, artifact_or_commit, started_at_epoch, finished_at_epoch
                ) VALUES (?, ?, ?, 'SUCCEEDED', ?, ?, ?, ?)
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
        run_acceptance_check: bool = False,
    ) -> Dict[str, Any]:
        """Accept only the submitted tree, all matching verdicts and a fresh passing test."""
        verdict = (decision or "").strip().upper()
        if verdict not in ("APPROVE", "REQUEST_CHANGES"):
            raise ValueError("decision must be APPROVE or REQUEST_CHANGES")
        want_approve = verdict == "APPROVE"
        clean_notes = scrub_potential_secrets(notes.strip())[:1200]
        who_rev = "GEMMA-PRIME"
        db = self.graph._conn
        with self._immediate_tx():
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo = self._row_to_work_order(wo_row)
            reviewed_attempt_id = wo["attempt_id"]
            reviewed_wo_status = wo["status"]
            reviewed_wo_updated = wo["updated_at_epoch"]
            if reviewed_wo_status != "SUBMITTED":
                raise GateViolationError("Only SUBMITTED work can be reviewed")
            t_cur = db.execute("SELECT * FROM job_tasks WHERE task_id=?", (wo["task_id"],)).fetchone()
            if not reviewed_attempt_id or t_cur["active_attempt_id"] != reviewed_attempt_id or t_cur["state"] != "VERIFYING":
                raise GateViolationError("No matching submitted attempt")
            if want_approve:
                self._assert_independent_reviews_approved_locked(t_cur, wo, reviewed_attempt_id)
        gate_ok = True
        gate_err = ""
        verif_rc = None
        verif_out = ""
        if want_approve:
            repo_path = self._assert_safe_repo_path(wo["repo_path"])
            try:
                sha, paths = submitted_diff(repo_path, wo["base_sha"], wo["commit_sha"])
                if paths != wo["changed_paths"] or not wo["acceptance_check"]:
                    raise GateViolationError("Submitted paths or acceptance check missing or changed")
                order = SubagentWorkOrder(
                    work_order_id=wo["work_order_id"], issued_by_frame_id="spine_supervision",
                    objective=wo["objective"], git_branch_required="main", repo_root=repo_path,
                    local_review_only=True, write_lease=WriteLease(
                        lease_id=reviewed_attempt_id, repo_root=repo_path,
                        allowed_paths=wo["allowed_paths"], forbidden_paths=wo["forbidden_paths"]))
                SubagentWorkOrderGate(self.cfg).verify_returned_changes(order, paths, active_branch="main")
                verif_rc, verif_out = run_check(self.cfg, repo_path, sha, wo["acceptance_check"])
                if verif_rc != 0:
                    raise GateViolationError(f"Acceptance exited {verif_rc}: {verif_out[-400:]}")
                submitted_diff(repo_path, wo["base_sha"], sha)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                gate_ok = False
                gate_err = scrub_potential_secrets(str(exc))
        now_ts = time.time()
        final_approved = bool(want_approve and gate_ok)
        new_wo_status = "APPROVED" if final_approved else "CHANGES_REQUESTED"
        new_task_state = "DONE" if final_approved else "READY"
        eff_notes = clean_notes
        if not gate_ok:
            eff_notes = f"[GATE BLOCKED: {gate_err}] {clean_notes}".strip()

        with self._immediate_tx():
            tid = wo["task_id"]
            wo_id = wo["work_order_id"]
            wo_now = self.graph._conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (wo_id,)).fetchone()
            t_now = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            if wo_now is None or str(wo_now["status"]) != reviewed_wo_status or float(wo_now["updated_at_epoch"]) != reviewed_wo_updated:
                raise GateViolationError(
                    f"Concurrent modification detected on {wo_id} during review; aborting stale review commit"
                )
            if (not t_now or t_now["state"] != "VERIFYING" or t_now["active_attempt_id"] != reviewed_attempt_id
                    or t_now["generation"] != t_cur["generation"]):
                raise GateViolationError(
                    f"Task {tid} was re-leased to attempt '{t_now['active_attempt_id']}' during review of '{reviewed_attempt_id}'; aborting stale review"
                )
            if final_approved:
                self._assert_independent_reviews_approved_locked(t_now, wo, reviewed_attempt_id)
                if verif_rc != 0 or repository_head(wo["repo_path"]) != wo["commit_sha"]:
                    raise GateViolationError("No passing verification on the current revision")
                db.execute(
                    "UPDATE pm_calls SET state='SUPERSEDED',updated=? WHERE task_id=? AND generation=? AND state='QUEUED'",
                    (now_ts, tid, t_now["generation"]),
                )
            else:
                db.execute(
                    "UPDATE pm_calls SET state='SUPERSEDED',updated=? WHERE task_id=? AND generation=? AND state='QUEUED'",
                    (now_ts, tid, t_now["generation"]),
                )
                db.execute("UPDATE job_tasks SET generation=generation+1 WHERE task_id=?", (tid,))
                failed = db.execute("SELECT COUNT(*) FROM task_attempts WHERE work_order_id=? "
                                    "AND status IN ('FAILED','EXPIRED')", (wo_id,)).fetchone()[0]
                if failed >= 2:
                    new_task_state = "BLOCKED"
                    eff_notes = "Operator review required after three unsuccessful attempts. " + eff_notes
            self._finish_runs(tid, final_approved, now_ts)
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
                       lease_owner = NULL,
                       lease_token = NULL,
                       lease_expires_epoch = 0.0,
                       active_attempt_id = CASE WHEN ? THEN COALESCE(?, active_attempt_id) ELSE NULL END,
                       updated_at_epoch = ?,
                       completed_at_epoch = ?
                 WHERE task_id = ?
                """,
                (
                    new_task_state,
                    1 if final_approved else 0,
                    reviewed_attempt_id,
                    now_ts,
                    now_ts if final_approved else None,
                    tid,
                ),
            )
            if reviewed_attempt_id:
                att_new_status = "VERIFIED" if final_approved else "FAILED"
                self.graph._conn.execute(
                    """
                    UPDATE task_attempts
                       SET status = ?,
                           verification_cmd = COALESCE(?, verification_cmd),
                           verification_exit_code = COALESCE(?, verification_exit_code),
                           verification_output = COALESCE(?, verification_output),
                           updated_at_epoch = ?
                     WHERE attempt_id = ?
                    """,
                    (
                        att_new_status,
                        wo["acceptance_check"] if verif_rc is not None else None,
                        verif_rc,
                        verif_out or gate_err or clean_notes,
                        now_ts,
                        reviewed_attempt_id,
                    ),
                )
            if final_approved:
                self._auto_unblock_dependents_locked(tid, now_ts)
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

    def required_review_stages_locked(self, t_row: Any, wo: Dict[str, Any], attempt_id: Optional[str]) -> Tuple[str, ...]:
        """Union of live configured review stages plus any stage already dispatched on this attempt/revision."""
        live = set(agent_pen.active_review_stages(self._load_pulse_controls_dict()))
        db = self.graph._conn
        if attempt_id and wo.get("commit_sha"):
            dispatched = db.execute(
                "SELECT DISTINCT stage FROM pm_calls WHERE task_id=? AND work_order_id=? AND attempt_id=? "
                "AND revision=? AND generation=? AND state IN ('SENDING','SENT','UNCERTAIN','APPROVE','CHANGES','HOLD')",
                (t_row["task_id"], wo.get("work_order_id"), attempt_id, wo.get("commit_sha"), t_row["generation"]),
            ).fetchall()
            for r in dispatched:
                if r["stage"] in agent_pen.REVIEW_STAGES:
                    live.add(str(r["stage"]))
        return tuple(s for s in agent_pen.REVIEW_STAGES if s in live)

    def _assert_independent_reviews_approved_locked(
        self, t_row: Any, wo: Dict[str, Any], reviewed_attempt_id: str
    ) -> None:
        self._assert_done_gate_locked(t_row, reviewed=True)
        db = self.graph._conn
        unresolved = db.execute(
            "SELECT stage,state FROM pm_calls WHERE task_id=? AND work_order_id=? AND attempt_id=? "
            "AND revision=? AND generation=? AND state IN ('SENDING','SENT','UNCERTAIN','CHANGES','HOLD')",
            (wo["task_id"], wo["work_order_id"], reviewed_attempt_id, wo["commit_sha"], t_row["generation"]),
        ).fetchone()
        if unresolved:
            raise GateViolationError(f"Unresolved {unresolved['stage']} {unresolved['state']} review on this commit")
        approvals = db.execute(
            "SELECT stage,target,pane,terminal_id FROM pm_calls WHERE task_id=? AND work_order_id=? AND attempt_id=? "
            "AND revision=? AND generation=? AND state='APPROVE'",
            (wo["task_id"], wo["work_order_id"], reviewed_attempt_id, wo["commit_sha"], t_row["generation"]),
        ).fetchall()
        required = self.required_review_stages_locked(t_row, wo, reviewed_attempt_id)
        identities = set()
        for stage in required:
            allowed_targets = agent_pen.ALLOWED_AGENTS[agent_pen.PM_SKILLS[stage]]
            matching = [a for a in approvals if a["stage"] == stage and a["target"] in allowed_targets]
            if len(matching) != 1 or not matching[0]["pane"]:
                raise GateViolationError(f"Pending independent {stage} review of this commit")
            identities.add(matching[0]["terminal_id"] or matching[0]["pane"])
        if len(identities) != len(required):
            raise GateViolationError("Each review requires a distinct agent session")

    def _load_pulse_controls_dict(self) -> Dict[str, Any]:
        cpath = os.path.join(self.cfg.data_dir, "pulse_control.json")
        if os.path.isfile(cpath):
            try:
                with open(cpath, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    return loaded
            except (OSError, ValueError):
                pass
        return {}

    def verify_task_on_head(self, task_id: str, *, actor: str = "OPERATOR") -> Dict[str, Any]:
        """Operator-triggered clean-checkout Bubblewrap acceptance verification on current main HEAD."""
        tid = (task_id or "").strip().upper()
        if not tid:
            raise ValueError("task_id is required")
        db = self.graph._conn
        v_tok = "vlease_" + uuid.uuid4().hex[:12]

        def _validate_verifiable_locked(r: Any, head_sha: Optional[str] = None) -> Tuple[str, bool, str]:
            if r is None:
                raise KeyError(f"Task '{tid}' not found")
            if db.execute("SELECT 1 FROM job_tasks WHERE parent_task_id=?", (tid,)).fetchone():
                raise GateViolationError(f"{tid} is a parent epic; use epic roll-up after children are verified")
            st_cur = str(r["state"] or "").strip().upper()
            was_done_flag = st_cur == "DONE"
            if was_done_flag and r["active_attempt_id"]:
                ver_ok = db.execute(
                    "SELECT 1 FROM task_attempts WHERE attempt_id=? AND status='VERIFIED' AND verification_exit_code=0",
                    (r["active_attempt_id"],),
                ).fetchone()
                if ver_ok:
                    raise GateViolationError(f"{tid} already has a VERIFIED attempt '{r['active_attempt_id']}'")
            elif not was_done_flag and st_cur != "READY":
                raise GateViolationError(f"{tid} must be READY (or historical unverified DONE) to verify on HEAD (state={st_cur})")
            if (r["decision_question"] or "").strip():
                dec_ok = db.execute(
                    "SELECT 1 FROM pm_calls WHERE task_id=? AND generation=? AND stage='DECIDE' AND state='APPROVE'",
                    (tid, r["generation"]),
                ).fetchone()
                if not dec_ok:
                    raise GateViolationError(f"{tid} has an unresolved decision_question; resolve or clear it first")
            if db.execute(
                "SELECT 1 FROM work_orders WHERE task_id=? AND cancelled_at IS NULL AND status!='APPROVED'",
                (tid,),
            ).fetchone():
                raise GateViolationError(f"{tid} has an open unapproved work order; review or cancel it first")
            if not (r["acceptance_check"] or "").strip():
                raise GateViolationError(f"{tid} has no acceptance_check configured")
            repo_p = self._assert_eligible(r)
            eff_sha = head_sha or repository_head(repo_p)
            if db.execute(
                "SELECT 1 FROM work_orders WHERE task_id=? AND status!='APPROVED' AND commit_sha=?",
                (tid, eff_sha),
            ).fetchone() or db.execute(
                "SELECT 1 FROM task_attempts WHERE task_id=? AND work_order_id IS NOT NULL AND artifact_sha=? AND status!='VERIFIED'",
                (tid, eff_sha),
            ).fetchone():
                raise GateViolationError(
                    f"{tid} has an unreviewed coding submission on {eff_sha[:8]}; complete independent review instead of VERIFY HEAD"
                )
            return repo_p, was_done_flag, eff_sha

        with self._immediate_tx():
            row = db.execute("SELECT * FROM job_tasks WHERE task_id=?", (tid,)).fetchone()
            repo, orig_was_done, sha = _validate_verifiable_locked(row)
            now_acq = time.time()
            cur_tok = str(row["lease_token"] or "").strip()
            cur_exp = float(row["lease_expires_epoch"] or 0.0)
            if cur_tok and cur_exp > now_acq:
                raise GateViolationError(f"{tid} is already leased by '{row['lease_owner']}'")
            orig_state = str(row["state"])
            expected_gen = int(row["generation"])
            check_cmd = str(row["acceptance_check"])
            # Hold exclusive verification lease without bumping generation so failed checks never orphan PM calls!
            db.execute(
                "UPDATE job_tasks SET state=?,lease_owner='OPERATOR_VERIFY',lease_token=?,lease_expires_epoch=?,"
                "updated_at_epoch=? WHERE task_id=?",
                ("DONE" if orig_was_done else "IN_PROGRESS", v_tok, now_acq + 300.0, now_acq, tid),
            )

        code = -1
        output = ""
        post_err: Optional[Exception] = None
        try:
            code, output = run_check(self.cfg, repo, sha, check_cmd)
        except Exception as exc:
            post_err = exc

        task_dict: Dict[str, Any] = {}
        aid = ""
        ok = False
        with self._immediate_tx():
            cur = db.execute("SELECT * FROM job_tasks WHERE task_id=?", (tid,)).fetchone()
            now = time.time()
            if (
                cur is None
                or cur["generation"] != expected_gen
                or cur["lease_token"] != v_tok
                or cur["lease_owner"] != "OPERATOR_VERIFY"
            ):
                raise GateViolationError(f"{tid} was modified concurrently during verification")
            if float(cur["lease_expires_epoch"] or 0.0) <= now and post_err is None:
                post_err = GateViolationError(f"Verification lease expired on {tid}")
            if post_err is None:
                try:
                    if repository_head(repo) != sha:
                        raise GateViolationError(f"Repository HEAD changed from {sha[:8]} during verification")
                    if db.execute(
                        "SELECT 1 FROM work_orders WHERE task_id=? AND cancelled_at IS NULL AND status!='APPROVED'",
                        (tid,),
                    ).fetchone():
                        raise GateViolationError(f"{tid} acquired an open work order during verification")
                    if db.execute(
                        "SELECT 1 FROM work_orders WHERE task_id=? AND status!='APPROVED' AND commit_sha=?",
                        (tid, sha),
                    ).fetchone() or db.execute(
                        "SELECT 1 FROM task_attempts WHERE task_id=? AND work_order_id IS NOT NULL AND artifact_sha=? AND status!='VERIFIED'",
                        (tid, sha),
                    ).fetchone():
                        raise GateViolationError(
                            f"{tid} has an unreviewed coding submission on {sha[:8]}; complete independent review instead of VERIFY HEAD"
                        )
                    if db.execute("SELECT 1 FROM job_tasks WHERE parent_task_id=?", (tid,)).fetchone():
                        raise GateViolationError(f"{tid} became a parent epic during verification")
                    if (cur["decision_question"] or "").strip():
                        dec_ok = db.execute(
                            "SELECT 1 FROM pm_calls WHERE task_id=? AND generation=? AND stage='DECIDE' AND state='APPROVE'",
                            (tid, cur["generation"]),
                        ).fetchone()
                        if not dec_ok:
                            raise GateViolationError(f"{tid} acquired an unresolved decision_question during verification")
                    self._assert_eligible(cur)
                except Exception as exc:
                    post_err = exc

            if post_err is not None:
                # Commit conditional lease cleanup BEFORE raising outside _immediate_tx() so rollback never keeps the lease!
                db.execute(
                    "UPDATE job_tasks SET state=?,lease_owner=NULL,lease_token=NULL,lease_expires_epoch=0.0,"
                    "updated_at_epoch=? WHERE task_id=? AND lease_token=? AND lease_owner='OPERATOR_VERIFY'",
                    (orig_state, now, tid, v_tok),
                )
            else:
                aid = "att_" + uuid.uuid4().hex[:12]
                ok = code == 0
                db.execute(
                    "INSERT INTO task_attempts(attempt_id,task_id,owner,lease_token,lease_expires_epoch,status,"
                    "context_snapshot_json,artifact_sha,verification_cmd,verification_exit_code,verification_output,"
                    "created_at_epoch,updated_at_epoch) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        aid,
                        tid,
                        scrub_potential_secrets(actor)[:40],
                        v_tok,
                        now,
                        "VERIFIED" if ok else "FAILED",
                        json.dumps({"verified_on_head": sha}),
                        sha,
                        check_cmd,
                        code,
                        output,
                        now,
                        now,
                    ),
                )
                if ok:
                    comp_ts = cur["completed_at_epoch"] or now
                    db.execute(
                        "UPDATE job_tasks SET state='DONE',active_attempt_id=?,last_artifact=?,lease_owner=NULL,"
                        "lease_token=NULL,lease_expires_epoch=0.0,dependency_hold=0,generation=generation+1,"
                        "updated_at_epoch=?,completed_at_epoch=? WHERE task_id=?",
                        (aid, sha, now, comp_ts, tid),
                    )
                    self._finish_runs(tid, True, now)
                    if not orig_was_done:
                        self._auto_unblock_dependents_locked(tid, now)
                else:
                    db.execute(
                        "UPDATE job_tasks SET state=?,lease_owner=NULL,lease_token=NULL,lease_expires_epoch=0.0,"
                        "updated_at_epoch=? WHERE task_id=?",
                        (orig_state, now, tid),
                    )
                db.execute(
                    "INSERT INTO job_runs(run_id,task_id,actor,status,summary,artifact_or_commit,started_at_epoch,finished_at_epoch) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (
                        f"run_{uuid.uuid4().hex[:10]}",
                        tid,
                        scrub_potential_secrets(actor)[:40],
                        "SUCCEEDED" if ok else "FAILED",
                        f"Clean-checkout bwrap verification rc={code} on {sha[:8]}",
                        sha,
                        now,
                        now,
                    ),
                )
                task_dict = self._fetch_enriched_task_locked(tid)
        if post_err is not None:
            raise post_err
        append_work_order_log(self.cfg, f"{actor} verified {tid} on HEAD {sha[:8]} (rc={code})")
        err_msg = None if ok else f"Acceptance check exited {code}: {(output or '').strip()[-240:]}"
        return {
            "ok": ok,
            "error": err_msg,
            "exit_code": code,
            "output": output,
            "attempt_id": aid,
            "commit_sha": sha,
            "task": task_dict,
        }

    def complete_epic(self, tid):
        """Roll up only verified children, then run the epic's own acceptance check."""
        db = self.graph._conn

        def snapshot():
            parent = db.execute("SELECT * FROM job_tasks WHERE task_id=?", (tid,)).fetchone()
            if parent["state"] not in ("READY", "IN_PROGRESS") or parent["assignee"] != "GEMMA_26B":
                raise GateViolationError("Inactive epic")
            self._assert_done_gate_locked(parent, rollup=True)
            children = db.execute(
                "SELECT t.task_id,t.active_attempt_id,a.status,a.verification_exit_code FROM job_tasks t "
                "LEFT JOIN task_attempts a ON a.attempt_id=t.active_attempt_id AND a.task_id=t.task_id "
                "WHERE t.parent_task_id=? ORDER BY t.task_id", (tid,)).fetchall()
            if not children or any(c["status"] != "VERIFIED" or c["verification_exit_code"] != 0 for c in children):
                raise GateViolationError("Every child needs an independently verified attempt")
            return parent, [(r[0], r[1]) for r in children]

        with self._immediate_tx():
            parent, children = snapshot()
            repo = self._assert_eligible(parent)
            sha = repository_head(repo)
        code, output = run_check(self.cfg, repo, sha, parent["acceptance_check"])
        with self._immediate_tx():
            current, fresh_children = snapshot()
            if current["generation"] != parent["generation"] or children != fresh_children or repository_head(repo) != sha:
                raise GateViolationError("Epic changed during verification")
            now = time.time()
            aid = "att_" + uuid.uuid4().hex[:12]
            db.execute(
                "INSERT INTO task_attempts(attempt_id,task_id,owner,lease_token,lease_expires_epoch,status,"
                "context_snapshot_json,artifact_sha,verification_cmd,verification_exit_code,verification_output,"
                "created_at_epoch,updated_at_epoch) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (aid, tid, "GEMMA-PRIME", uuid.uuid4().hex, now, "VERIFIED" if code == 0 else "FAILED",
                 json.dumps({"children": children}), sha, parent["acceptance_check"], code, output, now, now))
            db.execute("UPDATE job_tasks SET state=?,active_attempt_id=?,last_artifact=?,updated_at_epoch=?,"
                       "completed_at_epoch=?,dependency_hold=0 WHERE task_id=?",
                       ("DONE" if code == 0 else "BLOCKED", aid, sha, now, now if code == 0 else None, tid))
            self._finish_runs(tid, code == 0, now)
            if code == 0:
                self._auto_unblock_dependents_locked(tid, now)
            return "EPIC_VERIFIED" if code == 0 else "EPIC_CHECK_FAILED"

    def focus(self, query):
        """Use one explicit task or the most actionable leaf in an active project."""
        requested = re.search(r"\bTSK-\d+\b", query.upper())
        with self.graph._lock:
            db = self.graph._conn
            base = "SELECT t.* FROM job_tasks t JOIN projects p USING(project_id) WHERE p.status='ACTIVE' "
            if requested:
                row = db.execute(base + "AND t.task_id=?", (requested.group(),)).fetchone()
            else:
                row = db.execute(base +
                    "AND t.state IN ('READY','IN_PROGRESS','VERIFYING') "
                    "AND NOT EXISTS(SELECT 1 FROM job_tasks child WHERE child.parent_task_id=t.task_id) "
                    "ORDER BY t.evidence_json IS NOT NULL DESC,t.state='VERIFYING' DESC,"
                    "t.state='IN_PROGRESS' DESC,t.priority,t.created_at_epoch LIMIT 1"
                ).fetchone()
            if not row:
                return None
            try:
                current = self.steward.current(row)
            except (OSError, ValueError):
                current = False
            dependencies = json.loads(row["depends_on_json"])
            parent = db.execute("SELECT task_id,title FROM job_tasks WHERE task_id=?",
                                (row["parent_task_id"],)).fetchone()
            calls = db.execute("SELECT stage,target,tab_label,state,reply FROM pm_calls WHERE task_id=? AND generation=? "
                               "ORDER BY updated DESC LIMIT 3", (row["task_id"], row["generation"])).fetchall()
            return {"task_id": row["task_id"], "project_id": row["project_id"],
                    "epic": dict(parent) if parent else None, "state": row["state"], "title": row["title"][:180],
                    "requirements": (row["description"] or "")[:520], "check": (row["acceptance_check"] or "")[:200],
                    "evidence": json.loads(row["evidence_json"]) if current else None,
                    "evidence_status": "CURRENT" if current else "UNVERIFIED",
                    "question": row["decision_question"], "dependencies": dependencies,
                    "unmet": self._unfinished_prerequisites_locked(dependencies),
                    "agent_results": [dict(r, reply=(r["reply"] or "")[:360]) for r in calls]}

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
            "evidence": json.loads(row["evidence_json"] or "null"),
            "decision_question": row["decision_question"],
            "generation": row["generation"],
            "dependency_hold": bool(row["dependency_hold"]),
            "depends_on": json.loads(row["depends_on_json"] or "[]") if "depends_on_json" in keys else [],
            "title": str(row["title"]),
            "description": row["description"],
            "state": str(row["state"]),
            "priority": str(row["priority"]),
            "assignee": raw_who,
            "assignee_label": _ASSIGNEE_DISPLAY.get(raw_who, raw_who),
            "linked_node_id": row["linked_node_id"],
            "acceptance_check": row["acceptance_check"],
            "last_artifact": row["last_artifact"],
            "lease_owner": row["lease_owner"] if "lease_owner" in keys else None,
            "active_attempt_id": row["active_attempt_id"] if "active_attempt_id" in keys else None,
            "lease_expires_epoch": float(row["lease_expires_epoch"] or 0.0) if "lease_expires_epoch" in keys else 0.0,
            "created_at_epoch": float(row["created_at_epoch"]),
            "updated_at_epoch": float(row["updated_at_epoch"]),
            "completed_at_epoch": float(row["completed_at_epoch"]) if row["completed_at_epoch"] is not None else None,
        }
