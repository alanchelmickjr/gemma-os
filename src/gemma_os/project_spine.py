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
        self.graph = graph
        self.auto_scan_dirs = (
            list(auto_scan_dirs)
            if auto_scan_dirs is not None
            else [os.path.join(cfg.storage_root, "gemma-os")]
        )
        with self.graph._lock:
            self.graph._conn.executescript(_SPINE_DDL)
            jt_cols = {
                str(r["name"])
                for r in self.graph._conn.execute("PRAGMA table_info(job_tasks)").fetchall()
            }
            for col_name, col_ddl in (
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
            "SELECT task_id, depends_on_json FROM job_tasks WHERE state = 'BLOCKED'"
        ).fetchall()
        for r in rows:
            deps = json.loads(r["depends_on_json"] or "[]")
            if completed_tid in deps and not self._unfinished_prerequisites_locked(deps):
                cand_id = str(r["task_id"])
                self.graph._conn.execute(
                    "UPDATE job_tasks SET state = 'READY', updated_at_epoch = ? WHERE task_id = ?",
                    (now_ts, cand_id),
                )
                unblocked.append(cand_id)
        return unblocked

    def _assert_done_gate_locked(
        self,
        cur_row: Any,
        *,
        actor: str,
        depends_on_ids: List[str],
        artifact_or_commit: Optional[str],
        acceptance_check_override: Optional[str] = None,
        via_work_order_review: bool = False,
        now_ts: float,
    ) -> None:
        tid = str(cur_row["task_id"])
        actor_up = (actor or "").strip().upper()
        is_operator = actor_up in ("ALAN", "OPERATOR")

        unmet = self._unfinished_prerequisites_locked(depends_on_ids)
        if unmet:
            raise GateViolationError(
                f"Unified Terminal DONE Gate blocked {tid}: unfinished prerequisite task(s) {unmet}"
            )

        open_kids = [
            str(r["task_id"])
            for r in self.graph._conn.execute(
                "SELECT task_id FROM job_tasks WHERE parent_task_id = ? AND state != 'DONE'",
                (tid,),
            ).fetchall()
        ]
        if open_kids and not is_operator:
            raise GateViolationError(
                f"Unified Terminal DONE Gate blocked parent task {tid}: subordinate task(s) still open {open_kids}"
            )

        if not via_work_order_review and not is_operator:
            open_wos = [
                f"{r['work_order_id']}:{r['status']}"
                for r in self.graph._conn.execute(
                    "SELECT work_order_id, status FROM work_orders WHERE task_id = ? AND status != 'APPROVED'",
                    (tid,),
                ).fetchall()
            ]
            if open_wos:
                raise GateViolationError(
                    f"Unified Terminal DONE Gate blocked direct DONE bypass on {tid}: active Work Order(s) {open_wos} "
                    "must pass work_order_submit + work_order_review."
                )
            cur_owner = str(cur_row["lease_owner"] or "").strip()
            cur_exp = float(cur_row["lease_expires_epoch"] or 0.0)
            if cur_owner and cur_exp > now_ts and cur_owner.upper() != actor_up and actor_up not in ("GEMMA_26B", "GEMMA-PRIME"):
                raise GateViolationError(
                    f"Unified Terminal DONE Gate blocked {tid}: active lease held by '{cur_owner}'"
                )
            eff_art = (artifact_or_commit or cur_row["last_artifact"] or "").strip()
            if not eff_art:
                raise GateViolationError(
                    f"Unified Terminal DONE Gate blocked {tid}: non-operator DONE transition requires artifact_or_commit evidence"
                )
            eff_chk = (acceptance_check_override or cur_row["acceptance_check"] or "").strip()
            if eff_chk:
                active_att = str(cur_row["active_attempt_id"] or "").strip()
                if active_att:
                    ver_row = self.graph._conn.execute(
                        """
                        SELECT artifact_sha FROM task_attempts
                         WHERE task_id = ? AND attempt_id = ? AND status = 'VERIFIED' AND verification_exit_code = 0
                         LIMIT 1
                        """,
                        (tid, active_att),
                    ).fetchone()
                else:
                    ver_row = self.graph._conn.execute(
                        """
                        SELECT artifact_sha FROM task_attempts
                         WHERE task_id = ? AND status = 'VERIFIED' AND verification_exit_code = 0
                         ORDER BY updated_at_epoch DESC LIMIT 1
                        """,
                        (tid,),
                    ).fetchone()
                if ver_row is None:
                    raise GateViolationError(
                        f"Unified Terminal DONE Gate blocked {tid}: task has acceptance_check configured without a current VERIFIED exit-0 attempt"
                    )
                ver_sha = str(ver_row["artifact_sha"] or "").strip()
                if ver_sha and artifact_or_commit and artifact_or_commit.strip() != ver_sha:
                    raise GateViolationError(
                        f"Unified Terminal DONE Gate blocked {tid}: artifact '{artifact_or_commit.strip()}' does not match verified attempt '{ver_sha}'"
                    )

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
            if eff_parent:
                p_exists = self.graph._conn.execute(
                    "SELECT 1 FROM job_tasks WHERE task_id = ?", (eff_parent,)
                ).fetchone()
                if not p_exists:
                    raise KeyError(f"Parent task '{eff_parent}' not found in Job Spine")
            deps_clean = self._normalize_depends_on_locked(tid, depends_on)
            unmet_deps = self._unfinished_prerequisites_locked(deps_clean)
            actor_up = (actor or "").strip().upper()
            if st == "DONE":
                if unmet_deps:
                    raise GateViolationError(
                        f"Unified Terminal DONE Gate blocked create_task({tid}, state='DONE'): unfinished prerequisites {unmet_deps}"
                    )
                if actor_up not in ("ALAN", "OPERATOR") and (acceptance_check or not last_artifact):
                    raise GateViolationError(
                        f"Unified Terminal DONE Gate blocked create_task({tid}, state='DONE'): non-operator DONE requires verified execution"
                    )
            elif unmet_deps and st in ("IN_PROGRESS", "VERIFYING"):
                raise GateViolationError(
                    f"Task {tid} cannot start in '{st}' while prerequisites remain unfinished: {unmet_deps}"
                )
            elif unmet_deps and st == "READY":
                st = "BLOCKED"

            comp_ts = now_ts if st == "DONE" else None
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
                    task_id, project_id, parent_task_id, depends_on_json, title, description,
                    state, priority, assignee, linked_node_id, acceptance_check, last_artifact,
                    created_at_epoch, updated_at_epoch, completed_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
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
                    scrub_potential_secrets(last_artifact) if last_artifact else None,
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
        parent_task_id: Optional[str] = None,
        depends_on: Optional[List[str]] = None,
        description: Optional[str] = None,
        acceptance_check: Optional[str] = None,
        title: Optional[str] = None,
        note: Optional[str] = None,
        artifact_or_commit: Optional[str] = None,
        lease_token: Optional[str] = None,
        actor: str = "GEMMA_26B",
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
            if new_parent == tid:
                raise ValueError(f"Task '{tid}' cannot be its own parent")
            deps_clean = (
                self._normalize_depends_on_locked(tid, depends_on)
                if depends_on is not None
                else json.loads(cur["depends_on_json"] or "[]")
            )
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

            unmet_deps = self._unfinished_prerequisites_locked(deps_clean)
            if transitioning_to_done or (new_state == "DONE" and (check_changed or depends_on is not None)):
                self._assert_done_gate_locked(
                    cur,
                    actor=actor,
                    depends_on_ids=deps_clean,
                    artifact_or_commit=artifact_or_commit,
                    acceptance_check_override=acceptance_check,
                    via_work_order_review=False,
                    now_ts=now_ts,
                )
            elif new_state in ("IN_PROGRESS", "VERIFYING") and unmet_deps:
                raise GateViolationError(
                    f"Task {tid} blocked from '{new_state}' by unfinished prerequisite(s): {unmet_deps}"
                )
            elif new_state == "READY" and unmet_deps and state is not None:
                new_state = "BLOCKED"

            if new_state == "DONE":
                comp_ts = (cur["completed_at_epoch"] or now_ts) if was_done else now_ts
            else:
                comp_ts = None

            base_desc = scrub_potential_secrets(description.strip()) if (description is not None and description.strip()) else cur["description"]
            new_desc = base_desc
            if note and note.strip():
                safe_note = scrub_potential_secrets(note.strip())
                stamp = time.strftime("%H:%M:%S", time.localtime(now_ts))
                new_desc = f"{new_desc}\n[{stamp}] {safe_note}".strip() if new_desc else f"[{stamp}] {safe_note}"

            revoke_lease = new_state in ("BACKLOG", "READY")
            clear_lease = new_state in ("DONE", "BACKLOG", "READY")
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
        sub_rows = self.graph._conn.execute(
            "SELECT task_id FROM job_tasks WHERE parent_task_id = ? ORDER BY task_id ASC",
            (tid,),
        ).fetchall()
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
            "status": str(row["status"]),
            "assigned_by": str(row["assigned_by"]),
            "claimed_by": row["claimed_by"],
            "attempt_id": row["attempt_id"] if "attempt_id" in keys else None,
            "lease_token": row["lease_token"] if "lease_token" in keys else None,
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
            if cur_state in ("DONE", "BACKLOG", "VERIFYING"):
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
            if cur_tok and cur_exp > now_ts and cur_owner and cur_owner.upper() != who.upper():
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
                "snapshot_epoch": round(now_ts, 3),
            }
            if isinstance(extra_context, dict):
                ctx_snap.update(extra_context)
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
            self.graph._conn.commit()
            return {"ok": True, "task_id": tid, "lease_token": tok, "lease_expires_epoch": new_exp}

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
            cur_wo_status = str(wo_row["status"])
            cur_claimed_by = str(wo_row["claimed_by"] or "").strip()
            if cur_wo_status == "APPROVED":
                raise GateViolationError(f"Work Order {wo_id} is already APPROVED/closed")
            if cur_wo_status == "CLAIMED" and cur_claimed_by and cur_claimed_by.upper() != who_claim.upper():
                t_chk = self.graph._conn.execute("SELECT lease_expires_epoch FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
                if t_chk and float(t_chk["lease_expires_epoch"] or 0.0) > now_ts:
                    raise GateViolationError(
                        f"Atomic claim conflict: {wo_id} ({tid}) is already claimed by '{cur_claimed_by}'"
                    )
            lease_res = self.claim_task_lease(
                tid,
                owner=who_claim,
                lease_ttl_sec=lease_ttl_sec,
                work_order_id=wo_id,
                extra_context={
                    "objective": wo_row["objective"],
                    "repo_path": wo_row["repo_path"],
                    "git_branch_required": wo_row["git_branch_required"],
                    "allowed_paths": json.loads(wo_row["allowed_paths_json"] or "[]"),
                    "forbidden_paths": json.loads(wo_row["forbidden_paths_json"] or "[]"),
                    "acceptance_check": wo_row["acceptance_check"],
                },
            )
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
            self.graph._conn.commit()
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
            wo_status_up = str(wo_r["status"] or "").strip().upper()
            if wo_status_up == "APPROVED":
                raise GateViolationError(f"Work Order {wo_r['work_order_id']} is already APPROVED/closed")
            if wo_status_up == "QUEUED":
                raise GateViolationError(
                    f"Work Order {wo_r['work_order_id']} is QUEUED (unclaimed or lease revoked); claim before submitting"
                )
            eff_who = explicit_actor or str(wo_r["claimed_by"] or "AGY@HERDR").strip()[:48] or "AGY@HERDR"
            if t_row is None:
                return None, eff_who
            active_tok = str(t_row["lease_token"] or "").strip()
            active_att = str(t_row["active_attempt_id"] or "").strip()
            active_owner = str(t_row["lease_owner"] or "").strip()
            active_exp = float(t_row["lease_expires_epoch"] or 0.0)
            att_cnt_row = self.graph._conn.execute(
                "SELECT COUNT(*) AS c FROM task_attempts WHERE task_id = ?", (str(t_row["task_id"]),)
            ).fetchone()
            att_cnt = int(att_cnt_row["c"]) if att_cnt_row else 0
            sup_cnt_row = self.graph._conn.execute(
                "SELECT COUNT(*) AS c FROM task_attempts WHERE task_id = ? AND status IN ('SUPERSEDED', 'EXPIRED')",
                (str(t_row["task_id"]),),
            ).fetchone()
            sup_cnt = int(sup_cnt_row["c"]) if sup_cnt_row else 0
            if sup_cnt > 0 and not active_tok:
                raise GateViolationError(
                    f"Lease on {wo_r['work_order_id']} ({t_row['task_id']}) was revoked or expired; re-claim before submitting"
                )
            if att_cnt > 1 and not lease_token and not attempt_id:
                raise GateViolationError(
                    f"Explicit lease_token or attempt_id is required on {wo_r['work_order_id']} after task reassignment/re-lease"
                )
            if lease_token is not None and (not active_tok or lease_token != active_tok):
                raise GateViolationError(f"Stale worker lease_token rejected on {wo_r['work_order_id']} ({t_row['task_id']})")
            if attempt_id is not None and (not active_att or attempt_id != active_att):
                raise GateViolationError(
                    f"Stale attempt_id '{attempt_id}' rejected on {wo_r['work_order_id']} (active='{active_att}')"
                )
            if active_tok and active_exp > now_ts and active_owner:
                if explicit_actor is not None and active_owner.upper() != explicit_actor.upper():
                    raise GateViolationError(
                        f"Foreign worker '{explicit_actor}' fenced from submitting {wo_r['work_order_id']} leased by '{active_owner}'"
                    )
                eff_who = active_owner
            return (active_att or None), eff_who

        with self._immediate_tx():
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo_id = str(wo_row["work_order_id"])
            tid = str(wo_row["task_id"])
            repo_path = str(wo_row["repo_path"])
            t_cur = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (tid,)).fetchone()
            expected_att, who = _validate_submit_ownership_locked(t_cur, wo_row)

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
        run_acceptance_check: bool = False,
    ) -> Dict[str, Any]:
        """Gemma-Prime supervisor review: checks SubagentWorkOrderGate diff/branch rules, optional acceptance test execution, and terminal DONE gate."""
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

        with self._immediate_tx():
            wo_row = self._resolve_work_order_row_locked(work_order_or_task_id)
            wo = self._row_to_work_order(wo_row)
            t_cur = self.graph._conn.execute("SELECT * FROM job_tasks WHERE task_id = ?", (wo["task_id"],)).fetchone()
            reviewed_attempt_id = wo.get("attempt_id") or (t_cur["active_attempt_id"] if t_cur is not None else None)
            reviewed_wo_status = str(wo["status"])
            reviewed_wo_updated = float(wo["updated_at_epoch"])
            if want_approve and t_cur is not None:
                deps = json.loads(t_cur["depends_on_json"] or "[]")
                self._assert_done_gate_locked(
                    t_cur,
                    actor=who_rev,
                    depends_on_ids=deps,
                    artifact_or_commit=wo.get("commit_sha"),
                    via_work_order_review=True,
                    now_ts=now_ts,
                )

        repo_path = wo["repo_path"]
        active_branch, _ = _probe_git_branch_and_sha(repo_path) if os.path.isdir(repo_path) else (wo["git_branch_required"], None)
        gate_ok = True
        gate_err = ""
        verif_rc: Optional[int] = None
        verif_out = ""
        if want_approve:
            if wo["status"] != "SUBMITTED":
                gate_ok = False
                gate_err = f"Work Order {wo['work_order_id']} must be in SUBMITTED status before approval (status={wo['status']})"
            if gate_ok:
                gate = SubagentWorkOrderGate(self.cfg)
                order_obj = SubagentWorkOrder(
                    work_order_id=wo["work_order_id"],
                    issued_by_frame_id="spine_supervision",
                    objective=wo["objective"],
                    git_branch_required=wo["git_branch_required"],
                    repo_root=repo_path,
                    write_lease=WriteLease(
                        lease_id=str(wo.get("lease_token") or f"lease_{wo['work_order_id']}"),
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

            if gate_ok and run_acceptance_check and wo.get("acceptance_check"):
                from .sandbox import GemmaBubblewrapSandbox

                try:
                    safe_repo = self._assert_safe_repo_path(repo_path)
                    StorageBoundaryGate(self.cfg).assert_allowed_storage_path(
                        self.cfg.sandbox_tmp_dir, purpose="run work order acceptance check TMPDIR in bwrap on SSD"
                    )
                    sb = GemmaBubblewrapSandbox(self.cfg)
                    sb_res = sb.exec_command(
                        str(wo["acceptance_check"]),
                        cwd=safe_repo if os.path.isdir(safe_repo) else None,
                        timeout_sec=120.0,
                        write_lease=None,
                        share_net=False,
                        expose_herdr=False,
                    )
                    verif_rc = int(sb_res["return_code"])
                    combined_out = "\n".join(
                        part
                        for part in (
                            str(sb_res.get("stdout") or "").strip(),
                            str(sb_res.get("stderr") or "").strip(),
                        )
                        if part
                    )
                    verif_out = scrub_potential_secrets(combined_out[-1600:])
                    if verif_rc != 0 or not sb_res.get("ok", False):
                        gate_ok = False
                        gate_err = f"Acceptance check exited {verif_rc} in bwrap sandbox: {verif_out[-240:].strip()}"
                except (GateViolationError, OSError, subprocess.SubprocessError, ValueError) as exc:
                    verif_rc = -1
                    verif_out = scrub_potential_secrets(str(exc))
                    gate_ok = False
                    gate_err = f"Acceptance check sandbox gate error: {verif_out[:220]}"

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
            if t_now is not None and t_now["active_attempt_id"] and str(t_now["active_attempt_id"]) != str(reviewed_attempt_id or ""):
                raise GateViolationError(
                    f"Task {tid} was re-leased to attempt '{t_now['active_attempt_id']}' during review of '{reviewed_attempt_id}'; aborting stale review"
                )
            if final_approved and t_now is not None:
                deps_now = json.loads(t_now["depends_on_json"] or "[]")
                self._assert_done_gate_locked(
                    t_now,
                    actor=who_rev,
                    depends_on_ids=deps_now,
                    artifact_or_commit=wo.get("commit_sha"),
                    via_work_order_review=True,
                    now_ts=now_ts,
                )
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
                ran_and_passed = bool(final_approved and (verif_rc == 0 or not wo.get("acceptance_check")))
                att_new_status = "VERIFIED" if ran_and_passed else ("SUBMITTED" if final_approved else "FAILED")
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
                        wo.get("acceptance_check") if run_acceptance_check else None,
                        verif_rc,
                        verif_out or ("DIFF_GATE_ONLY (acceptance_check not executed)" if (final_approved and not ran_and_passed) else None),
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
