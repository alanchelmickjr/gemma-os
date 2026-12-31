"""Embedded SQLite WAL Salience-Weighted Temporal & Proprioceptive Memory Graph.

Implements docs/MEMORY_GRAPH_SPEC.md:
- Proprioceptive episodic snapshots
- Salience-coupled decay & Invariant I anti-salience-inflation clamping
- Cooperative belief revision via SUPERSEDES edges ('changing its mind' cleanly)
- Open-loop lifecycle (decay locked at 0 until explicitly closed/superseded)
- 1-hop causal spreading recall
- Slot- and token-budgeted AttentionFrame assembly (<2 ms read path)
- Idle 'sleep' consolidation: low-salience pruning + LoRA SFT JSONL export
"""

import functools
import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import GemmaOSConfig
from .gates import GateViolationError, StorageBoundaryGate
from .proprioception import (
    ProprioceptiveSensor,
    ProprioceptiveSnapshot,
    proprioceptive_similarity,
)
from .realtime_trainer import OnlinePlasticityEngine, weighted_cosine_similarity
from .salience import (
    SalienceSignals,
    compute_decay_lambda,
    compute_initial_salience,
    compute_recall_score,
    deterministic_text_embedding,
    pack_f32,
    retained_salience,
    unpack_f32,
)
from .vault import scrub_potential_secrets

EmbedFn = Callable[[str], List[float]]
PRIORITY_TIERS = (
    "CRITICAL_LOCKED",
    "OPERATIONAL_HIGH",
    "EPISODIC_STANDARD",
    "EPHEMERAL_NOISE",
)

_SCHEMA_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS proprioceptive_snapshots (
    snapshot_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_epoch REAL    NOT NULL,
    repo_root        TEXT,
    git_branch       TEXT,
    head_sha         TEXT,
    ram_avail_mib    INTEGER,
    ssd_avail_mib    INTEGER,
    last_exit_code   INTEGER,
    payload_json     TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_nodes (
    node_id           TEXT    PRIMARY KEY,
    created_at_epoch  REAL    NOT NULL,
    updated_at_epoch  REAL    NOT NULL,
    kind              TEXT    NOT NULL CHECK (kind IN ('EPISODE','DECISION','CORRECTION','RULE','OPEN_LOOP','CONCEPT','PROCEDURAL')),
    status            TEXT    NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','OPEN_LOOP','CLOSED_LOOP','SUPERSEDED','PRUNED')),
    summary           TEXT    NOT NULL,
    detail_json       TEXT,
    salience_init     REAL    NOT NULL CHECK (salience_init >= 0.0 AND salience_init <= 1.0),
    decay_lambda      REAL    NOT NULL CHECK (decay_lambda >= 0.0),
    recall_count      INTEGER NOT NULL DEFAULT 0,
    last_recall_epoch REAL,
    snapshot_id       INTEGER REFERENCES proprioceptive_snapshots(snapshot_id),
    embedding_f32     BLOB
);

CREATE INDEX IF NOT EXISTS idx_nodes_status_salience
    ON memory_nodes(status, salience_init DESC, created_at_epoch DESC);

CREATE TABLE IF NOT EXISTS causal_edges (
    edge_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    src_node_id      TEXT    NOT NULL REFERENCES memory_nodes(node_id) ON DELETE CASCADE,
    dst_node_id      TEXT    NOT NULL REFERENCES memory_nodes(node_id) ON DELETE CASCADE,
    relation         TEXT    NOT NULL CHECK (relation IN ('CAUSED','CORRECTED','SUPERSEDES','BLOCKS','VERIFIED_BY','CO_OCCURRED_IN_STATE','DERIVED_FROM')),
    weight           REAL    NOT NULL DEFAULT 1.0,
    created_at_epoch REAL    NOT NULL,
    rationale        TEXT,
    UNIQUE(src_node_id, dst_node_id, relation)
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON causal_edges(src_node_id);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON causal_edges(dst_node_id);

CREATE TABLE IF NOT EXISTS attention_frames (
    frame_id         TEXT    PRIMARY KEY,
    created_at_epoch REAL    NOT NULL,
    frame_json       TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS consolidation_candidates (
    candidate_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_epoch REAL    NOT NULL,
    source_node_ids  TEXT    NOT NULL,
    sft_pair_json    TEXT    NOT NULL,
    exported_to_lora INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS temporal_dialogue_stream (
    turn_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_epoch  REAL    NOT NULL,
    channel           TEXT    NOT NULL DEFAULT 'TEXT',
    user_text         TEXT    NOT NULL,
    reply_text        TEXT    NOT NULL,
    frame_id          TEXT,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    elapsed_ms        REAL    NOT NULL DEFAULT 0.0,
    tokens_per_sec    REAL    NOT NULL DEFAULT 0.0,
    recalled_count    INTEGER NOT NULL DEFAULT 0,
    tool_count        INTEGER NOT NULL DEFAULT 0,
    salience_score    REAL    NOT NULL DEFAULT 0.0,
    pinned_high_value INTEGER NOT NULL DEFAULT 0,
    digest_node_id    TEXT,
    pipeline_timings_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_dialogue_stream_epoch
    ON temporal_dialogue_stream(created_at_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_dialogue_stream_pinned
    ON temporal_dialogue_stream(pinned_high_value, salience_score DESC, created_at_epoch DESC);
"""


def _approx_token_count(text: str) -> int:
    # Conservative ~3.8 chars/token estimate for JSON/code token budgeting
    return max(1, (len(text) + 3) // 4)


@dataclass
class RecalledMemory:
    node_id: str
    kind: str
    status: str
    summary: str
    score: float
    salience_init: float
    retained_salience: float
    priority: str = "EPISODIC_STANDARD"
    linked_edges: List[str] = field(default_factory=list)


def _extract_node_priority(kind: str, node_id: str, detail_json: Optional[str]) -> str:
    if kind == "RULE" or node_id.startswith("VAULT_REF:"):
        return "CRITICAL_LOCKED"
    if detail_json:
        try:
            obj = json.loads(str(detail_json))
            if isinstance(obj, dict) and obj.get("priority") in PRIORITY_TIERS:
                return str(obj["priority"])
        except (ValueError, TypeError):
            pass
    return "EPISODIC_STANDARD"


def _locked(fn):
    @functools.wraps(fn)
    def _wrapped(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)

    return _wrapped


class SalienceMemoryGraph:
    """Embedded SQLite WAL temporal-salience causal memory graph and frame store."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        db_path: Optional[str] = None,
        sensor: Optional[ProprioceptiveSensor] = None,
        embed_fn: Optional[EmbedFn] = None,
    ) -> None:
        self.cfg = cfg
        self.storage_gate = StorageBoundaryGate(cfg)
        target_db = db_path or cfg.memory_graph_db_path
        self.storage_gate.assert_allowed_storage_path(target_db, purpose="open SQLite memory graph")
        os.makedirs(os.path.dirname(os.path.abspath(target_db)), exist_ok=True)

        self.db_path = os.path.abspath(target_db)
        self.sensor = sensor or ProprioceptiveSensor(storage_root=cfg.storage_root)
        self.embed_fn: EmbedFn = embed_fn or deterministic_text_embedding
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_DDL)
        ds_cols = {
            str(c["name"])
            for c in self._conn.execute("PRAGMA table_info(temporal_dialogue_stream)").fetchall()
        }
        if "pipeline_timings_json" not in ds_cols:
            self._conn.execute("ALTER TABLE temporal_dialogue_stream ADD COLUMN pipeline_timings_json TEXT")
            self._conn.commit()
        probe_dim = max(1, len(self.embed_fn("dimension_probe")))
        self.plasticity = OnlinePlasticityEngine(cfg, self._conn, dim=probe_dim, lock=self._lock)

    @_locked
    def close(self) -> None:
        self._conn.close()

    def _record_snapshot(self, cur: sqlite3.Cursor, snap: ProprioceptiveSnapshot) -> int:
        cur.execute(
            """
            INSERT INTO proprioceptive_snapshots (
                created_at_epoch, repo_root, git_branch, head_sha,
                ram_avail_mib, ssd_avail_mib, last_exit_code, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snap.created_at_epoch,
                snap.repo_root,
                snap.git_branch,
                snap.head_sha,
                snap.ram_avail_mib,
                snap.ssd_avail_mib,
                snap.last_exit_code,
                snap.to_json(),
            ),
        )
        return int(cur.lastrowid)

    @_locked
    def ingest_node(
        self,
        *,
        kind: str,
        summary: str,
        signals: SalienceSignals,
        priority: str = "EPISODIC_STANDARD",
        detail: Optional[Dict[str, Any]] = None,
        snapshot: Optional[ProprioceptiveSnapshot] = None,
        edges: Optional[Sequence[Tuple[str, str, float, Optional[str]]]] = None,
        node_id: Optional[str] = None,
        now_epoch: Optional[float] = None,
    ) -> str:
        """Ingests a memory node with secret scrubbing, priority-tier retention, and causal edges."""
        prio = priority.strip().upper()
        if prio not in PRIORITY_TIERS:
            raise ValueError(f"Unknown priority '{priority}'; expected one of {PRIORITY_TIERS}")

        ts = now_epoch if now_epoch is not None else time.time()
        nid = node_id or f"mem_{uuid.uuid4().hex[:12]}"
        status = "OPEN_LOOP" if kind == "OPEN_LOOP" else "ACTIVE"
        safe_summary = scrub_potential_secrets(summary.strip())

        salience_init = compute_initial_salience(signals, self.cfg)
        decay_lambda = compute_decay_lambda(salience_init, kind, status, self.cfg)

        if prio == "CRITICAL_LOCKED":
            salience_init = 1.0
            decay_lambda = 0.0
        elif prio == "OPERATIONAL_HIGH":
            salience_init = max(salience_init, max(0.85, self.cfg.high_salience_lock_threshold))
            decay_lambda = 0.0
        elif prio == "EPHEMERAL_NOISE":
            salience_init = min(salience_init, 0.15)
            decay_lambda = max(decay_lambda * 2.0, 0.02)

        snap = snapshot or self.sensor.capture(now_epoch=ts)
        emb_blob = pack_f32(self.embed_fn(safe_summary))
        merged_detail = dict(detail or {})
        merged_detail["priority"] = prio
        if kind in ("CORRECTION", "PROCEDURAL"):
            merged_detail["operator_correction"] = (kind == "CORRECTION" and signals.user_correction >= 0.9
                                                   and merged_detail.get("origin", "operator") == "operator")
        detail_json = json.dumps(merged_detail, sort_keys=True)

        with self._conn:
            cur = self._conn.cursor()
            snap_id = self._record_snapshot(cur, snap)
            cur.execute(
                """
                INSERT INTO memory_nodes (
                    node_id, created_at_epoch, updated_at_epoch, kind, status,
                    summary, detail_json, salience_init, decay_lambda,
                    recall_count, last_recall_epoch, snapshot_id, embedding_f32
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (
                    nid,
                    ts,
                    ts,
                    kind,
                    status,
                    safe_summary,
                    detail_json,
                    salience_init,
                    decay_lambda,
                    snap_id,
                    emb_blob,
                ),
            )
            for rel, dst_id, weight, rationale in edges or ():
                cur.execute(
                    """
                    INSERT OR REPLACE INTO causal_edges (
                        src_node_id, dst_node_id, relation, weight, created_at_epoch, rationale
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (nid, dst_id, rel, float(weight), ts, rationale),
                )
        return nid

    @_locked
    def register_vault_pointer(
        self,
        key_name: str,
        description: str = "",
        now_epoch: Optional[float] = None,
    ) -> str:
        """Registers an immortal CRITICAL_LOCKED VAULT_REF:<key> pointer without secret values."""
        ts = now_epoch if now_epoch is not None else time.time()
        clean_key = key_name.strip()
        ptr_id = f"VAULT_REF:{clean_key}"
        desc_part = f" — {scrub_potential_secrets(description.strip())}" if description.strip() else ""
        ptr_summary = (
            f"{ptr_id}{desc_part} (Encrypted in GemmaOS SSD vault; invoke via gated vault API, never print secret)"
        )
        existing = self._conn.execute(
            "SELECT 1 FROM memory_nodes WHERE node_id = ?",
            (ptr_id,),
        ).fetchone()
        if existing:
            emb_blob = pack_f32(self.embed_fn(ptr_summary))
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE memory_nodes
                    SET summary = ?, status = 'ACTIVE', kind = 'PROCEDURAL',
                        salience_init = 1.0, decay_lambda = 0.0,
                        updated_at_epoch = ?, embedding_f32 = ?
                    WHERE node_id = ?
                    """,
                    (ptr_summary, ts, emb_blob, ptr_id),
                )
            return ptr_id

        return self.ingest_node(
            kind="PROCEDURAL",
            summary=ptr_summary,
            signals=SalienceSignals(
                prediction_error=1.0,
                consequence=1.0,
                user_correction=1.0,
                commitment_loop=1.0,
                rule_touch=1.0,
            ),
            priority="CRITICAL_LOCKED",
            node_id=ptr_id,
            now_epoch=ts,
        )

    @_locked
    def add_rule(
        self,
        rule_id: str,
        rule_summary: str,
        now_epoch: Optional[float] = None,
    ) -> str:
        """Registers or updates a hard standing rule (lambda = 0, never decays)."""
        ts = now_epoch if now_epoch is not None else time.time()
        safe_rule = scrub_potential_secrets(rule_summary.strip())
        existing = self._conn.execute(
            "SELECT 1 FROM memory_nodes WHERE node_id = ?",
            (rule_id,),
        ).fetchone()
        if existing:
            emb_blob = pack_f32(self.embed_fn(safe_rule))
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE memory_nodes
                    SET summary = ?, status = 'ACTIVE', kind = 'RULE',
                        salience_init = 1.0, decay_lambda = 0.0,
                        updated_at_epoch = ?, embedding_f32 = ?
                    WHERE node_id = ?
                    """,
                    (safe_rule, ts, emb_blob, rule_id),
                )
            return rule_id

        signals = SalienceSignals(
            prediction_error=1.0,
            consequence=1.0,
            user_correction=1.0,
            commitment_loop=1.0,
            rule_touch=1.0,
        )
        return self.ingest_node(
            kind="RULE",
            summary=safe_rule,
            signals=signals,
            priority="CRITICAL_LOCKED",
            node_id=rule_id,
            now_epoch=ts,
        )

    def ensure_core_standing_rules(self) -> List[str]:
        """Ensures Alan's core multi-agent engineering & execution rules are locked in active recall on boot."""
        core_rules = (
            (
                "R-PROGRESSIVE-REVIEW-AND-COMMITS",
                "Alan's Engineering Workflow: (1) Commit locally & liberally for EACH independent logic change (git commits are a free time machine). "
                "(2) Run progressive outside reviews: ask `codex` first -> empirically test assumptions, fix real issues & commit (`fix(codex-review)`) -> "
                "then run `claude` (`/review`) against the already-fixed commit -> test assumptions, fix real issues & commit (`fix(claude-review)`). "
                "(3) Never accept partial subagent/review output—if an agent's hook blocks `git`/`Bash`, redirect it to finish skipped files via `Read`. "
                "(4) Run full SSD test suite (and build when applicable) and `git push origin main` ONLY when the iteration is tested and green.",
            ),
            (
                "R-AGENT-ROUTING-HIERARCHY",
                "Herdr Agent Routing Hierarchy: (1) `codex` is PRIMARY for all communications (Gmail/Business/Personal/Client) and architecture/doc verification. "
                "(2) `agy` (Gemini/Antigravity) is master builder/coder and fallback for Personal communications ONLY when `codex` is busy. "
                "(3) `claude` is strictly for read-only code/logic review and research—NEVER route email, Gmail, or account communications to `claude`. "
                "(4) Queued or long-running `red_phone` calls attach an automatic Herdr `agent wait` completion trigger that wakes Gemma-Prime to process and report the reply when done—do NOT spam duplicate `red_phone` retries while waiting.",
            ),
        )
        ensured: List[str] = []
        for rid, summary in core_rules:
            self.add_rule(rid, summary)
            ensured.append(rid)
        return ensured

    @_locked
    def supersede_node(
        self,
        *,
        old_node_id: str,
        new_summary: str,
        rationale: str,
        signals: Optional[SalienceSignals] = None,
        kind: Optional[str] = None,
        snapshot: Optional[ProprioceptiveSnapshot] = None,
        new_node_id: Optional[str] = None,
        now_epoch: Optional[float] = None,
        allow_critical: bool = False,
    ) -> str:
        """Cooperatively 'changes its mind': retires old_node_id and links SUPERSEDES."""
        ts = now_epoch if now_epoch is not None else time.time()
        row = self._conn.execute(
            "SELECT kind, status, detail_json, embedding_f32 FROM memory_nodes WHERE node_id = ?",
            (old_node_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Cannot supersede unknown node '{old_node_id}'")

        old_kind = str(row["kind"])
        old_prio = _extract_node_priority(old_kind, old_node_id, row["detail_json"])
        if old_node_id.startswith("VAULT_REF:") or old_kind == "RULE":
            raise GateViolationError(
                f"Protected node '{old_node_id}' ({old_kind}) cannot be retired via supersede_node; "
                "update rules via add_rule and vault pointers via register_vault_pointer."
            )
        if old_prio == "CRITICAL_LOCKED" and not allow_critical:
            raise GateViolationError(
                f"CRITICAL_LOCKED memory '{old_node_id}' is protected against automatic superseding."
            )

        safe_new = scrub_potential_secrets(new_summary.strip())
        safe_why = scrub_potential_secrets(rationale.strip())
        target_kind = kind or old_kind
        eff_signals = signals or SalienceSignals(
            prediction_error=0.8,
            consequence=0.8,
            user_correction=1.0,
            rule_touch=0.5,
        )
        nid = new_node_id or f"mem_{uuid.uuid4().hex[:12]}"
        status = "OPEN_LOOP" if target_kind == "OPEN_LOOP" else "ACTIVE"
        salience_init = compute_initial_salience(eff_signals, self.cfg)
        decay_lambda = compute_decay_lambda(salience_init, target_kind, status, self.cfg)
        new_prio = "CRITICAL_LOCKED" if old_prio == "CRITICAL_LOCKED" else (
            "OPERATIONAL_HIGH" if salience_init >= self.cfg.high_salience_lock_threshold else "EPISODIC_STANDARD"
        )
        if new_prio == "CRITICAL_LOCKED":
            salience_init = 1.0
            decay_lambda = 0.0
        snap = snapshot or self.sensor.capture(now_epoch=ts)
        new_vec = self.embed_fn(safe_new)
        emb_blob = pack_f32(new_vec)

        with self._conn:
            cur = self._conn.cursor()
            snap_id = self._record_snapshot(cur, snap)
            cur.execute(
                """
                INSERT INTO memory_nodes (
                    node_id, created_at_epoch, updated_at_epoch, kind, status,
                    summary, detail_json, salience_init, decay_lambda,
                    recall_count, last_recall_epoch, snapshot_id, embedding_f32
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (
                    nid,
                    ts,
                    ts,
                    target_kind,
                    status,
                    safe_new,
                    json.dumps(
                        {"priority": new_prio, "supersedes": old_node_id, "rationale": safe_why,
                         "operator_correction": target_kind == "CORRECTION" and kind == "CORRECTION"},
                        sort_keys=True,
                    ),
                    salience_init,
                    decay_lambda,
                    snap_id,
                    emb_blob,
                ),
            )
            cur.execute(
                "UPDATE memory_nodes SET status = 'SUPERSEDED', updated_at_epoch = ? WHERE node_id = ?",
                (ts, old_node_id),
            )
            cur.execute(
                """
                INSERT OR REPLACE INTO causal_edges (
                    src_node_id, dst_node_id, relation, weight, created_at_epoch, rationale
                ) VALUES (?, ?, 'SUPERSEDES', 1.0, ?, ?)
                """,
                (nid, old_node_id, ts, safe_why),
            )

        old_vec = unpack_f32(row["embedding_f32"])
        if len(old_vec) == self.plasticity.dim and len(new_vec) == self.plasticity.dim:
            q_vec = self.embed_fn(f"{safe_why} {safe_new}")
            self.plasticity.train_online_step(q_vec, new_vec, old_vec, now_epoch=ts)
        return nid

    @_locked
    def record_recall_feedback(
        self,
        *,
        query: str,
        positive_node_id: str,
        negative_node_id: str,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, float]:
        """Executes a <5 ms T1 real-time contrastive update promoting positive_node_id over negative_node_id."""
        pos_row = self._conn.execute(
            "SELECT embedding_f32 FROM memory_nodes WHERE node_id = ?", (positive_node_id,)
        ).fetchone()
        neg_row = self._conn.execute(
            "SELECT embedding_f32 FROM memory_nodes WHERE node_id = ?", (negative_node_id,)
        ).fetchone()
        if pos_row is None or neg_row is None:
            raise KeyError("Both positive_node_id and negative_node_id must exist in memory_nodes")
        q_vec = self.embed_fn(query)
        pos_vec = unpack_f32(pos_row["embedding_f32"])
        neg_vec = unpack_f32(neg_row["embedding_f32"])
        return self.plasticity.train_online_step(
            q_vec, pos_vec, neg_vec, now_epoch=now_epoch
        )

    @_locked
    def close_open_loop(
        self,
        loop_node_id: str,
        resolution_summary: Optional[str] = None,
        now_epoch: Optional[float] = None,
    ) -> None:
        ts = now_epoch if now_epoch is not None else time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE memory_nodes SET status = 'CLOSED_LOOP', updated_at_epoch = ? WHERE node_id = ? AND status='OPEN_LOOP'",
                (ts, loop_node_id),
            )
            if not self._conn.execute("SELECT changes()").fetchone()[0]:
                raise GateViolationError("No matching open commitment")
        if resolution_summary:
            self.ingest_node(
                kind="DECISION",
                summary=resolution_summary,
                signals=SalienceSignals(consequence=0.8, commitment_loop=0.9),
                edges=[("VERIFIED_BY", loop_node_id, 1.0, "Closed open loop")],
                now_epoch=ts,
            )

    @_locked
    def explain_belief_lineage(self, node_id: str) -> List[Dict[str, Any]]:
        """Traces backward along SUPERSEDES edges to explain what changed and why."""
        lineage: List[Dict[str, Any]] = []
        current_id: Optional[str] = node_id
        visited = set()
        while current_id and current_id not in visited:
            visited.add(current_id)
            node_row = self._conn.execute(
                "SELECT node_id, kind, status, summary, created_at_epoch FROM memory_nodes WHERE node_id = ?",
                (current_id,),
            ).fetchone()
            if node_row is None:
                break
            edge_row = self._conn.execute(
                """
                SELECT dst_node_id, rationale FROM causal_edges
                WHERE src_node_id = ? AND relation = 'SUPERSEDES'
                LIMIT 1
                """,
                (current_id,),
            ).fetchone()
            lineage.append(
                {
                    "node_id": node_row["node_id"],
                    "kind": node_row["kind"],
                    "status": node_row["status"],
                    "summary": node_row["summary"],
                    "created_at_epoch": node_row["created_at_epoch"],
                    "superseded_node_id": edge_row["dst_node_id"] if edge_row else None,
                    "rationale": edge_row["rationale"] if edge_row else None,
                }
            )
            current_id = str(edge_row["dst_node_id"]) if edge_row else None
        return lineage

    def _linked_edge_descriptions(self, node_id: str) -> Tuple[List[str], List[Tuple[str, float]]]:
        """Returns human-readable 1-hop edge summaries + active neighbor IDs for spreading."""
        descriptions: List[str] = []
        active_neighbors: List[Tuple[str, float]] = []

        out_rows = self._conn.execute(
            """
            SELECT e.relation, e.dst_node_id, e.weight, e.rationale,
                   n.summary AS dst_summary, n.status AS dst_status
            FROM causal_edges e
            JOIN memory_nodes n ON n.node_id = e.dst_node_id
            WHERE e.src_node_id = ?
            """,
            (node_id,),
        ).fetchall()
        for r in out_rows:
            why = f" ({r['rationale']})" if r["rationale"] else ""
            descriptions.append(f"{r['relation']} -> {r['dst_node_id']}: {r['dst_summary'][:80]}{why}")
            if r["dst_status"] in ("ACTIVE", "OPEN_LOOP") and r["relation"] != "SUPERSEDES":
                active_neighbors.append((str(r["dst_node_id"]), float(r["weight"])))

        in_rows = self._conn.execute(
            """
            SELECT e.relation, e.src_node_id, e.weight, e.rationale,
                   n.summary AS src_summary, n.status AS src_status
            FROM causal_edges e
            JOIN memory_nodes n ON n.node_id = e.src_node_id
            WHERE e.dst_node_id = ?
            """,
            (node_id,),
        ).fetchall()
        for r in in_rows:
            if r["src_status"] in ("ACTIVE", "OPEN_LOOP"):
                descriptions.append(f"<- {r['relation']} {r['src_node_id']}: {r['src_summary'][:80]}")
                active_neighbors.append((str(r["src_node_id"]), float(r["weight"])))

        return descriptions, active_neighbors

    def _active_spine_linked_nodes_locked(self, query_low: str = "") -> Tuple[set, set]:
        """Returns (focused_task_node_ids, all_active_task_node_ids) for task-scoped relevance conditioning."""
        focused: set = set()
        all_linked: set = set()
        try:
            rows = self._conn.execute(
                """
                SELECT task_id, project_id, state, linked_node_id, title
                  FROM job_tasks
                 WHERE linked_node_id IS NOT NULL
                   AND state IN ('READY', 'IN_PROGRESS', 'VERIFYING', 'BLOCKED')
                """
            ).fetchall()
            for r in rows:
                nid = str(r["linked_node_id"] or "")
                if not nid:
                    continue
                all_linked.add(nid)
                tid_low = str(r["task_id"] or "").lower()
                pid_low = str(r["project_id"] or "").lower()
                st = str(r["state"] or "")
                if (
                    st in ("IN_PROGRESS", "VERIFYING")
                    or (query_low and tid_low and tid_low in query_low)
                    or (query_low and pid_low and pid_low.replace("proj_", "") in query_low)
                ):
                    focused.add(nid)
            if query_low:
                pm_rows = self._conn.execute(
                    """
                    SELECT pml.node_id, p.project_id, p.name
                      FROM project_memory_links pml
                      JOIN projects p ON p.project_id = pml.project_id
                     WHERE p.status = 'ACTIVE'
                    """
                ).fetchall()
                for pr in pm_rows:
                    p_name_low = str(pr["name"] or "").lower()
                    p_id_low = str(pr["project_id"] or "").lower().replace("proj_", "")
                    if (p_name_low and p_name_low in query_low) or (p_id_low and p_id_low in query_low):
                        nid_p = str(pr["node_id"])
                        all_linked.add(nid_p)
                        focused.add(nid_p)
        except sqlite3.OperationalError:
            pass
        return focused, all_linked

    @_locked
    def recall(
        self,
        query: str,
        *,
        current_snapshot: Optional[ProprioceptiveSnapshot] = None,
        max_slots: Optional[int] = None,
        now_epoch: Optional[float] = None,
        record_reinforcement: bool = True,
        for_attention_frame: bool = False,
        diagnostics_out: Optional[List[Dict[str, Any]]] = None,
    ) -> List[RecalledMemory]:
        """Ranks active non-rule memories by relevance-gated salience, proprioception, task links, and 2-hop graph spreading."""
        ts = now_epoch if now_epoch is not None else time.time()
        limit = max_slots if max_slots is not None else self.cfg.attention_frame_max_recall_slots
        snap_now = current_snapshot or self.sensor.capture(now_epoch=ts)
        q_vec = self.embed_fn(query)
        q_low = (query or "").lower()
        want_vault_ptr = any(
            kw in q_low for kw in ("vault", "sudo", "password", "secret", "credential", "root", "key")
        )
        focused_task_nodes, active_task_nodes = self._active_spine_linked_nodes_locked(q_low)

        rows = self._conn.execute(
            """
            SELECT n.*, s.payload_json AS snap_json
            FROM memory_nodes n
            LEFT JOIN proprioceptive_snapshots s ON s.snapshot_id = n.snapshot_id
            WHERE n.status IN ('ACTIVE', 'OPEN_LOOP') AND n.kind != 'RULE'
            """
        ).fetchall()

        base_scores: Dict[str, float] = {}
        sem_map: Dict[str, float] = {}
        proprio_map: Dict[str, float] = {}
        node_rows: Dict[str, sqlite3.Row] = {}
        retained_map: Dict[str, float] = {}
        metric_w = self.plasticity.get_weights()

        for row in rows:
            nid = str(row["node_id"])
            # In AttentionFrame assembly, OPEN_LOOP nodes already have their own dedicated section,
            # and VAULT_REF capability pointers only enter recalls when security/vault topics are queried.
            if for_attention_frame:
                if str(row["status"]) == "OPEN_LOOP":
                    continue
                if nid.startswith("VAULT_REF:") and not want_vault_ptr:
                    continue
            node_rows[nid] = row
            elapsed = max(0.0, ts - float(row["created_at_epoch"]))
            past_snap = (
                ProprioceptiveSnapshot.from_json(row["snap_json"])
                if row["snap_json"]
                else None
            )
            p_sim = proprioceptive_similarity(past_snap, snap_now)
            n_vec = unpack_f32(row["embedding_f32"])
            sem_cos = weighted_cosine_similarity(q_vec, n_vec, metric_w)
            is_task_linked = nid in active_task_nodes
            eff_lambda = 0.0 if is_task_linked else float(row["decay_lambda"])
            ret_sal = retained_salience(float(row["salience_init"]), eff_lambda, elapsed)
            retained_map[nid] = ret_sal
            sem_map[nid] = sem_cos
            proprio_map[nid] = p_sim
            score = compute_recall_score(
                is_active=True,
                salience_init=float(row["salience_init"]),
                decay_lambda_per_hour=eff_lambda,
                elapsed_seconds=elapsed,
                recall_count=int(row["recall_count"]),
                semantic_cosine=sem_cos,
                proprio_match=p_sim,
                cfg=self.cfg,
            )
            if is_task_linked:
                if nid in focused_task_nodes:
                    score += 0.16 * max(0.25, ret_sal)
                elif sem_cos >= 0.06 or not for_attention_frame:
                    score += 0.09 * max(0.25, ret_sal)
            base_scores[nid] = score

        # Damped 2-hop causal spreading boost from topically grounded seed candidates
        final_scores = dict(base_scores)
        spread_boost_map: Dict[str, float] = {nid: 0.0 for nid in base_scores}
        edge_desc_cache: Dict[str, List[str]] = {}
        top_seeds = [
            (sid, sc)
            for sid, sc in sorted(base_scores.items(), key=lambda kv: kv[1], reverse=True)
            if sem_map.get(sid, 0.0) >= 0.10 or sid in active_task_nodes
        ][: limit * 2]
        for seed_id, seed_score in top_seeds:
            seed_drive = max(seed_score, 0.55 * max(0.0, sem_map.get(seed_id, 0.0)))
            descs, hop1_neighbors = self._linked_edge_descriptions(seed_id)
            edge_desc_cache[seed_id] = descs
            for nbr1_id, w1 in hop1_neighbors:
                clamped_w1 = min(1.0, max(0.0, w1))
                if nbr1_id in final_scores:
                    nbr1_sal = max(0.35, retained_map.get(nbr1_id, 0.35))
                    b1 = 0.35 * seed_drive * clamped_w1 * nbr1_sal
                    final_scores[nbr1_id] += b1
                    spread_boost_map[nbr1_id] = spread_boost_map.get(nbr1_id, 0.0) + b1
                # 2nd-hop damped spreading weighted by target node's retained salience
                if nbr1_id not in edge_desc_cache:
                    d2, hop2_neighbors = self._linked_edge_descriptions(nbr1_id)
                    edge_desc_cache[nbr1_id] = d2
                else:
                    _, hop2_neighbors = self._linked_edge_descriptions(nbr1_id)
                for nbr2_id, w2 in hop2_neighbors:
                    if nbr2_id != seed_id and nbr2_id in final_scores:
                        nbr2_sal = max(0.35, retained_map.get(nbr2_id, 0.35))
                        b2 = 0.20 * seed_drive * clamped_w1 * min(1.0, max(0.0, w2)) * nbr2_sal
                        final_scores[nbr2_id] += b2
                        spread_boost_map[nbr2_id] = spread_boost_map.get(nbr2_id, 0.0) + b2

        min_score_floor = 0.025 if for_attention_frame else 0.0
        sorted_all = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
        ranked_ids = [
            nid for nid, sc in sorted_all if sc > min_score_floor
        ][:limit]

        if diagnostics_out is not None:
            selected_set = set(ranked_ids)
            for nid, sc in sorted_all[: max(limit * 3, 12)]:
                r_diag = node_rows[nid]
                diagnostics_out.append(
                    {
                        "node_id": nid,
                        "kind": str(r_diag["kind"]),
                        "priority": _extract_node_priority(str(r_diag["kind"]), nid, r_diag["detail_json"]),
                        "selected": nid in selected_set,
                        "sem_cos": round(sem_map.get(nid, 0.0), 4),
                        "proprio_match": round(proprio_map.get(nid, 0.0), 4),
                        "retained_salience": round(retained_map.get(nid, 0.0), 4),
                        "recall_count": int(r_diag["recall_count"]),
                        "task_linked": nid in active_task_nodes,
                        "base_score": round(base_scores.get(nid, 0.0), 5),
                        "spread_boost": round(spread_boost_map.get(nid, 0.0), 5),
                        "final_score": round(sc, 5),
                        "summary_preview": str(r_diag["summary"])[:110],
                    }
                )

        results: List[RecalledMemory] = []
        for nid in ranked_ids:
            r = node_rows[nid]
            descs = edge_desc_cache.get(nid)
            if descs is None:
                descs, _ = self._linked_edge_descriptions(nid)
            results.append(
                RecalledMemory(
                    node_id=nid,
                    kind=str(r["kind"]),
                    status=str(r["status"]),
                    summary=str(r["summary"]),
                    score=round(final_scores[nid], 5),
                    salience_init=round(float(r["salience_init"]), 4),
                    retained_salience=round(retained_map[nid], 4),
                    priority=_extract_node_priority(str(r["kind"]), nid, r["detail_json"]),
                    linked_edges=descs,
                )
            )

        if record_reinforcement and ranked_ids:
            # Only reinforce genuinely relevant recalls (sem_cos >= 0.10 or task-linked)
            # so zero-overlap fallback tie-breaks never accumulate a recall_count monopoly.
            reinforced_ids = [
                nid for nid in ranked_ids if sem_map.get(nid, 0.0) >= 0.10 or nid in active_task_nodes
            ]
            if reinforced_ids:
                with self._conn:
                    for nid in reinforced_ids:
                        self._conn.execute(
                            """
                            UPDATE memory_nodes
                            SET recall_count = recall_count + 1,
                                last_recall_epoch = ?,
                                updated_at_epoch = ?
                            WHERE node_id = ?
                            """,
                            (ts, ts, nid),
                        )
        return results

    @_locked
    def list_active_rules(self, max_rules: Optional[int] = None) -> List[Dict[str, Any]]:
        if max_rules is None:
            rows = self._conn.execute(
                """
                SELECT node_id, summary, salience_init
                FROM memory_nodes
                WHERE status = 'ACTIVE' AND kind = 'RULE'
                ORDER BY salience_init DESC, created_at_epoch ASC
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT node_id, summary, salience_init
                FROM memory_nodes
                WHERE status = 'ACTIVE' AND kind = 'RULE'
                ORDER BY salience_init DESC, created_at_epoch ASC
                LIMIT ?
                """,
                (max(1, int(max_rules)),),
            ).fetchall()
        return [{"rule_id": r["node_id"], "summary": r["summary"]} for r in rows]

    @_locked
    def list_open_loops(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT node_id, summary, created_at_epoch
            FROM memory_nodes
            WHERE status = 'OPEN_LOOP'
            ORDER BY salience_init DESC, created_at_epoch ASC
            """
        ).fetchall()
        return [{"loop_id": r["node_id"], "summary": r["summary"]} for r in rows]

    @_locked
    def reinforce_admitted_recalls(
        self,
        node_ids: List[str],
        *,
        now_epoch: Optional[float] = None,
    ) -> int:
        """Increments exposure recall_count strictly for memories that actually reached the final prompt."""
        clean_ids = [str(nid).strip() for nid in (node_ids or []) if str(nid).strip()]
        if not clean_ids:
            return 0
        ts = now_epoch if now_epoch is not None else time.time()
        with self._conn:
            for nid in clean_ids:
                self._conn.execute(
                    """
                    UPDATE memory_nodes
                       SET recall_count = recall_count + 1,
                           last_recall_epoch = ?,
                           updated_at_epoch = ?
                     WHERE node_id = ?
                    """,
                    (ts, ts, nid),
                )
        return len(clean_ids)

    @_locked
    def build_attention_frame(
        self,
        *,
        query: str,
        scene_summary: str,
        snapshot: Optional[ProprioceptiveSnapshot] = None,
        write_lease_active: bool = False,
        now_epoch: Optional[float] = None,
        diagnostics_out: Optional[Dict[str, Any]] = None,
        read_only: bool = False,
        defer_reinforcement: bool = False,
    ) -> Dict[str, Any]:
        """Constructs, token-budgets, and (unless read_only) persists the pre-turn AttentionFrame."""
        ts = now_epoch if now_epoch is not None else time.time()
        snap = snapshot or self.sensor.capture(now_epoch=ts)
        frame_id = f"af_{int(ts)}_{uuid.uuid4().hex[:8]}"

        rules = self.list_active_rules(max_rules=self.cfg.attention_frame_max_rules)
        open_loops = self.list_open_loops()
        cand_diag: List[Dict[str, Any]] = []
        recalls = self.recall(
            query,
            current_snapshot=snap,
            max_slots=self.cfg.attention_frame_max_recall_slots,
            now_epoch=ts,
            record_reinforcement=False,
            for_attention_frame=True,
            diagnostics_out=cand_diag,
        )

        mode = (
            "WRITE_LEASE_GRANTED"
            if write_lease_active
            else ("ARCHITECT_READ_ONLY" if self.cfg.architect_read_only_default else "STANDARD")
        )

        recall_dicts = [
            {
                "node_id": rc.node_id,
                "kind": rc.kind,
                "priority": rc.priority,
                "score": rc.score,
                "salience": rc.retained_salience,
                "summary": rc.summary,
                "linked_edges": rc.linked_edges,
            }
            for rc in recalls
        ]

        frame: Dict[str, Any] = {
            "frame_id": frame_id,
            "created_at_epoch": ts,
            "mode": mode,
            "scene_summary": scene_summary.strip(),
            "proprioception": {
                "repo_root": snap.repo_root,
                "git_branch": snap.git_branch,
                "head_sha": snap.head_sha,
                "dirty_file_count": snap.dirty_file_count,
                "ram_avail_mib": snap.ram_avail_mib,
                "ssd_avail_mib": snap.ssd_avail_mib,
                "emmc_avail_mib": snap.emmc_avail_mib,
                "max_thermal_c": snap.max_thermal_c,
                "last_exit_code": snap.last_exit_code,
                "write_lease_active": write_lease_active,
            },
            "enforced_rules": [f"{r['rule_id']}: {r['summary']}" for r in rules],
            "open_loops": open_loops,
            "causal_recalls": recall_dicts,
        }

        # Enforce hard ATTENTION_FRAME_MAX_TOKENS ceiling by evicting lowest-ranked recalls first
        evicted_by_token_cap: List[str] = []
        while (
            frame["causal_recalls"]
            and _approx_token_count(json.dumps(frame)) > self.cfg.attention_frame_max_tokens
        ):
            dropped = frame["causal_recalls"].pop()
            if isinstance(dropped, dict) and dropped.get("node_id"):
                evicted_by_token_cap.append(str(dropped["node_id"]))

        if diagnostics_out is not None:
            diagnostics_out["candidates"] = cand_diag
            diagnostics_out["evicted_by_token_cap"] = evicted_by_token_cap

        # Post-trimming reinforcement (Codex app-o-matic invariant): reinforce ONLY memories
        # that actually survived ATTENTION_FRAME_MAX_TOKENS eviction AND met topical/task admission!
        admitted_Lookup = {
            str(d["node_id"]): d for d in cand_diag if d.get("sem_cos", 0.0) >= 0.10 or d.get("task_linked")
        }
        surviving_reinforce_ids = [
            str(rc["node_id"])
            for rc in frame["causal_recalls"]
            if isinstance(rc, dict) and str(rc.get("node_id")) in admitted_Lookup
        ]
        if diagnostics_out is not None:
            diagnostics_out["reinforce_eligible_ids"] = list(surviving_reinforce_ids)

        if not read_only and not defer_reinforcement and surviving_reinforce_ids:
            with self._conn:
                for nid in surviving_reinforce_ids:
                    self._conn.execute(
                        """
                        UPDATE memory_nodes
                        SET recall_count = recall_count + 1,
                            last_recall_epoch = ?,
                            updated_at_epoch = ?
                        WHERE node_id = ?
                        """,
                        (ts, ts, nid),
                    )

        if not read_only:
            serialized = json.dumps(frame, sort_keys=True)
            with self._conn:
                self._conn.execute(
                    "INSERT INTO attention_frames (frame_id, created_at_epoch, frame_json) VALUES (?, ?, ?)",
                    (frame_id, ts, serialized),
                )
        return frame

    @_locked
    def get_latest_attention_frame(self) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT frame_json FROM attention_frames ORDER BY created_at_epoch DESC LIMIT 1"
        ).fetchone()
        return json.loads(row["frame_json"]) if row else None

    @_locked
    def run_consolidation_cycle(
        self,
        *,
        now_epoch: Optional[float] = None,
        export_jsonl: bool = True,
    ) -> Dict[str, int]:
        """Idle 'sleep' cycle: prunes decayed noise and exports verified correction traces for LoRA."""
        ts = now_epoch if now_epoch is not None else time.time()
        rows = self._conn.execute(
            """
            SELECT node_id, kind, status, summary, detail_json, salience_init, decay_lambda, created_at_epoch
            FROM memory_nodes
            WHERE status = 'ACTIVE' AND kind NOT IN ('RULE', 'OPEN_LOOP')
            """
        ).fetchall()

        to_prune: List[str] = []
        new_candidates = 0

        for r in rows:
            nid = str(r["node_id"])
            prio = _extract_node_priority(str(r["kind"]), nid, r["detail_json"])
            lam = float(r["decay_lambda"])
            elapsed = max(0.0, ts - float(r["created_at_epoch"]))
            ret = retained_salience(float(r["salience_init"]), lam, elapsed)
            if (
                lam > 0.0
                and prio not in ("CRITICAL_LOCKED", "OPERATIONAL_HIGH")
                and ret < self.cfg.low_salience_prune_threshold
            ):
                to_prune.append(nid)
            elif (r["kind"] == "CORRECTION" and float(r["salience_init"]) >= self.cfg.high_salience_lock_threshold
                  and json.loads(r["detail_json"] or "{}").get("operator_correction") is True):
                nid = str(r["node_id"])
                exists = self._conn.execute(
                    "SELECT 1 FROM consolidation_candidates WHERE source_node_ids = ? LIMIT 1",
                    (nid,),
                ).fetchone()
                if not exists:
                    pair_payload = json.dumps(
                        {
                            "node_id": nid,
                            "kind": r["kind"],
                            "instruction": "Apply operator behavioral/architectural correction consistently.",
                            "lesson": r["summary"],
                            "detail": json.loads(r["detail_json"]) if r["detail_json"] else None,
                        },
                        sort_keys=True,
                    )
                    with self._conn:
                        self._conn.execute(
                            """
                            INSERT INTO consolidation_candidates (
                                created_at_epoch, source_node_ids, sft_pair_json, exported_to_lora
                            ) VALUES (?, ?, ?, 0)
                            """,
                            (ts, nid, pair_payload),
                        )
                    new_candidates += 1

        if to_prune:
            with self._conn:
                for nid in to_prune:
                    self._conn.execute(
                        "UPDATE memory_nodes SET status = 'PRUNED', updated_at_epoch = ? WHERE node_id = ?",
                        (ts, nid),
                    )

        exported_count = 0
        if export_jsonl:
            unexported = self._conn.execute(
                "SELECT candidate_id, sft_pair_json FROM consolidation_candidates WHERE exported_to_lora = 0"
            ).fetchall()
            if unexported:
                self.storage_gate.assert_allowed_storage_path(
                    self.cfg.lora_dataset_export_dir, purpose="export LoRA consolidation JSONL"
                )
                os.makedirs(self.cfg.lora_dataset_export_dir, exist_ok=True)
                out_file = os.path.join(self.cfg.lora_dataset_export_dir, "consolidated_lessons.jsonl")
                with open(out_file, "a", encoding="utf-8") as fh:
                    for row in unexported:
                        fh.write(str(row["sft_pair_json"]) + "\n")
                        exported_count += 1
                with self._conn:
                    for row in unexported:
                        self._conn.execute(
                            "UPDATE consolidation_candidates SET exported_to_lora = 1 WHERE candidate_id = ?",
                            (int(row["candidate_id"]),),
                        )

        return {
            "pruned_nodes": len(to_prune),
            "queued_lora_candidates": new_candidates,
            "exported_lora_records": exported_count,
        }

    @_locked
    def get_telemetry_summary(self, now_epoch: Optional[float] = None) -> Dict[str, Any]:
        """Aggregates live memory, salience, priority-tier, causal-edge, and retrieval metrics."""
        ts = now_epoch if now_epoch is not None else time.time()

        status_counts: Dict[str, int] = {
            "ACTIVE": 0,
            "OPEN_LOOP": 0,
            "CLOSED_LOOP": 0,
            "SUPERSEDED": 0,
            "PRUNED": 0,
        }
        for row in self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM memory_nodes GROUP BY status"
        ).fetchall():
            status_counts[str(row["status"])] = int(row["cnt"])

        kind_counts: Dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT kind, COUNT(*) AS cnt FROM memory_nodes WHERE status IN ('ACTIVE', 'OPEN_LOOP') GROUP BY kind"
        ).fetchall():
            kind_counts[str(row["kind"])] = int(row["cnt"])

        priority_counts: Dict[str, int] = {p: 0 for p in PRIORITY_TIERS}
        active_rows = self._conn.execute(
            """
            SELECT node_id, kind, status, summary, detail_json, salience_init,
                   decay_lambda, recall_count, last_recall_epoch, created_at_epoch
            FROM memory_nodes
            WHERE status IN ('ACTIVE', 'OPEN_LOOP')
            """
        ).fetchall()

        retained_values: List[float] = []
        locked_immortal = 0
        scored_nodes: List[Dict[str, Any]] = []

        for r in active_rows:
            nid = str(r["node_id"])
            elapsed = max(0.0, ts - float(r["created_at_epoch"]))
            lam = float(r["decay_lambda"])
            s_init = float(r["salience_init"])
            ret = retained_salience(s_init, lam, elapsed)
            retained_values.append(ret)
            if lam == 0.0:
                locked_immortal += 1

            prio = "EPISODIC_STANDARD"
            if r["detail_json"]:
                try:
                    d_obj = json.loads(str(r["detail_json"]))
                    if isinstance(d_obj, dict) and d_obj.get("priority") in PRIORITY_TIERS:
                        prio = str(d_obj["priority"])
                except (ValueError, TypeError):
                    pass
            if r["kind"] == "RULE" or nid.startswith("VAULT_REF:"):
                prio = "CRITICAL_LOCKED"
            priority_counts[prio] = priority_counts.get(prio, 0) + 1

            scored_nodes.append(
                {
                    "node_id": nid,
                    "kind": str(r["kind"]),
                    "status": str(r["status"]),
                    "priority": prio,
                    "summary": str(r["summary"]),
                    "salience_init": round(s_init, 4),
                    "retained_salience": round(ret, 4),
                    "decay_lambda": round(lam, 6),
                    "recall_count": int(r["recall_count"]),
                    "created_at_epoch": float(r["created_at_epoch"]),
                }
            )

        scored_nodes.sort(
            key=lambda x: (x["retained_salience"] + 0.05 * min(x["recall_count"], 10), x["created_at_epoch"]),
            reverse=True,
        )

        edge_counts: Dict[str, int] = {}
        total_edges = 0
        for row in self._conn.execute(
            "SELECT relation, COUNT(*) AS cnt FROM causal_edges GROUP BY relation"
        ).fetchall():
            cnt = int(row["cnt"])
            edge_counts[str(row["relation"])] = cnt
            total_edges += cnt

        rec_agg = self._conn.execute(
            """
            SELECT COALESCE(SUM(recall_count), 0) AS total_hits,
                   COALESCE(SUM(CASE WHEN recall_count > 0 THEN 1 ELSE 0 END), 0) AS unique_recalled
            FROM memory_nodes
            """
        ).fetchone()
        frames_cnt = int(
            self._conn.execute("SELECT COUNT(*) AS cnt FROM attention_frames").fetchone()["cnt"]
        )
        lora_cnt = int(
            self._conn.execute("SELECT COUNT(*) AS cnt FROM consolidation_candidates").fetchone()["cnt"]
        )

        db_size_kib = 0.0
        if os.path.isfile(self.db_path):
            db_size_kib = round(os.path.getsize(self.db_path) / 1024.0, 2)

        mean_sal = round(sum(retained_values) / len(retained_values), 4) if retained_values else 0.0
        max_sal = round(max(retained_values), 4) if retained_values else 0.0

        stream_agg = self._conn.execute(
            """
            SELECT COUNT(*) AS turns_cnt,
                   COALESCE(SUM(CASE WHEN pinned_high_value = 1 THEN 1 ELSE 0 END), 0) AS pinned_cnt,
                   COALESCE(SUM(completion_tokens), 0) AS total_comp_tokens
            FROM temporal_dialogue_stream
            """
        ).fetchone()

        return {
            "status_counts": status_counts,
            "kind_counts": kind_counts,
            "priority_counts": priority_counts,
            "active_total": len(active_rows),
            "locked_immortal_nodes": locked_immortal,
            "mean_retained_salience": mean_sal,
            "max_retained_salience": max_sal,
            "edge_counts": edge_counts,
            "total_edges": total_edges,
            "total_recall_hits": int(rec_agg["total_hits"]),
            "recalled_unique_nodes": int(rec_agg["unique_recalled"]),
            "frames_published": frames_cnt,
            "lora_candidates_total": lora_cnt,
            "dialogue_turns_total": int(stream_agg["turns_cnt"]),
            "pinned_high_value_turns": int(stream_agg["pinned_cnt"]),
            "total_completion_tokens": int(stream_agg["total_comp_tokens"]),
            "db_size_kib": db_size_kib,
            "top_memories": scored_nodes[:10],
            "latest_frame": self.get_latest_attention_frame(),
            "active_rules": self.list_active_rules(),
            "open_loops": self.list_open_loops(),
            "plasticity": self.plasticity.get_status(),
        }

    @_locked
    def append_dialogue_turn(
        self,
        *,
        user_text: str,
        reply_text: str,
        channel: str = "TEXT",
        frame_id: Optional[str] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: float = 0.0,
        tokens_per_sec: float = 0.0,
        recalled_count: int = 0,
        tool_count: int = 0,
        salience_score: float = 0.0,
        pinned_high_value: bool = False,
        digest_node_id: Optional[str] = None,
        pipeline_timings: Optional[Dict[str, Any]] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = float(now_epoch if now_epoch is not None else time.time())
        ch = (channel or "TEXT").strip().upper()
        safe_u = scrub_potential_secrets(user_text or "")
        safe_r = scrub_potential_secrets(reply_text or "")
        timings_json = json.dumps(pipeline_timings, sort_keys=True) if isinstance(pipeline_timings, dict) else None
        cur = self._conn.execute(
            """
            INSERT INTO temporal_dialogue_stream (
                created_at_epoch, channel, user_text, reply_text, frame_id,
                prompt_tokens, completion_tokens, elapsed_ms, tokens_per_sec,
                recalled_count, tool_count, salience_score, pinned_high_value,
                digest_node_id, pipeline_timings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                ch,
                safe_u,
                safe_r,
                frame_id,
                int(prompt_tokens),
                int(completion_tokens),
                round(float(elapsed_ms), 1),
                round(float(tokens_per_sec), 2),
                int(recalled_count),
                int(tool_count),
                round(float(salience_score), 4),
                1 if pinned_high_value else 0,
                digest_node_id,
                timings_json,
            ),
        )
        self._conn.commit()
        turn_id = int(cur.lastrowid or 0)
        return {
            "turn_id": turn_id,
            "created_at_epoch": ts,
            "channel": ch,
            "user_text": safe_u,
            "reply_text": safe_r,
            "frame_id": frame_id,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "elapsed_ms": round(float(elapsed_ms), 1),
            "tokens_per_sec": round(float(tokens_per_sec), 2),
            "recalled_count": int(recalled_count),
            "tool_count": int(tool_count),
            "salience_score": round(float(salience_score), 4),
            "pinned_high_value": bool(pinned_high_value),
            "digest_node_id": digest_node_id,
            "pipeline_timings": pipeline_timings,
        }

    @_locked
    def update_dialogue_turn_timings(
        self,
        turn_id: int,
        pipeline_timings: Dict[str, Any],
    ) -> None:
        self._conn.execute(
            "UPDATE temporal_dialogue_stream SET pipeline_timings_json = ? WHERE turn_id = ?",
            (json.dumps(pipeline_timings, sort_keys=True), int(turn_id)),
        )
        self._conn.commit()

    @_locked
    def update_dialogue_turn_digest(
        self,
        turn_id: int,
        *,
        salience_score: float,
        pinned_high_value: bool,
        digest_node_id: Optional[str] = None,
    ) -> None:
        self._conn.execute(
            """
            UPDATE temporal_dialogue_stream
               SET salience_score = ?,
                   pinned_high_value = ?,
                   digest_node_id = COALESCE(?, digest_node_id)
             WHERE turn_id = ?
            """,
            (
                round(float(salience_score), 4),
                1 if pinned_high_value else 0,
                digest_node_id,
                int(turn_id),
            ),
        )
        self._conn.commit()

    @_locked
    def list_dialogue_turns(
        self,
        *,
        limit: int = 80,
        pinned_only: bool = False,
    ) -> List[Dict[str, Any]]:
        lim = max(1, min(500, int(limit)))
        if pinned_only:
            rows = self._conn.execute(
                """
                SELECT * FROM temporal_dialogue_stream
                 WHERE pinned_high_value = 1
                 ORDER BY salience_score DESC, created_at_epoch DESC
                 LIMIT ?
                """,
                (lim,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM temporal_dialogue_stream
                 ORDER BY created_at_epoch DESC, turn_id DESC
                 LIMIT ?
                """,
                (lim,),
            ).fetchall()
            rows = list(reversed(rows))

        out_turns: List[Dict[str, Any]] = []
        for r in rows:
            pt_obj = None
            raw_pt = r["pipeline_timings_json"] if "pipeline_timings_json" in r.keys() else None
            if raw_pt:
                try:
                    pt_obj = json.loads(str(raw_pt))
                except (ValueError, TypeError):
                    pt_obj = None
            out_turns.append(
                {
                    "turn_id": int(r["turn_id"]),
                    "created_at_epoch": float(r["created_at_epoch"]),
                    "channel": str(r["channel"]),
                    "user_text": str(r["user_text"]),
                    "reply_text": str(r["reply_text"]),
                    "frame_id": r["frame_id"],
                    "prompt_tokens": int(r["prompt_tokens"]),
                    "completion_tokens": int(r["completion_tokens"]),
                    "elapsed_ms": float(r["elapsed_ms"]),
                    "tokens_per_sec": float(r["tokens_per_sec"]),
                    "recalled_count": int(r["recalled_count"]),
                    "tool_count": int(r["tool_count"]),
                    "salience_score": float(r["salience_score"]),
                    "pinned_high_value": bool(r["pinned_high_value"]),
                    "digest_node_id": r["digest_node_id"],
                    "pipeline_timings": pt_obj,
                }
            )
        return out_turns
