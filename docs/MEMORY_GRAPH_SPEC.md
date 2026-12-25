# Salience-Weighted Time-Series & Proprioceptive Graph Specification

This specification defines the mathematical model, belief-revision semantics, `AttentionFrame` wire contract, and embedded SQLite WAL schema for **Desktop Gemma**'s memory engine.

All weights, time windows, and thresholds are read from named configuration variables (see [`.env.example`](../.env.example))—never hardcoded as magic constants.

---

## 1. Proprioceptive Episodic Grounding

In robotics and systems engineering, *what happened* is meaningless without *what state the system occupied when it happened*. Every episodic ingest records a **`ProprioceptiveSnapshot`** ($\mathbf{p}_t$):

```json
{
  "timestamp_utc": "2026-12-25T04:20:00Z",
  "monotonic_seq": 1042,
  "workspace": {
    "repo_root": "/home/robot/desktop-gemma",
    "git_branch": "feat/salience-graph",
    "head_sha": "a1b2c3d",
    "dirty_file_count": 2,
    "active_symbols": ["SalienceGraph", "AttentionFrame"]
  },
  "compute_and_ml": {
    "ram_available_mib": 42150,
    "ssd_available_mib": 51200,
    "gpu_arch": "sm_72",
    "last_command_exit_code": 0,
    "active_experiment_metrics": {}
  },
  "embodiment_ext": {
    "visual_scene_digest": null,
    "audio_scene_digest": null,
    "kinematic_state_digest": null
  }
}
```

* **Today (Text + Code + ML):** `workspace` and `compute_and_ml` populate automatically at every turn boundary.
* **Tomorrow (Vision + Audio + Robotics):** `embodiment_ext` lights up without schema migration because `Gemma-4-E4B-it` natively processes text, vision, and audio tokens into the same frame structure.

---

## 2. Salience Scoring & Coupled Temporal Decay

### 2.1 Ingest Salience ($S_0$)

At ingest time, the Steward (`Gemma-4-E4B-it`) + deterministic telemetry hooks compute initial salience $S_0(v) \in [0, 1]$:

$$S_0(v) = w_p E_{\text{pred}}(v) + w_c C_{\text{conseq}}(v) + w_u U_{\text{corr}}(v) + w_l L_{\text{loop}}(v) + w_r R_{\text{rule}}(v)$$

Where weights $(w_p, w_c, w_u, w_l, w_r)$ come from `SALIENCE_WEIGHT_*` and sum to $1.0$:
* $E_{\text{pred}} \in [0,1]$: **Prediction Error / Novelty** — surprise relative to nearest existing graph neighborhood ($1 - \max \cos(\mathbf{e}_v, \mathbf{e}_{\text{existing}})$).
* $C_{\text{conseq}} \in [0,1]$: **Consequence** — non-zero exit codes, crashes, architectural decisions, verified benchmark jumps, or hardware faults.
* $U_{\text{corr}} \in [0,1]$: **User Correction Signal** — explicit directional correction or preference override from the operator.
* $L_{\text{loop}} \in [0,1]$: **Commitment / Open Loop** — unresolved task, promised follow-up, or blocked dependency.
* $R_{\text{rule}} \in [0,1]$: **Rule Touch** — interaction with an active standing rule in `rule_registry`.

### 2.2 Salience-Coupled Forgetting ($\lambda(v)$)

Standard exponential decay forgets important lessons at the same rate as small talk. Desktop Gemma couples decay rate $\lambda(v)$ *inversely* to salience and open-loop state:

$$\lambda(v) = \begin{cases} 0, & \text{if } v.\text{status} = \text{'OPEN\_LOOP'} \;\lor\; v.\text{kind} = \text{'RULE'} \;\lor\; S_0(v) \ge \tau_{\text{lock}} \\ \dfrac{\ln 2}{T_{1/2}} \cdot \bigl(1 - S_0(v)\bigr), & \text{otherwise} \end{cases}$$

Where $T_{1/2} = \text{BASE\_DECAY\_HALF\_LIFE\_HOURS}$ and $\tau_{\text{lock}} = \text{HIGH\_SALIENCE\_LOCK\_THRESHOLD}$.
* **Noise ($S_0 \approx 0.05$):** Decays near full half-life speed and is garbage-collected during idle consolidation once retained weight drops below `LOW_SALIENCE_PRUNE_THRESHOLD`.
* **Open Loops & Hard Rules:** $\lambda(v) = 0$—they **cannot silently fade** until explicitly closed (`CLOSE_LOOP`) or superseded (`SUPERSEDES`).

### 2.3 Active Recall & Graph Spreading Score

When constructing the pre-turn `AttentionFrame` for query embedding $\mathbf{e}_q$ and current proprioceptive state $\mathbf{p}_{\text{now}}$ at time $t$:

$$\text{Score}(v, t) = A(v) \cdot S_0(v)\,e^{-\lambda(v)\Delta t} \cdot \bigl(1 + \alpha \ln(1 + n_{\text{recalls}})\bigr) \cdot \Bigl((1 - \beta)\cos(\mathbf{e}_v, \mathbf{e}_q) + \beta\,\text{Sim}_{\text{proprio}}(\mathbf{p}_v, \mathbf{p}_{\text{now}})\Bigr)$$

* $A(v) \in \{0, 1\}$ is the **Active Belief Gate** ($1$ if `ACTIVE`, $0$ if `SUPERSEDED` or `ARCHIVED`).
* Top-$K$ seed nodes spread activation 1 hop along weighted causal edges (`CAUSED`, `CORRECTED`, `BLOCKS`, `VERIFIED_BY`, `CO_OCCURRED_IN_STATE`) so recall brings back *cause and resolution together*, never an isolated symptom.

---

## 3. Cooperative Belief Revision ("Changing Its Mind")

When new evidence contradicts an older assumption or rule interpretation, the Steward does **not** scold the Executive model or leave both conflicting claims active in vector search:

1. Create new node $v_{\text{new}}$ capturing the updated fact/decision and the evidence that triggered the change.
2. Insert directed edge $v_{\text{new}} \xrightarrow{\text{SUPERSEDES}} v_{\text{old}}$ inside a single SQLite transaction.
3. Set $v_{\text{old}}.\text{status} = \text{'SUPERSEDED'}$ ($A(v_{\text{old}}) = 0$).

**Result:** $v_{\text{old}}$ never pollutes active context as current truth, yet traversing `SUPERSEDES` backward explains *what changed and why* whenever asked.

---

## 4. `AttentionFrame` Wire Contract (Steward $\rightarrow$ Executive)

Published into the live frame bus before every `Gemma-4-26B-A4B-it` invocation:

```json
{
  "frame_id": "af_20261225_001042",
  "created_at_utc": "2026-12-25T04:20:00.210Z",
  "mode": "ARCHITECT_READ_ONLY",
  "scene_summary": "Designing SQLite WAL salience graph and compiling sm_72 CUDA runtime on SSD.",
  "proprioception": {
    "repo_branch": "main",
    "ssd_free_gib": 68.0,
    "emmc_free_gib": 2.9,
    "write_lease_active": false
  },
  "enforced_rules": [
    "R-001: All model weights, caches, scratch, and builds MUST reside on verified SSD (/media/robot/c60f3495-...).",
    "R-002: Architect & comprehend code/ML by default; do not mutate repo source files without an explicit write lease."
  ],
  "open_loops": [
    {"loop_id": "L-01", "summary": "Verify Volta sm_72 runtime + benchmark Gemma-4-26B-A4B-it & E4B-it"}
  ],
  "causal_recalls": [
    {
      "node_id": "N-004",
      "kind": "DECISION",
      "salience": 0.94,
      "summary": "Selected cooperative Navigator (E4B) + Driver (26B-A4B MoE) with heartbeat GPU arbitration to avoid single-bus contention.",
      "linked_edges": ["SUPERSEDES -> N-001 (legacy cloud-only 16-container memoRable)"]
    }
  ]
}
```

### 4.1 Anti-Salience-Inflation Clamping & Frame Budget
To guarantee the graph never degrades into flat-RAG hoarding:
1. **Hard Anchor Requirement:** Let $H(v) \in \{0, 1\}$ indicate whether at least one deterministic anchor fired (operator correction $U_{\text{corr}} > 0$, non-zero exit/fault $C_{\text{conseq}} > 0$, open-loop commitment $L_{\text{loop}} > 0$, or explicit rule touch $R_{\text{rule}} > 0$). Whenever $H(v) = 0$, initial salience is clamped at the gate:
   $$S_0(v) \leftarrow \min\!\bigl(S_0(v),\; \text{SALIENCE\_LLM\_SUBJECTIVE\_CAP}\bigr)$$
2. **Hard Slot Eviction:** `causal_recalls` is capped at `ATTENTION_FRAME_MAX_RECALL_SLOTS`, `enforced_rules` at `ATTENTION_FRAME_MAX_RULES`, and serialized frame size at `ATTENTION_FRAME_MAX_TOKENS`.

---

## 5. `SubagentWorkOrder` Wire Contract (Desktop Gemma $\rightarrow$ Stateless Frontier Subagent)

When Desktop Gemma delegates code generation, testing, or design-harness verification to an external frontier subagent, raw chat pass-through is prohibited. The boundary gate requires a signed/validated `SubagentWorkOrder`:

```json
{
  "work_order_id": "wo_20261225_000019",
  "issued_by_frame_id": "af_20261225_001042",
  "objective": "Implement SQLite WAL salience graph store matching docs/MEMORY_GRAPH_SPEC.md Section 6 DDL.",
  "git_branch_required": "feat/salience-graph-store",
  "write_lease": {
    "granted": true,
    "allowed_paths": ["src/desktop_gemma/memory/", "tests/memory/"],
    "forbidden_paths": ["/dev/mmcblk0p1", "/tmp", ".env"]
  },
  "enforced_rules": [
    "No hardcoded time constants or magic numbers; read all thresholds from typed config.",
    "TMPDIR and test outputs must stay under DESKTOP_GEMMA_TMP_DIR on verified SSD."
  ],
  "acceptance_gate": {
    "verify_git_diff_scope": true,
    "required_commands": ["pytest -q tests/memory/"],
    "reject_unsolicited_files": true
  }
}
```

Any subagent response touching paths outside `write_lease.allowed_paths`, pushing to `main`, introducing magic constants, or failing `acceptance_gate` is deterministically rejected before merge.

---

## 6. Embedded SQLite WAL Graph Schema (DDL)

```sql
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
    node_id          TEXT    PRIMARY KEY,
    created_at_epoch REAL    NOT NULL,
    updated_at_epoch REAL    NOT NULL,
    kind             TEXT    NOT NULL CHECK (kind IN ('EPISODE','DECISION','CORRECTION','RULE','OPEN_LOOP','CONCEPT','PROCEDURAL')),
    status           TEXT    NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','OPEN_LOOP','CLOSED_LOOP','SUPERSEDED','PRUNED')),
    summary          TEXT    NOT NULL,
    detail_json      TEXT,
    salience_init    REAL    NOT NULL CHECK (salience_init >= 0.0 AND salience_init <= 1.0),
    decay_lambda     REAL    NOT NULL CHECK (decay_lambda >= 0.0),
    recall_count     INTEGER NOT NULL DEFAULT 0,
    last_recall_epoch REAL,
    snapshot_id      INTEGER REFERENCES proprioceptive_snapshots(snapshot_id),
    embedding_f32    BLOB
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
```
