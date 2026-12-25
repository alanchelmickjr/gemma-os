# Desktop Gemma — Cooperative Dual-Model & Proprioceptive Memory Architecture

> **Core Thesis:**
> 1. *Perfect memory is knowing what to forget.*
> 2. *Documents don't fix models; deterministic gates and cooperative pre-steering do.*
> 3. *Comprehension precedes execution: an AI co-architect for ML and systems engineering must deeply understand code, state, and failure modes—without recklessly mutating files uninvited.*

---

## 1. Why Standard AI Assistants & RAG Memory Fail

Most "coding assistants with memory" suffer from four structural failures:

1. **Flat Vector Hoarding ("Total Recall Curse"):** Dumping every transcript chunk into a vector database treats a discarded 6-month-old experiment identically to a critical constraint established 4 minutes ago. Without **salience scoring** and **coupled temporal decay**, recall degrades monotonically over time.
2. **Zero Proprioception:** Biological episodic memory is anchored to *embodied state*—what the organism was doing, sensing, and expecting when an event occurred. Standard AI logs text detached from git branch/diff state, process exit codes, tensor/training anomalies, or hardware thermals/memory pressure.
3. **Passive Prompt Rules:** Stuffing instructions into static markdown files fails over long sessions because attention dilutes. Behavioral guarantees require **deterministic gates at the boundary** plus **just-in-time working-frame curation**.
4. **Adversarial Multi-Agent Spin ("Tasmanian Devil" Pattern):** Pitting a "Judge LLM" against a "Generator LLM" after generation triggers defensive retry loops, latency spikes, and context pollution.

---

## 2. Cooperative Navigator + Driver Topology

Desktop Gemma runs **two Apache-2.0 Gemma 4 models cooperatively** on a single unified-memory node (reference target: **64 GB NVIDIA Jetson AGX Xavier**, Volta `sm_72`, ~25 GB total model RAM footprint, leaving >35 GB for OS, sensors, and ML workloads):

```mermaid
flowchart LR
    Stream["User / Repo / ML / Sensor Stream"] --> Gate["Deterministic Boundary Gate"]
    Gate --> Steward["Navigator & Rule-Steward\n(Gemma-4-E4B-it)"]
    Steward <--> Graph[("Salience + Temporal\nCausal Graph (SQLite WAL)")]
    Steward -->|"Publishes Scene (<350 ms)"| FrameBus[["Live Attention Frame\n(Working Scene Bus)"]]
    FrameBus -->|"<2 ms Read"| Executive["Executive ML & Code Brain\n(Gemma-4-26B-A4B-it MoE)"]
    Executive -->|"Verified Response / Spec"| Gate
    Executive -.->|"Idle Sleep Consolidation"| Adapters[("Procedural LoRA Habits\n& Training JSONL")]
```

### Role A: Navigator, Rule-Steward & Memory Scribe (`Gemma-4-E4B-it`)
* **Footprint:** ~4.6 GiB (`Q4_K_M`) + optional `0.92 GiB` `F16` vision projector (~35–45 tok/s on Volta; natively extensible to vision & raw audio).
* **Responsibilities:**
  * **Pre-Turn Scene Framing:** Before the `26B` model runs, `E4B` inspects incoming text + live **proprioceptive state**, recalls causal graph neighbors, selects *only* the user rules and open loops relevant right now, and writes a clean **Attention Frame**.
  * **Cooperative Supplementation (Never Adversarial Scolding):** Rather than letting `26B` generate blind and rejecting its output, `E4B` sets the rails *ahead* of generation. If new evidence invalidates an older assumption, `E4B` **changes its mind cleanly** by writing a `SUPERSEDES` graph edge—retiring the stale belief from active recall while preserving causal history.
  * **Continuous Salience Ingestion:** Scores every turn/event for prediction error, consequence, explicit user correction, and commitment loops—deciding immediately what enters long-term graph storage versus what decays out of the short working ring.

### Role B: Executive Code & ML Architect (`Gemma-4-26B-A4B-it`)
* **Footprint:** ~15.8 GiB (`UD-Q4_K_M`) + `1.11 GiB` `F16` vision projector (**26B total parameters** across **128 routed experts**, **3.8B active parameters per token**, 256K native context).
* **Responsibilities:**
  * Consumes the pre-built **Attention Frame** in `<2 ms` without mid-thought RAG thrashing (eliminating retrieval-induced hallucination).
  * Dedicates 100% of active expert capacity to **deep code comprehension, ML architecture analysis, debugging, mathematical/system verification, and agentic specification**.
  * **Architect-By-Default Policy (`ARCHITECT_READ_ONLY_DEFAULT=true`):** Understands, audits, diagnoses, and designs code/ML pipelines without directly mutating repository source files unless an explicit, bounded write-lease is opened.

---

## 3. Single-Bus GPU Heartbeat Arbitration

On unified-memory edge workstations (e.g., AGX Xavier's single `136.5 GB/s` LPDDR4x bus), firing two models concurrently splits memory bandwidth in half. Desktop Gemma enforces cooperative time-division multiplexing:

1. **`PHASE_PRE_FRAME` (`E4B` owns GPU, budget `STEWARD_PRETURN_BUDGET_MS`):** Extracts intent + proprioception, queries the salience graph, writes `AttentionFrame`.
2. **`PHASE_EXECUTIVE` (`26B-A4B` owns 100% of GPU):** Streams reasoning/analysis from the pinned `AttentionFrame`.
3. **`PHASE_POST_INGEST` (`E4B` owns GPU asynchronously):** Logs episode outcome, updates open loops, adjusts edge weights.
4. **`PHASE_IDLE_CONSOLIDATION` (Triggered after `IDLE_CONSOLIDATION_QUIET_SECONDS`):** Compresses episodic chains into semantic/procedural nodes, prunes decayed low-salience traces, and exports verified `(state, failure, correction)` tuples for periodic LoRA adapter crystallization.

---

## 4. Three Biological Tiers of Memory

| Tier | Biological Analog | Storage Medium | Timescale | Function |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | Prefrontal Working Scene | In-Memory / Redis / SQLite-WAL Ring | Milliseconds – Minutes | Current **Attention Frame**: active scene, proprioceptive state, open loops, active rules |
| **Tier 2** | Hippocampal Episodic & Causal Graph | SQLite WAL + Vector Index + Typed Edges | Hours – Months | Time-series episodes, causal graph (`CAUSED`, `CORRECTED`, `SUPERSEDES`), salience-coupled decay |
| **Tier 3** | Neocortical Procedural Instinct | Hot-Loaded `--lora` Adapters (50–150 MB) | Permanent | Repeated high-salience corrections & coding/ML instincts baked into weights (zero context-token cost) |

---

## 5. Inverted Hierarchy & Bidirectional Frontier Symbiosis

### 5.1 Why the Industry Hierarchy Is Inverted
Standard agent stacks place a **stateless cloud LLM** at the top as "orchestrator" and bolt on a markdown file or vector store underneath. Because an amnesiac cannot direct continuity, every new session restarts from zero and drifts within minutes.

Desktop Gemma flips that hierarchy right-side up:
* **Center of Gravity = Local, Stateful, Embodied Pair (`E4B` Steward + `26B-A4B` Executive):** Lives 24/7 with the operator, owning rules, open loops, causal failure history, and live machine/repo proprioception.
* **Frontier Cloud Models = Stateless Muscle Outbound & Mentors Inbound:**
  1. **Outbound (Subagents to Gemma):** Desktop Gemma acts as the **Persistent Engineering Director**—compiling a bounded work order + rule harness, hiring stateless frontier coding subagents (Gemini, Claude, Codex) for heavy multi-file implementation, and gating their returned diffs/test outputs against the local graph before acceptance.
  2. **Inbound (Design Harnesses & Teachers to Gemma):** Frontier models build and stress-test Desktop Gemma's evaluation harnesses/schemas, audit the causal graph during consolidation for ML/architectural blind spots, and distill verified trajectories into SFT/LoRA training sets.

---

## 6. Hard Anti-Drift Invariants (Context-Proofing Gates)

To prevent any future session, contributor, or subagent from eroding this architecture back into noisy RAG or uncontrolled agent sprawl, two invariants are enforced in code at the runtime gate:

### Invariant I — Anti-Salience-Inflation Gate
* **Failure Mode:** Left to unconstrained LLM scoring ("vibes"), small models grade nearly every turn `~0.85` important. Within weeks, the graph bloats back into flat-RAG hoarding.
* **Deterministic Enforcement:**
  1. **Subjective Ceiling (`SALIENCE_LLM_SUBJECTIVE_CAP`):** Unanchored LLM importance estimates are hard-capped (default `0.45`). Crossing into high-salience/lock territory requires **deterministic anchors**: explicit operator correction, non-zero exit code / hardware-state fault, active rule touch, or an explicit open-loop commitment.
  2. **Strict `AttentionFrame` Slot & Token Budget:** Each pre-turn frame enforces hard ceilings (`ATTENTION_FRAME_MAX_RECALL_SLOTS`, `ATTENTION_FRAME_MAX_RULES`, `ATTENTION_FRAME_MAX_TOKENS`), forcing competitive eviction of lower-ranked memories rather than unbounded context growth.

### Invariant II — Gated Subagent Work-Order Contract
* **Failure Mode:** Passing loose chat prose to a frontier coding subagent invites scope creep—"helpful" unrequested refactors, touched unrelated files, and violated local storage/branch rules.
* **Deterministic Enforcement (`SUBAGENT_REQUIRE_WORK_ORDER_CONTRACT=true`):**
  1. Desktop Gemma **never** forwards raw chat transcripts or open-ended write access to a subagent. It emits a typed `SubagentWorkOrder` specifying `allowed_paths`, `forbidden_paths`, `enforced_rules`, `write_lease`, and `acceptance_checks`.
  2. **Return Gate (`SUBAGENT_VERIFY_DIFF_AT_GATE=true`):** Every diff or artifact returned by a subagent is validated deterministically against `allowed_paths`, storage boundaries, branch rules, and acceptance checks *before* landing; out-of-scope edits are rejected automatically at the gate.

See [MEMORY_GRAPH_SPEC.md](MEMORY_GRAPH_SPEC.md) for the exact salience calibration formula, `AttentionFrame` & `SubagentWorkOrder` wire schemas, and SQLite graph DDL.
