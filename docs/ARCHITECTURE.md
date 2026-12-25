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

## 5. Bidirectional Frontier Symbiosis (Subagents Out, Design Harness In)

Desktop Gemma does **not** try to out-type frontier cloud models at raw boilerplate generation, nor do stateless frontier models replace 24/7 local memory. Instead, the relationship runs in **both directions**:

1. **Outbound — Frontier Models as Stateless Subagents to Desktop Gemma:**
   * Desktop Gemma (`26B-A4B` + `E4B`) holds continuous 24/7 state: operator rules, architectural intent, open loops, causal failure history, and live hardware/repo proprioception.
   * When implementation or deep multi-file code surgery is needed, Desktop Gemma acts as the **Persistent Engineering Director**—compiling a tight, memory-grounded task brief + rule harness, dispatching stateless frontier coding subagents (Gemini, Claude, Codex) to write the code, and auditing their diffs/test results against the local salience graph before acceptance.
2. **Inbound — Frontier Models as Design Harnesses, Auditors & Teachers to Desktop Gemma:**
   * Frontier models design and stress-test Desktop Gemma's tool contracts, evaluation harnesses, and schema invariants.
   * During periodic consolidation reviews, frontier teachers audit high-salience episodic traces, resolve subtle ML/architectural blind spots, and distill verified trajectories into clean SFT/LoRA training sets—steadily raising Desktop Gemma's local comprehension without bloating runtime compute.

See [MEMORY_GRAPH_SPEC.md](MEMORY_GRAPH_SPEC.md) for the exact salience equations, decay dynamics, `AttentionFrame` wire schema, and SQLite graph DDL.
