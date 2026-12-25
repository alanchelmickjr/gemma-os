# Desktop Gemma

**A local-first, cooperative dual-Gemma-4 ML & code architecture assistant with proprioceptive, salience-weighted temporal graph memory.**

Licensed under **Apache 2.0**. Built and verified on a **64 GB NVIDIA Jetson AGX Xavier** (Volta `sm_72`, unified memory)—designed for engineers and researchers who need a 24/7 local co-architect that *understands* codebases, ML pipelines, and embodied system state without flat-RAG amnesia or uninvited file mutations.

---

## Why Desktop Gemma Exists

1. **AI Memory Is Broken by Default:** Dumping every chat log into a flat vector store guarantees noise accumulation. Perfect memory is **knowing what to forget**—coupling exponential decay inversely to **salience** (prediction error, consequence, operator corrections, and open commitments) while anchoring every episode to **proprioceptive system state**.
2. **Cooperative Navigator + Driver (No "Tasmanian Devil" Loops):** Pitting a critic model against a generator model after generation causes adversarial retry storms. Desktop Gemma runs two Gemma 4 models *cooperatively*:
   * **Navigator / Rule-Steward (`Gemma-4-E4B-it`):** Always-on 24/7 memory scribe and rule holder. Evaluates proprioceptive state, traverses the causal graph, updates beliefs cleanly via `SUPERSEDES` edges when changing its mind, and publishes a live **Attention Frame** ("the current scene").
   * **Executive ML & Code Brain (`Gemma-4-26B-A4B-it` MoE — 26B total / 3.8B active across 128 experts):** Reads the pre-curated Attention Frame in `<2 ms` with zero mid-generation retrieval thrashing and puts 100% of GPU bandwidth into deep code/ML comprehension, debugging, and architecture.
3. **Enforce at the Gate, Not in Hope:** Hard boundaries (read-only architect mode by default, storage placement rules, git branch gates, secret prevention) are enforced deterministically at the tool/runtime boundary rather than wished for in long system prompts.

---

## Hardware & Footprint (Reference 64 GB Jetson AGX Xavier)

| Component | Model / Engine | Disk | Unified RAM | Throughput (`sm_72`) |
| :--- | :--- | ---: | ---: | ---: |
| **Executive Brain** | `gemma-4-26B-A4B-it` (`UD-Q4_K_M` + `F16` mmproj) | `16.9 GiB` | `~19–21 GiB` | `~22–30 tok/s` |
| **Steward & Memory Scribe** | `gemma-4-E4B-it` (`Q4_K_M` + `F16` mmproj) | `5.6 GiB` | `~5.0–5.5 GiB` | `~35–45 tok/s` |
| **Salience Graph & Frame Bus** | Embedded SQLite WAL (+ optional Redis bus) | `<0.5 GiB` | `<0.5 GiB` | `<2 ms` frame read |
| **Total System Footprint** | Heartbeat time-sliced on single Volta GPU | **`~23 GiB`** | **`~25–27 GiB`** | **`>34 GiB` RAM free** |

---

## Documentation (Document-Before-Code)

* [**Architecture Overview (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — Cooperative Navigator + Driver topology, single-bus GPU heartbeat arbitration, Architect-By-Default read-only gate, and 3-tier biological memory (Working Frame $\rightarrow$ Salience Graph $\rightarrow$ Procedural LoRA Habits).
* [**Memory & Salience Graph Specification (`docs/MEMORY_GRAPH_SPEC.md`)**](docs/MEMORY_GRAPH_SPEC.md) — Proprioceptive state snapshots, salience equations, coupled forgetting dynamics, `SUPERSEDES` belief revision, `AttentionFrame` JSON contract, and SQLite WAL DDL.
* [**Configuration Template (`.env.example`)**](.env.example) — All runtime paths, ports, salience weights, decay half-lives, and gate flags (zero magic numbers in source code).

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
