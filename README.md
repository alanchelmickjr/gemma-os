# GemmaOS

**A local-first, cooperative dual-Gemma-4 ML & code architecture assistant with proprioceptive, salience-weighted temporal graph memory.**

Licensed under **Apache 2.0**. Built and verified on a **64 GB NVIDIA Jetson AGX Xavier** (Volta `sm_72`, unified memory)—designed for engineers and researchers who need a 24/7 local co-architect that *understands* codebases, ML pipelines, and embodied system state without flat-RAG amnesia or uninvited file mutations.

---

## Why GemmaOS Exists

1. **AI Memory Is Broken by Default:** Dumping every chat log into a flat vector store guarantees noise accumulation. Perfect memory is **knowing what to forget**—coupling exponential decay inversely to **salience** (prediction error, consequence, operator corrections, and open commitments) while anchoring every episode to **proprioceptive system state**.
2. **Cooperative Navigator + Driver (No "Tasmanian Devil" Loops):** Pitting a critic model against a generator model after generation causes adversarial retry storms. GemmaOS runs two Gemma 4 models *cooperatively*:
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
* [**Bidirectional UNIX Socket, CLI & MCP Bridge (`docs/BIDIRECTIONAL_BRIDGE_MCP.md`)**](docs/BIDIRECTIONAL_BRIDGE_MCP.md) — `0600` UNIX domain socket, zero-daemon SQLite WAL fallback, MCP stdio tool catalog, and gated frontier subagent (`agy` / `gemini`) work orders.
* [**Real-Time Multi-Timescale Plasticity (`docs/REALTIME_TRAINING_AND_E2E_TESTS.md`)**](docs/REALTIME_TRAINING_AND_E2E_TESTS.md) — `<5 ms` T1 online contrastive metric updates, T2 Volta `CUDA0` PyTorch AdamW batch replay, and T3 `FP16` LoRA export manifest pipeline.
* [**Master Orchestrator, Chat & Anker PowerConf Full-Duplex Voice (`docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md`)**](docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md) — `up` / `down` / `ps` process orchestration, zero-flag conversational correction learning, and `48 kHz` hardware-AEC voice loop with `<50 ms` Silero VAD barge-in.
* [**Encrypted Vault, Priority Tiers & PowerConf HID LEDs (`docs/VAULT_PRIORITIES_AND_LED_STATES.md`)**](docs/VAULT_PRIORITIES_AND_LED_STATES.md) — AES-256-GCM local vault + `VAULT_REF:*` capability pointers, automatic secret scrubbing, 4-tier memory retention hierarchy, and USB HID Report `0x02` LED state machine.
* [**Space-Edge Steampunk Command Deck & Telemetry Dashboard (`docs/STEAMPUNK_DASHBOARD_SPEC.md`)**](docs/STEAMPUNK_DASHBOARD_SPEC.md) — Air-gapped brass/plasma web command console (`gemma-os dashboard`) with animated SVG hardware, salience, and retrieval gauges, Aetheric AES-256-GCM vault lockbox, and real-time plasticity chat teletype.
* [**Bubblewrap (`bwrap`) Sandbox, Repository & LAN/Internet Harness (`docs/SANDBOX_AND_NETWORK_SPEC.md`)**](docs/SANDBOX_AND_NETWORK_SPEC.md) — Kernel-isolated SSD `/workspace` & `/tmp` redirection, kernel vault/dotfile masking, read-only repo mounts with `WriteLease` upgrades, `--share-net` LAN + Internet access, and bounded Executive 26B-A4B agentic tool loop.
* [**Continuous Temporal Stream, Free-RAM Context & Async Steward Culling (`docs/CONTINUOUS_RAM_CONTEXT_SPEC.md`)**](docs/CONTINUOUS_RAM_CONTEXT_SPEC.md) — Persistent full-time chat stream across Text & Voice, `/proc/meminfo` dynamic free-RAM hot context bank (zero compaction cliffs), `<3 ms` pre-turn + async post-turn Steward digestion, mechanical retrievals odometer, per-reply `tok/s`, and offscreen 5-line auto-folding.
* [**Relational Project/Repo Knowledge, Visible AI PM Job Spine & Outbound MCP Client (`docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md`)**](docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md) — First-class git repository registry, relational `job_tasks` / `job_runs` Kanban spine in the Command Deck, expanded code-intelligence tools, and `VAULT_REF`-backed outbound MCP client hub.
* [**Configuration Template (`.env.example`)**](.env.example) — All runtime paths, ports, salience weights, decay half-lives, and gate flags (zero magic numbers in source code).

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
