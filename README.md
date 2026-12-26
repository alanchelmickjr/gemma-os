# GemmaOS (`Gemma-Prime`)

**A local-first, cooperative dual-Gemma-4 ML & code architecture assistant, AI Project Manager, and code supervisor with proprioceptive, salience-weighted temporal graph memory, real-time plasticity, and full-duplex hardware-AEC voice.**

Licensed under **Apache 2.0**. Built and verified on a **64 GB NVIDIA Jetson AGX Xavier** (`Volta sm_72`, 8-core Carmel ARMv8.2 CPU, unified 256-bit LPDDR4x memory, external SSD storage)—designed for engineers and robotics researchers who want a 24/7 local co-architect (**`Gemma-Prime`**) that understands codebases, manages a relational multi-repo **Job Spine**, delegates bounded coding **Work Orders** to frontier coding agents (such as Antigravity `agy` in `herdr`), and supervises returned diffs & tests without flat-RAG amnesia or uninvited file mutations.

---

## Core Design Principles

1. **Salience-Weighted Forgetting & Continuous Free-RAM Context ("Chasing Gold in Hills Full of Iron"):**
   * Dumping raw chat logs into a flat vector store guarantees GIGO noise accumulation. GemmaOS couples exponential decay inversely to **salience** (prediction error, consequence, operator corrections, open commitments, and rule touches) anchored to **proprioceptive system state** (git branch, exit codes, thermals, RAM/SSD headroom).
   * Surplus unified RAM dynamically scales a zero-compaction-cliff **Hot Episode Bank** and **Continuous Temporal Dialogue Stream** across Text & Voice, while the Steward asynchronously culls and digests completed turns in the background.
2. **Cooperative Navigator + Executive (Zero "Tasmanian Devil" Retry Loops):**
   * **Memory Steward & Rule Navigator (`Gemma-4-E4B-it` on `:8091`):** 24/7 memory culler, rule holder, and open-loop tracker. Revises outdated beliefs cleanly via `SUPERSEDES` causal edges and curates a pre-turn **Attention Frame** ("the current scene").
   * **Executive Co-Architect & Supervisor (`Gemma-4-26B-A4B-it` MoE on `:8090` — 26B total / 3.8B active across 128 experts):** Self-named **`Gemma-Prime`**. Consumes the pre-curated Attention Frame with single-slot (`-np 1`) KV prefix reuse, inspects repos/LAN/web inside an SSD-backed **Bubblewrap (`bwrap`)** sandbox, and supervises multi-repo engineering work.
3. **Gemma-Prime Supervises, Frontier Agents Implement (Manual-Read `herdr` Loop):**
   * Gemma-Prime never mutates production repositories uninvited and never spawns hidden headless coding subprocesses without logs.
   * Instead, she writes bounded **Work Orders** (`repo_path`, `git_branch_required`, `allowed_paths`, `acceptance_check`) to `data/work_orders/AGY_INBOX.md` (`READY`). The operator's open `herdr` / `agy` agent manually reads & claims the Work Order (`IN_PROGRESS` under `AGY@HERDR`), implements and tests transparently, and submits the commit SHA (`VERIFYING`) for Gemma-Prime's deterministic `SubagentWorkOrderGate` + code review (`DONE`).
4. **Enforce at the Gate, Not in Hope:**
   * Read-only architect mode by default, SSD-only storage boundary enforcement (never spilling to system eMMC or `/tmp`), AES-256-GCM vaulted credentials (`VAULT_REF:*` pointers with automatic secret scrubbing), and protected-branch gates are enforced deterministically in Python/kernel boundaries.

---

## Hardware Footprint & Carmel L2 / Volta Pinning Map (64 GB Jetson AGX Xavier)

| Resource / Cluster | Assigned Engine / Workload | Disk | Unified RAM | Priority & Pinning |
| :--- | :--- | ---: | ---: | :--- |
| **Carmel Cluster 0 (`Cores 0,1` — Safety Reserved)** | **Kernel Host1x/NVGPU Syncpoints, USB XHCI/UAS & Host UI** | — | — | `SAFETY_RESERVED_CPU_CORES=0,1` (never preempted by `NI < 0` STT/voice) |
| **Volta `CUDA0` (`sm_72` FP16) + Carmel `Cores 0–3`** | **Executive (`Gemma-4-26B-A4B-it` Q4_K_M)** + **Steward (`Gemma-4-E4B-it` Q4_K_M)** | `22.5 GiB` | `~24–26 GiB` | `SingleBusGpuArbiter`, `-np 1`, `--threads 4 --cpu-range 0-3`, `NI +4` |
| **Carmel Cluster 2 (`Cores 4,5` 2 MB L2) + Non-Safety `Cores 2–7` Burst** | **16 kHz `parec` + `microWakeWord` MixConv (`104 KiB`) + `Zipformer KWS` (`Cores 4,5`) + `Parakeet-TDT-0.6B-v2` Quality STT (`Cores 2–7`)** | `~736 MiB` *(+60 MiB Moonshine)* | `~0.9 GiB` | **`NI -14`** (`CAP_SYS_NICE`), 6 non-safety STT threads (`~460–815 ms` exact decode); background tasks yield to `Cores 2,3,6,7` at `NI +10` |
| **Carmel L2 Cluster 3 (`Cores 6,7` shared 2 MB L2)** | **Kokoro-82M Pipelined TTS** + **Steampunk Command Deck (`:8095`)** | `384 MiB` | `~0.3 GiB` | Threadpool affinity `{6,7}`, `2` synthesis threads + pre-warmed wake cache |
| **Salience Graph, Hot RAM Bank & AES-256-GCM Vault** | Embedded SQLite WAL + `gos.sock` (`0600`) + `AGY_INBOX.md` | `<0.1 GiB` | `Dynamic` (`>30 GiB` free) | `<2 ms` frame read, `<5 ms` T1 online contrastive plasticity |

---

## Quickstart & Operations

### Boot Service & Lifecycle
GemmaOS runs persistently across reboots via `/etc/systemd/system/gemma-os.service` (staging `Steward -> Executive -> Voice` sequentially to avoid USB-UAS tag storms on external SSDs):

```bash
# Check supervisor, model endpoints (:8090 / :8091), and consolidation cycles
python3 -B -m gemma_os.cli ps

# Open the Space-Edge Steampunk Command Deck in a browser
xdg-open http://127.0.0.1:8095

# Inspect manual-read AGY@HERDR Work-Order inbox, Job Spine, or T3 FP16 LoRA status
python3 -B -m gemma_os.cli inbox
python3 -B -m gemma_os.cli spine
python3 -B -m gemma_os.cli lora-status

# Extract a compact structural symbol & idiom outline across Python, TypeScript/JS, or Rust
python3 -B -m gemma_os.cli symbol-outline src/gemma_os

# Probe Anker PowerConf USB HID Telephony LEDs, 16 kHz pre-rolled capture, microWakeWord & Moonshine STT
/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f/miniforge3/envs/mother/bin/python3 -B -m gemma_os.cli voice --probe

# Train/re-train custom "Hello Gemma-Prime" microWakeWord MixConv model (--preset xavier-bootstrap or --preset rtx5080)
/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f/miniforge3/envs/mother/bin/python3 -B scripts/train_microwakeword_5080.py --preset rtx5080

# Run the full 50-test verification suite (strictly on SSD TMPDIR)
/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f/miniforge3/envs/mother/bin/python3 -B -m unittest discover -s tests -p "test_*.py"
```

### Command Deck & REPL Slash Commands
`/status` • `/spine` • `/inbox` • `/frame [focus]` • `/rules` • `/rule <ID> <text>` • `/loops` • `/loop <text>` • `/close <ID> [why]` • `/sandbox [on|off]` • `/exec <cmd>` • `/web <query>` • `/vault [list|set]` • `/think [on|off]` • `/train` • `/consolidate`

---

## Architecture & Specification Documents (`docs/`)

* [**Architecture Overview (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — Cooperative Navigator + Driver topology, single-bus GPU heartbeat arbitration, Architect-By-Default read-only gate, and 3-tier biological memory.
* [**Memory & Salience Graph Specification (`docs/MEMORY_GRAPH_SPEC.md`)**](docs/MEMORY_GRAPH_SPEC.md) — Proprioceptive state snapshots, salience equations, coupled forgetting dynamics, `SUPERSEDES` belief revision, and `AttentionFrame` contract.
* [**Bidirectional UNIX Socket, CLI & MCP Bridge (`docs/BIDIRECTIONAL_BRIDGE_MCP.md`)**](docs/BIDIRECTIONAL_BRIDGE_MCP.md) — `0600` UNIX domain socket, zero-daemon SQLite WAL fallback, and 32-tool MCP stdio server for `agy` / `gemini` / `codex`.
* [**Gemma-Prime $\rightarrow$ Antigravity (`herdr`) Manual-Read Work-Order Supervision (`docs/HERDR_MANUAL_WORK_ORDER_SUPERVISION.md`)**](docs/HERDR_MANUAL_WORK_ORDER_SUPERVISION.md) — Zero-phantom-`IN_PROGRESS` invariant, `AGY_INBOX.md` protocol, `work_order_assign` / `claim` / `submit` / `review` lifecycle, and live `SPINE` Chrono-Logs.
* [**`microWakeWord`, Non-LLM English STT Benchmark & GPU/CPU Pinning (`docs/MICROWAKEWORD_AND_STT_ARCHITECTURE.md`)**](docs/MICROWAKEWORD_AND_STT_ARCHITECTURE.md) — Streaming 10 ms PCAN MixConv wakeword + Zipformer KWS, 450 ms circular pre-roll, `Moonshine-Base-EN` vs `Parakeet-TDT-0.6B-v2` vs `SenseVoice` Xavier benchmarks, and Carmel L2 `NI -12` pinning.
* [**Daubechies & Antonini Biorthogonal Lifting Wavelets (`docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md`)**](docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md) — $O(N)$ `CDF 9/7` (`bior4.4`) lifting DWT/IDWT, non-negative Garrote BayesShrink `/s/t/` consonant transient preservation, and 20-D personal speaker-adaptive dyadic profiling (`src/gemma_os/wavelets.py`).
* [**Real-Time Multi-Timescale Plasticity (`docs/REALTIME_TRAINING_AND_E2E_TESTS.md`)**](docs/REALTIME_TRAINING_AND_E2E_TESTS.md) — `<5 ms` T1 online contrastive metric learning, T2 Volta `CUDA0` AdamW replay, and T3 `FP16` GGUF LoRA validation, hot-swap & automatic rollback (`src/gemma_os/lora_hotswap.py`).
* [**Master Orchestrator, Chat & Anker PowerConf Full-Duplex Voice (`docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md`)**](docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md) — Staged boot orchestration, zero-flag conversational correction learning, and full-duplex barge-in.
* [**Encrypted Vault, Priority Tiers & PowerConf HID LEDs (`docs/VAULT_PRIORITIES_AND_LED_STATES.md`)**](docs/VAULT_PRIORITIES_AND_LED_STATES.md) — AES-256-GCM vault + `VAULT_REF:*` pointers, secret scrubbing, 4-tier retention, and Anker Report `0x02` Telephony LEDs.
* [**Space-Edge Steampunk Command Deck (`docs/STEAMPUNK_DASHBOARD_SPEC.md`)**](docs/STEAMPUNK_DASHBOARD_SPEC.md) — Zero-scroll cockpit UI (`:8095`) with hardware/salience gauges, mechanical retrievals odometer, voice/wake/mute deck, and tabbed `SPINE & PM` / `RECALL` / `TIERS` / `VAULT`.
* [**Bubblewrap (`bwrap`) Sandbox & LAN/Internet Harness (`docs/SANDBOX_AND_NETWORK_SPEC.md`)**](docs/SANDBOX_AND_NETWORK_SPEC.md) — Kernel-isolated SSD `/workspace` & `/tmp`, vault/dotfile masking, multi-language `symbol_outline` code intelligence, and bounded 20-tool Executive agent loop.
* [**Continuous Temporal Stream & Free-RAM Context (`docs/CONTINUOUS_RAM_CONTEXT_SPEC.md`)**](docs/CONTINUOUS_RAM_CONTEXT_SPEC.md) — Prefix-stable KV-cached temporal dialogue stream, `/proc/meminfo` dynamic free-RAM hot context bank, and async Steward digestion.
* [**Relational Project Registry, Job Spine & Outbound MCP Client (`docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md`)**](docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md) — Scoped repository registry, relational `job_tasks` / `job_runs` / `work_orders`, built-in `gemma_diag` diagnostic MCP server, and `VAULT_REF`-backed outbound MCP client hub.
* [**Configuration Template (`.env.example`)**](.env.example) — Complete typed environment template (zero hardcoded magic numbers).

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
