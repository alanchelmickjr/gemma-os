<div align="center">

# ⚙️ GemmaOS (`Gemma-Prime`)

### **Local-First Cooperative Dual-Gemma-4 Co-Architect, AI Project Manager & Proprioceptive Memory OS**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-D22128?style=for-the-badge&logo=apache&logoColor=white)](LICENSE)
[![Platform: Jetson AGX Xavier 64GB](https://img.shields.io/badge/Platform-Jetson_AGX_Xavier_64GB-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#hardware-architecture--carmel-l2--volta-pinning-map)
[![GPU: Volta sm_72 FP16](https://img.shields.io/badge/CUDA-Volta_sm__72_FP16-00B4D8?style=for-the-badge&logo=nvidia&logoColor=white)](#hardware-architecture--carmel-l2--volta-pinning-map)
[![Models: Gemma-4 26B-A4B + E4B](https://img.shields.io/badge/Models-Gemma--4_26B--A4B_MoE_%2B_E4B-4285F4?style=for-the-badge&logo=google&logoColor=white)](#1-cooperative-dual-model-heartbeat-navigator--executive)

[![Voice: Full-Duplex AEC](https://img.shields.io/badge/Voice-Full--Duplex_AEC_%E2%80%A2_3.3s_Stream-2EE5A8?style=flat-square)](#3-full-duplex-hardware-aec-voice-microwakeword--lifting-wavelets)
[![Memory: Salience Graph + Free-RAM](https://img.shields.io/badge/Memory-Salience_Time--Series_Graph-FFAE42?style=flat-square)](#2-salience-weighted-graph-memory--weight-over-time-scene-focus)
[![KV Cache: 95.5% Prefix Reuse](https://img.shields.io/badge/26B_KV_Prefill-1.78s_(95.5%25_Hit)-38E8FF?style=flat-square)](#measured-real-time-performance-64-gb-jetson-agx-xavier)
[![Sandbox: Bubblewrap SSD-Only](https://img.shields.io/badge/Sandbox-Bubblewrap_VFS_%2B_AES--256--GCM_Vault-C89B3C?style=flat-square)](#5-deterministic-safety-gates-bubblewrap-sandbox--crypto-vault)
[![Verification: 52/52 Tests Passing](https://img.shields.io/badge/Tests-52%2F52_Passing-2EE5A8?style=flat-square)](#quickstart--operations)

---

**GemmaOS** turns a single **64 GB edge workstation or NVIDIA Jetson AGX Xavier** into a 24/7, self-curating engineering partner (**`Gemma-Prime`**) with **biological salience-weighted temporal graph memory**, **real-time multi-timescale plasticity**, **sub-4-second full-duplex streaming voice**, **isolated Bubblewrap (`bwrap`) repo/LAN/web tooling**, and **supervisor-grade AI Project Management** across local git repositories and frontier coding subagents.

[**Architecture**](#-system-architecture) • [**Benchmarks**](#measured-real-time-performance-64-gb-jetson-agx-xavier) • [**Core Subsystems**](#-core-subsystems) • [**Hardware Pinning**](#hardware-architecture--carmel-l2--volta-pinning-map) • [**Quickstart**](#quickstart--operations) • [**Engineering Specs (`docs/`)**](#-architecture--engineering-specifications-docs)

</div>

---

## 💡 Why GemmaOS Exists

> *"Flat vector RAG dumps raw transcripts into a bucket until signal drowns in noise. Real memory remembers by **weight and consequence**—not just by clock time—and revises outdated beliefs without fighting itself."*

Most local assistant stacks bolt a single LLM onto a naive vector store and an uncoordinated TTS script. **GemmaOS** solves the systems problem end-to-end:

* **Weight-Over-Time Active Scene Memory (Zero Compaction Cliffs):** A dedicated 24/7 **Memory Steward (`Gemma-4-E4B-it`)** culls every completed exchange, locking rules, corrections, and open commitments into a causal SQLite WAL graph while trivial chatter (`"what's 2+2"`, `"testing 123"`) decays smoothly out of active scene focus after two turns. Surplus unified LPDDR4x RAM powers a resident `<0.05 ms` **Hot Episode Bank** with **95.5% KV-cache prefix reuse (`1.78 s` prefill on 26B MoE)**.
* **Cooperative Navigator + Executive (Zero "Tasmanian Devil" Loops):** Instead of pitting critic and generator models against each other in adversarial retry spirals, the **Steward (`E4B`)** and **Executive (`Gemma-4-26B-A4B-it`, 3.8B active across 128 experts)** cooperate over a single-bus GPU heartbeat arbiter.
* **Real-Time Plasticity While You Talk:** Saying *"No, use X instead..."* fires instant `SUPERSEDES` causal graph revision + **`<5 ms` T1 online contrastive metric learning** before the next reply is even generated, backed by idle **T2 Volta `CUDA0` AdamW replay** and **T3 `FP16` GGUF LoRA hot-swap** with automatic crash/health rollback.
* **Co-Architect Supervises, Frontier Agents Implement:** `Gemma-Prime` inspects codebases across Python, TypeScript/JS, and Rust (`symbol_outline`), tracks a visible **SPINE & PM** task board, and issues bounded **Work Orders** (`AGY_INBOX.md`) for frontier coding agents (e.g., Antigravity `agy` in `herdr`), verifying diffs and tests at a deterministic gate before marking tasks `DONE`.

---

## 🧭 System Architecture

```mermaid
flowchart TB
    subgraph Audio["🎙️ Full-Duplex Hardware-AEC Voice (Non-Safety Carmel Cores 2–7 @ NI -14)"]
        PC["Anker PowerConf 6-Mic Hardware AEC<br/>+ USB HID Report 0x02 Telephony LEDs"]
        WW["10ms microWakeWord MixConv (104 KiB)<br/>+ Zipformer KWS ('Hello Gemma-Prime')"]
        STT["Parakeet-TDT-0.6B-v2 INT8 STT<br/>+ 450ms Circular Pre-Roll & CDF 9/7 Wavelets"]
        TTS["Streaming Clause Chunker<br/>+ Kokoro-82M Female Voice (af_heart, 48 kHz)"]
        PC --> WW --> STT
        TTS -->|"paplay + <50ms Silero Barge-In"| PC
    end

    subgraph Brain["🧠 Cooperative Dual-Gemma-4 Engine (Volta sm_72 CUDA0 + SingleBusGpuArbiter)"]
        EXEC["Executive Co-Architect: Gemma-4-26B-A4B-it MoE (:8090)<br/>26B Total / 3.8B Active • --swa-full • 95.5% KV Prefix Hit"]
        STEW["24/7 Memory Steward & Rule Holder: Gemma-4-E4B-it (:8091)<br/>Async Post-Turn Culling • T3 FP16 LoRA Hot-Swap"]
    end

    subgraph Memory["⚡ Proprioceptive Salience Graph & Dynamic Free-RAM Scene"]
        GRAPH[("SalienceMemoryGraph (SQLite WAL)<br/>4-Tier Retention • SUPERSEDES Lineage")]
        RAM["FreeRamContextManager<br/>6-Turn Block-Anchored KV Prefix + Hot Bank"]
        PLAST["Multi-Timescale Plasticity<br/>T1 <5ms Online • T2 CUDA0 Replay • T3 LoRA"]
        VAULT["0600 AES-256-GCM Crypto-Vault<br/>VAULT_REF:* Capability Pointers"]
    end

    subgraph Harness["🛡️ Bubblewrap Sandbox, MCP Hub & AI PM Supervision"]
        BWRAP["Bubblewrap (bwrap) SSD Sandbox<br/>symbol_outline • repo_read • web_search • LAN"]
        SPINE["Relational Project & Job Spine<br/>Manual-Read AGY@HERDR Work Orders"]
        MCP["32-Tool Inbound MCP Server<br/>+ Outbound MCP Hub (gemma_diag)"]
        DECK["Space-Edge Steampunk Command Deck (:8095)<br/>Gauges • Odometer • Gantt Pipeline Waterfall"]
    end

    STT --> RAM
    GRAPH <--> RAM
    RAM -->|"~226 Delta Tokens (1.78s Prefill)"| EXEC
    EXEC -->|"Live SSE Clause Stream"| TTS
    EXEC -->|"Completed Turn"| STEW
    STEW -->|"Weight-Over-Time Culling"| GRAPH
    GRAPH <--> PLAST
    EXEC <--> BWRAP
    EXEC <--> SPINE
    EXEC <--> MCP
    VAULT -.->|"Zero-Leak Execution"| MCP
    DECK <-->|"gos.sock (0600)"| EXEC
```

---

## ⏱️ Measured Real-Time Performance (64 GB Jetson AGX Xavier)

All stages are instrumented with monotonic millisecond telemetry and rendered live in the Command Deck's **`⏱ PIPELINE`** Gantt waterfall chart:

| Pipeline Stage | Engine / Subsystem | Measured Latency | Notes |
| :--- | :--- | ---: | :--- |
| **Wake / Sleep Toggle** | `microWakeWord` PCAN MixConv + `Zipformer-KWS-3.3M` | **`< 8 ms` / frame** | `<1.5%` CPU on `Cores 4,5`; same phrase wakes & sleeps |
| **Acoustic STT Decode** | `Parakeet-TDT-0.6B-v2` (`sherpa-onnx` INT8, 6 threads) | **`460 – 1,220 ms`** | Non-safety `Cores 2–7` at `NI -14`; 450 ms consonant pre-roll |
| **Causal Recall & Scene** | `SalienceMemoryGraph` + `FreeRamContextManager` | **`3 – 32 ms`** | Proprioceptive snapshot + weight-over-time active scene |
| **T1 Belief Plasticity** | Contrastive metric step + `SUPERSEDES` graph edge | **`< 5 ms`** | Triggered automatically on conversational corrections |
| **26B MoE KV Prefill** | `Gemma-4-26B-A4B-it` (`Q4_K_M`, `--swa-full`, Slot 0) | **`1,778 ms`** | **`95.5%` KV prefix hit** (`4,774` cached / `226` delta tokens) |
| **First Spoken Audio Out** | Live SSE token stream $\rightarrow$ `Kokoro-82M` (`af_heart`) | **`~3.2 – 3.9 s`** | Lead-in clause synthesizes in parallel while 26B generates |

---

## 🔧 Core Subsystems

### 1. Cooperative Dual-Model Heartbeat (`Navigator + Executive`)
* **`Steward-E4B` (`127.0.0.1:8091`):** Runs `Gemma-4-E4B-it` (`Q4_K_M`) asynchronously after turns to score salience signals, store durable `OPEN_LOOP` / `CORRECTION` / `DECISION` / `CONCEPT` nodes, close completed commitments, and down-weight ephemeral small-talk (`salience <= 0.12`).
* **`Executive-26B-A4B` (`127.0.0.1:8090`):** Runs `Gemma-4-26B-A4B-it` (`UD-Q4_K_M`) with `--swa-full` full sliding-window KV cache, boot-time Slot-0 prefix pre-warming, and automatic `<tool_call>` holdback so multi-step sandbox/web research executes silently before streaming the final spoken answer.

### 2. Salience-Weighted Graph Memory & Weight-Over-Time Scene Focus
* **Active Scene Retention Equation:** Every dialogue turn earns its seat in the active working scene by salience weight over time:
  $$W_{\text{scene}}(w, \Delta n, \Delta t) = w \cdot \exp\!\left(-(1 - w)^2 \,(0.45\,\Delta n + 0.12\,\Delta t_{\text{hr}})\right)$$
  High-weight memories ($w \ge 0.80$) experience $(1-w)^2 \approx 0.04$ damping and remain crisp in active focus across dozens of turns, while low-weight chatter fades cleanly after 2 continuity turns without mutating the 6-turn block-anchored KV cache prefix.
* **4-Tier Priority Protection:** `CRITICAL_LOCKED` ($\lambda = 0$, immortal posterity/rules/vault refs), `OPERATIONAL_HIGH`, `EPISODIC_STANDARD`, and `EPHEMERAL_NOISE`—with deterministic gates preventing consolidation or `"No, ..."` turns from accidentally retiring `CRITICAL_LOCKED` or `VAULT_REF:*` nodes.

### 3. Full-Duplex Hardware-AEC Voice, `microWakeWord` & Lifting Wavelets
* **Anker PowerConf Hardware Integration:** Dynamic ALSA & `/dev/hidrawN` discovery (`291a:3301`), Report `0x02` Telephony LED state machine (Blue 6-mic DOA listening ring, Solid Red hardware/UI mute sync, Breathing Green speech ring), and `<50 ms` Silero VAD barge-in.
* **Streaming Wake/Sleep Phrase (`"Hello Gemma-Prime"`):** Dual-stage `microWakeWord` MixConv (`104 KiB` INT8) + `Zipformer KWS` + phonetic homophone matcher; includes an end-to-end RTX 5080 / Xavier training script (`scripts/train_microwakeword_5080.py`).
* **Daubechies–Antonini `CDF 9/7` (`bior4.4`) Wavelet Front-End (`src/gemma_os/wavelets.py`):** Zero-dependency $O(N)$ symmetric lifting DWT/IDWT (`< 1e-11` reconstruction error), non-negative Garrote BayesShrink preserving `/s/t/` consonant transients (`> 5 dB` SNR gain), and a 20-D personal speaker wavelet profile (`docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md`).

### 4. Space-Edge Steampunk Command Deck (`http://127.0.0.1:8095`)
* **Zero-Scroll Half-Screen Cockpit:** Air-gapped single-file HTML/SVG/CSS deck (`src/gemma_os/ui/dashboard.html`, zero external CDNs) engineered to sit beside a terminal on half a monitor or stack cleanly on mobile.
* **Live Instrumentation:** 5 half-size SVG chronometer dials (`Volta GPU`, `Carmel CPU`, `64G Unified RAM`, `NVMe/SSD`, `Salience`), a 6-digit mechanical rolling-drum **Retrievals Odometer**, illuminated top voice controls (`VOICE: ON`, `WAKE: ON`, glowing Nixie-Amber **`☾ ASLEEP`**, `MUTE`), auto-folding 5-line offscreen replies, a strictly time-only **`⏱ PIPELINE`** Gantt waterfall chart, **`SPINE & PM`** board, **`🔒 Aetheric Crypto-Vault`**, and **`Live Chrono-Logs`**.

### 5. Deterministic Safety Gates, Bubblewrap Sandbox & Crypto-Vault
* **Safety Core Reservation (`SAFETY_RESERVED_CPU_CORES=0,1`):** Real-time voice/STT threads (`NI -14`) are strictly confined to non-safety Carmel `Cores 2–7`, keeping Tegra Host1x/NVGPU syncpoint IRQs and desktop UI responsive under `MAXN` load.
* **Kernel VFS Sandbox (`src/gemma_os/sandbox.py`):** Bubblewrap (`--unshare-pid --unshare-ipc --unshare-uts --die-with-parent`) mounts `/workspace` and `/tmp` onto the external SSD (zero eMMC writes) while masking `~/.ssh`, `.env`, `gos.sock`, and `vault.aes256gcm` behind empty `tmpfs`.
* **Polyglot Code Intelligence & MCP Ecosystem:** Built-in `symbol_outline` analyzer (`src/gemma_os/code_intel.py` for Python AST, TypeScript/JS, Rust, `Cargo.toml`, `package.json`, `pyproject.toml`), 32-tool inbound MCP stdio server, `gemma_diag` diagnostic MCP server (`src/gemma_os/builtin_diag_mcp.py`), and `VAULT_REF`-authenticated outbound MCP client hub.

---

## 🖥️ Hardware Architecture & Carmel L2 / Volta Pinning Map

| Resource / Cluster | Assigned Engine / Workload | Disk | Unified RAM | Priority & Pinning |
| :--- | :--- | ---: | ---: | :--- |
| **Carmel Cluster 0 (`Cores 0,1` — Safety Reserved)** | **Kernel Host1x/NVGPU Syncpoints, USB XHCI/UAS & Desktop UI** | — | — | `SAFETY_RESERVED_CPU_CORES=0,1` (never preempted by `NI < 0`) |
| **Volta `CUDA0` (`sm_72` FP16) + Carmel `Cores 0–3`** | **Executive (`Gemma-4-26B-A4B-it`)** + **Steward (`Gemma-4-E4B-it`)** | `22.5 GiB` | `~25 GiB` | `SingleBusGpuArbiter`, `--swa-full -np 1`, `--cpu-range 0-3`, `NI +4` |
| **Carmel `Cores 4,5` + Non-Safety `Cores 2–7` Burst** | **16 kHz `parec` + `microWakeWord` + `Zipformer KWS` + `Parakeet-TDT-0.6B-v2` STT** | `~796 MiB` | `~0.9 GiB` | **`NI -14`** (`CAP_SYS_NICE`), 6 non-safety STT threads (`Cores 2–7`) |
| **Non-Safety Carmel `Cores 2–7` (`OMP=2`, 6 Threads)** | **Streaming `Kokoro-82M` Female Voice (`af_heart`)** + **Command Deck (`:8095`)** | `384 MiB` | `~0.3 GiB` | Clause-streamed 48 kHz synthesis; background `bwrap`/MCP yields to `NI +10` |
| **Salience Graph, Hot RAM Bank & Crypto-Vault** | **SQLite WAL + `gos.sock` (`0600`) + `vault.aes256gcm` (`0600`)** | `<0.1 GiB` | `Dynamic` (`~27 GiB` free) | `<0.05 ms` RAM lookup, `<5 ms` T1 plasticity, SSD boundary gate |

---

## 🚀 Quickstart & Operations

### 1. Environment & Persistent `systemd` Service
Copy [`.env.example`](.env.example) to `.env` (pointing `GEMMA_OS_STORAGE_ROOT` to your verified SSD mount). On Jetson hosts, `/etc/systemd/system/gemma-os.service` boots `Steward -> Executive -> PowerConf Voice -> Slot-0 KV Pre-Warm` sequentially:

```bash
# Check MasterOrchestrator, dual llama-server health (:8090 / :8091), and T3 LoRA state
PYTHONPATH=src python3 -B -m gemma_os.cli ps

# Open the Space-Edge Steampunk Command Deck
xdg-open http://127.0.0.1:8095

# Inspect the AI PM Job Spine, manual-read AGY@HERDR Work-Order inbox, or LoRA hot-swap status
PYTHONPATH=src python3 -B -m gemma_os.cli spine
PYTHONPATH=src python3 -B -m gemma_os.cli inbox
PYTHONPATH=src python3 -B -m gemma_os.cli lora-status

# Generate a compact polyglot architectural symbol outline (Python / TypeScript / Rust)
PYTHONPATH=src python3 -B -m gemma_os.cli symbol-outline src/gemma_os
```

### 2. Full-Duplex Voice Probe, Wakeword Training & Verification Suite

```bash
# Probe Anker PowerConf USB HID LEDs, 16 kHz hardware-AEC capture, microWakeWord & Parakeet STT
PYTHONPATH=src $TRAINER_PYTHON_BIN -B -m gemma_os.cli voice --probe

# Train or fine-tune custom "Hello Gemma-Prime" microWakeWord MixConv weights (--preset xavier-bootstrap | rtx5080)
PYTHONPATH=src $TRAINER_PYTHON_BIN -B scripts/train_microwakeword_5080.py --preset rtx5080

# Run the full 52-test verification suite (executes strictly on verified SSD TMPDIR)
TMPDIR=/path/to/ssd/tmp PYTHONPATH=src python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Command Deck & REPL Slash Commands
`/status` • `/spine` • `/inbox` • `/frame [focus]` • `/rules` • `/rule <ID> <text>` • `/loops` • `/loop <text>` • `/close <ID> [why]` • `/sandbox [on|off]` • `/exec <cmd>` • `/web <query>` • `/vault [list|set]` • `/think [on|off]` • `/train` • `/consolidate`

---

## 📂 Repository Layout

```text
gemma-os/
├── src/gemma_os/
│   ├── orchestrator.py       # 24/7 MasterOrchestrator, staged boot, Slot-0 KV pre-warm & idle consolidation
│   ├── coordinator.py        # Cooperative Steward+Executive loop, SSE clause streamer & pipeline waterfall
│   ├── memory_graph.py       # Proprioceptive SalienceMemoryGraph (SQLite WAL), 4-tier decay & SUPERSEDES
│   ├── ram_context.py        # Dynamic /proc/meminfo Free-RAM Hot Bank & weight-over-time active scene focus
│   ├── duplex_audio.py       # Anker PowerConf HID LEDs, Parakeet/Moonshine STT & live-streamed Kokoro TTS
│   ├── wakeword.py           # 10ms microWakeWord MixConv + Zipformer KWS + non-safety CPU core affinity
│   ├── wavelets.py           # Daubechies-Antonini CDF 9/7 lifting denoiser & 20-D personal speaker adapter
│   ├── plasticity.py         # T1 (<5ms) online contrastive metric learning & T2 Volta CUDA0 AdamW replay
│   ├── lora_hotswap.py       # T3 FP16 GGUF LoRA validator (sm_72 gate), hot-swap & automatic crash rollback
│   ├── sandbox.py            # Bubblewrap SSD sandbox, VFS secret masking, LAN/web client & 20-tool harness
│   ├── code_intel.py         # Polyglot AST/structural symbol_outline (Python, TypeScript/JS, Rust, manifests)
│   ├── project_spine.py      # Relational Project/Repo registry, AI PM Job Spine & AGY@HERDR Work Orders
│   ├── mcp_server.py         # 32-tool inbound MCP stdio server (NDJSON & Content-Length framing)
│   ├── mcp_client.py         # Outbound MCP stdio client hub with VAULT_REF secret injection
│   ├── builtin_diag_mcp.py   # Built-in gemma_diag MCP server (SQLite graph, git branch & SSD storage audits)
│   ├── vault.py              # 0600 AES-256-GCM encrypted credential vault & automatic secret scrubber
│   ├── gates.py              # ArchitectReadOnlyGate, StorageBoundaryGate & SubagentWorkOrderGate
│   ├── dashboard.py          # Xavier hardware telemetry probe & Command Deck HTTP/JSON server (:8095)
│   └── ui/dashboard.html     # Air-gapped Space-Edge Steampunk Command Deck + Gantt Pipeline Waterfall UI
├── scripts/
│   └── train_microwakeword_5080.py
├── docs/                     # 13 deep-dive architecture & mathematical specifications
├── tests/                    # 52 end-to-end & unit verification tests (SSD-isolated)
└── .env.example              # Complete typed configuration template (zero magic numbers)
```

---

## 📚 Architecture & Engineering Specifications (`docs/`)

* [**System Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — Cooperative Navigator + Executive topology, single-bus GPU arbitration, Architect-By-Default read-only gate, and 3-tier memory hierarchy.
* [**Memory & Salience Graph (`docs/MEMORY_GRAPH_SPEC.md`)**](docs/MEMORY_GRAPH_SPEC.md) — Proprioceptive snapshots, salience equations, coupled exponential forgetting, `SUPERSEDES` causal revision, and `AttentionFrame` schema.
* [**Continuous Temporal Stream & Free-RAM Context (`docs/CONTINUOUS_RAM_CONTEXT_SPEC.md`)**](docs/CONTINUOUS_RAM_CONTEXT_SPEC.md) — 6-turn block-anchored KV-prefix stability, `/proc/meminfo` dynamic free-RAM hot context bank, and Steward weight-over-time scene focus.
* [**Master Orchestrator, Chat & Full-Duplex Audio (`docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md`)**](docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md) — Sequential staged boot, zero-flag conversational correction plasticity, SSE clause streaming, and `<50 ms` Silero barge-in.
* [**`microWakeWord`, Non-LLM STT Benchmark & Core Pinning (`docs/MICROWAKEWORD_AND_STT_ARCHITECTURE.md`)**](docs/MICROWAKEWORD_AND_STT_ARCHITECTURE.md) — Streaming MixConv + Zipformer KWS, 450 ms circular pre-roll, `Parakeet-TDT-0.6B-v2` vs `Moonshine-Base` benchmarks, and non-safety Carmel core precedence.
* [**Daubechies & Antonini Biorthogonal Lifting Wavelets (`docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md`)**](docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md) — $O(N)$ `CDF 9/7` (`bior4.4`) lifting steps, non-negative Garrote BayesShrink consonant preservation, and 20-D speaker-adaptive subband profiling.
* [**Real-Time Multi-Timescale Plasticity (`docs/REALTIME_TRAINING_AND_E2E_TESTS.md`)**](docs/REALTIME_TRAINING_AND_E2E_TESTS.md) — T1 `<5 ms` online contrastive metric learning, T2 Volta `CUDA0` AdamW replay, and T3 `FP16` GGUF LoRA hot-swap & rollback.
* [**Encrypted Vault, Priority Tiers & PowerConf HID LEDs (`docs/VAULT_PRIORITIES_AND_LED_STATES.md`)**](docs/VAULT_PRIORITIES_AND_LED_STATES.md) — `0600` AES-256-GCM vault, `VAULT_REF:*` pointers, secret redaction, and Anker Report `0x02` Telephony LEDs.
* [**Space-Edge Steampunk Command Deck (`docs/STEAMPUNK_DASHBOARD_SPEC.md`)**](docs/STEAMPUNK_DASHBOARD_SPEC.md) — Zero-scroll cockpit UI (`:8095`), hardware/memory chronometers, mechanical odometer, and time-only Gantt pipeline waterfall chart.
* [**Bubblewrap (`bwrap`) Sandbox & LAN/Internet Harness (`docs/SANDBOX_AND_NETWORK_SPEC.md`)**](docs/SANDBOX_AND_NETWORK_SPEC.md) — Kernel VFS isolation, SSD `/workspace` & `/tmp` redirection, polyglot `symbol_outline`, and 20-tool Executive loop.
* [**Bidirectional UNIX Socket, CLI & MCP Bridge (`docs/BIDIRECTIONAL_BRIDGE_MCP.md`)**](docs/BIDIRECTIONAL_BRIDGE_MCP.md) — Streaming `0600` UNIX socket RPC, zero-daemon SQLite WAL fallback, and 32-tool MCP stdio server.
* [**Project Registry, Job Spine & Outbound MCP Hub (`docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md`)**](docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md) — Relational `projects` / `job_tasks` / `work_orders`, built-in `gemma_diag` MCP server, and `VAULT_REF` outbound MCP hub.
* [**Manual-Read `herdr` Work-Order Supervision (`docs/HERDR_MANUAL_WORK_ORDER_SUPERVISION.md`)**](docs/HERDR_MANUAL_WORK_ORDER_SUPERVISION.md) — Zero-phantom-`IN_PROGRESS` rule, `AGY_INBOX.md` handoff contract, and deterministic `SubagentWorkOrderGate` review flow.

---

## 📜 License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) for full details.
