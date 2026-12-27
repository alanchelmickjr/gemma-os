<div align="center">

# ⚙️ GemmaOS (`Gemma-Prime`)

### **Local-First Cooperative Dual-Gemma-4 Co-Architect, 24/7 Preemptive Rust Autonomous Core, Multi-Agent PM & Proprioceptive Memory OS**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-D22128?style=for-the-badge&logo=apache&logoColor=white)](LICENSE)
[![Platform: Jetson AGX Xavier 64GB](https://img.shields.io/badge/Platform-Jetson_AGX_Xavier_64GB-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#hardware-architecture--carmel-l2--volta-pinning-map)
[![GPU: Volta sm_72 FP16](https://img.shields.io/badge/CUDA-Volta_sm__72_FP16-00B4D8?style=for-the-badge&logo=nvidia&logoColor=white)](#hardware-architecture--carmel-l2--volta-pinning-map)
[![Models: Gemma-4 26B-A4B + E4B](https://img.shields.io/badge/Models-Gemma--4_26B--A4B_MoE_%2B_E4B-4285F4?style=for-the-badge&logo=google&logoColor=white)](#1-cooperative-dual-model-heartbeat-navigator--executive)

[![Autonomous Core: Rust gemma-pulse](https://img.shields.io/badge/Rust_Core-gemma--pulse_%E2%80%A2_%3C25ms_P0_Preempt-FF6E40?style=flat-square)](#2-native-rust-gemma-pulse-247-preemptive-core--recurring-loops)
[![Agent Runtime: Herdr >= 0.9.5](https://img.shields.io/badge/Agent_Runtime-Herdr_%E2%89%A5_0.9.5_(agy_%E2%80%A2_codex_%E2%80%A2_claude)-B388FF?style=flat-square)](https://github.com/herdrdev/herdr)
[![Voice: Full-Duplex AEC](https://img.shields.io/badge/Voice-Full--Duplex_AEC_%E2%80%A2_3.3s_Stream-2EE5A8?style=flat-square)](#4-full-duplex-hardware-aec-voice-microwakeword--lifting-wavelets)
[![Memory: Salience Graph + Free-RAM](https://img.shields.io/badge/Memory-Salience_Graph_%E2%80%A2_95.5%25_KV_Hit-FFAE42?style=flat-square)](#3-salience-weighted-graph-memory-attention-audit--free-ram-scene)
[![Sandbox: Bubblewrap + Vault](https://img.shields.io/badge/Security-bwrap_VFS_%2B_CSRF%2FSSRF_%2B_AES--256--GCM-C89B3C?style=flat-square)](#6-deterministic-safety-gates-coffee-shop-security--crypto-vault)
[![Verification: 67/67 Tests Passing](https://img.shields.io/badge/Tests-65_Python_%2B_2_Rust_Passing-2EE5A8?style=flat-square)](#-turnkey-open-source-jetson--linux-quickstart)

---

**GemmaOS** turns a single **64 GB NVIDIA Jetson AGX Xavier** (or Linux edge workstation) into a 24/7, self-curating engineering partner and AI Project Manager (**`Gemma-Prime`**) featuring **biological salience-weighted temporal graph memory**, **real-time multi-timescale plasticity**, a **zero-dependency native Rust `gemma-pulse` preemptive autonomous reactor**, **sub-4-second full-duplex streaming voice**, **White House Red Phone orchestration** across [`herdr`](https://github.com/herdrdev/herdr) coding agents (`agy`, `codex`, `claude`), and a **desktop + iPhone pocket Space-Edge Steampunk Command Deck** (`:8095`).

[**Turnkey Quickstart**](#-turnkey-open-source-jetson--linux-quickstart) • [**Architecture**](#-system-architecture) • [**Benchmarks**](#️-measured-real-time-performance-64-gb-jetson-agx-xavier) • [**Core Subsystems**](#-core-subsystems) • [**Progressive Review Workflow**](#-progressive-multi-agent-engineering-workflow) • [**Specs (`docs/`)**](#-architecture--engineering-specifications-docs)

</div>

---

## 💡 Why GemmaOS Exists

> *"Flat vector RAG dumps raw transcripts into a bucket until signal drowns in noise. Real memory remembers by **weight and consequence**—not just by clock time—revises outdated beliefs without fighting itself, and yields the GPU in milliseconds the instant the human speaks."*

Most local AI stacks bolt a single reactionary LLM onto a vector store. **GemmaOS** solves the full edge systems problem:

* **24/7 Preemptive Rust Autonomous Core (`bin/gemma-pulse`):** Boots **DISARMED** by default under operator switchboard control. When armed, `gemma-pulse` drives a 3-lane Volta `CUDA0` reactor—triaging resumes & priority emails (`.pdf`/`.docx`/`.eml`/`.json`) through the **Steward (`E4B`)** sieve, escalating top candidates to **Gemma-Prime (`26B-A4B`)** dossiers & `DRAFT_OUTBOX` replies with `tools=OFF` untrusted-document isolation, and firing standing **hourly recurring loops** (`LOOP-MAIL-HOURLY`), while **yielding `CUDA0` in `< 25 ms`** the moment you speak or type.
* **Always-Answering White House Red Phone + `herdr` Self-Heal:** `Gemma-Prime` acts as your deliberate local PM and pacer over [`herdr`](https://github.com/herdrdev/herdr) (`>= 0.9.5`), ringing **`agy`** (Antigravity) for heavy code surgery, **`codex`** for independent outside code reviews & connected Gmail/Drive/Calendar loops, and **`claude`** (`/review`) for progressive second-pass verification—complete with fail-closed tab isolation, background busy-agent auto-spooling, and host-side `herdr_heal` crash recovery outside `bwrap`.
* **Weight-Over-Time Active Scene Memory & 3-Stage Attention Fidelity:** A dedicated 24/7 **Memory Steward (`Gemma-4-E4B-it`)** culls every completed exchange, re-indexes refined embeddings, and locks rules, corrections, and open commitments into a causal SQLite WAL graph with **2-hop causal spreading**, **post-trimming reinforcement**, and **`95.5%` KV-cache prefix reuse (`1.78 s` prefill on 26B MoE)**.
* **Real-Time Plasticity While You Talk:** Saying *"No, use X instead..."* fires instant `SUPERSEDES` causal graph revision + **`< 5 ms` T1 online contrastive metric learning**, backed by idle **T2 Volta `CUDA0` AdamW replay** and **T3 `FP16` GGUF LoRA hot-swap** with automatic health rollback.

---

## 🧭 System Architecture

```mermaid
flowchart TB
    subgraph Audio["🎙️ Lane P0: Full-Duplex Hardware-AEC Voice & Chat (Cores 2–7 @ NI -14)"]
        PC["Anker PowerConf 6-Mic Hardware AEC<br/>+ USB HID Report 0x02 Telephony LEDs"]
        WW["10ms microWakeWord MixConv (104 KiB)<br/>+ Zipformer KWS ('Hello Gemma-Prime')"]
        STT["Parakeet-TDT-0.6B-v2 INT8 STT<br/>+ 450ms Pre-Roll & CDF 9/7 Wavelets"]
        TTS["Streaming Clause Chunker<br/>+ Kokoro-82M Female Voice (af_heart, 48 kHz)"]
        PC --> WW --> STT
        TTS -->|"paplay + <50ms Silero Barge-In"| PC
    end

    subgraph Pulse["⚡ Native Rust gemma-pulse 24/7 Autonomous Reactor (<3 MB RSS)"]
        RPULSE["bin/gemma-pulse (Zero-Crate Rust Stdlib)<br/>Boots DISARMED • <25ms P0 Socket Preemption"]
        LOOPS["Standing Recurring Loops (SQLite)<br/>LOOP-MAIL-HOURLY (3600s) • Custom Loops"]
        SIEVE["Untrusted-Doc Intake Sieve (tools=OFF)<br/>PDF/DOCX/EML -> E4B Triage -> 26B Dossier & Draft Outbox"]
        RPULSE --> LOOPS & SIEVE
    end

    subgraph Brain["🧠 Cooperative Dual-Gemma-4 Engine (Volta sm_72 CUDA0 + SingleBusGpuArbiter)"]
        EXEC["Executive Co-Architect: Gemma-4-26B-A4B-it MoE (:8090)<br/>26B Total / 3.8B Active • --swa-full • 95.5% KV Prefix Hit"]
        STEW["24/7 Memory Steward & Sieve: Gemma-4-E4B-it (:8091)<br/>Async Post-Turn Culling • Re-Embedding • T3 FP16 LoRA"]
    end

    subgraph Memory["🗄️ Proprioceptive Salience Graph, Free-RAM Scene & Attention Audit"]
        GRAPH[("SalienceMemoryGraph (SQLite WAL)<br/>Relevance-Gated 2-Hop Recall • Post-Trim Reinforce")]
        RAM["FreeRamContextManager<br/>6-Turn Block-Anchored KV Prefix + Hot Bank"]
        VAULT["0600 AES-256-GCM Crypto-Vault<br/>VAULT_REF:* Capability Pointers"]
    end

    subgraph Herdr["☎️ White House Red Phone, Herdr (>= 0.9.5) & Command Deck (:8095)"]
        HOTLINE["HerdrOrchestrationBridge + Host herdr_heal<br/>Fail-Closed Tab Isolation: agy • codex • claude"]
        MCP["39-Tool Inbound MCP Server (gemma-os mcp)<br/>+ Outbound MCP Client Hub (VAULT_REF)"]
        DECK["5-Color Desktop & iPhone 16e/SE Pocket Command Deck (:8095)<br/>CSRF/DNS-Rebinding Hardened • Gauges • Pulse Switchboard"]
    end

    STT --> RAM
    RPULSE <-->|"gos.sock (0600)"| STEW & EXEC
    GRAPH <--> RAM
    RAM -->|"~226 Delta Tokens (1.78s Prefill)"| EXEC
    EXEC -->|"Live SSE Clause Stream"| TTS
    EXEC -->|"Completed Turn"| STEW
    STEW -->|"Weight-Over-Time Culling"| GRAPH
    EXEC <--> HOTLINE
    HOTLINE <-->|"Auto-Spool + Progressive Review"| MCP
    VAULT -.->|"Zero-Leak Execution"| MCP
    DECK <-->|"Tailnet / Localhost"| EXEC
```

---

## 🚀 Turnkey Open-Source Jetson & Linux Quickstart

### Prerequisites
1. **External NVMe / USB 3.2 SSD** mounted with `>= 40 GB` free (GemmaOS enforces strict SSD boundary gates so scratch, builds, logs, and SQLite WAL traffic never wear system eMMC).
2. **Linux / JetPack Packages:** `python3 (>= 3.8)`, `bubblewrap` (`bwrap`), `rustc` & `cargo` (`>= 1.70`), `openssl`, `sqlite3`, `git`, and optional `poppler-utils` (`pdftotext` for PDF resume intake).
3. **[`Herdr`](https://github.com/herdrdev/herdr) (`>= 0.9.5`) Multi-Agent Terminal Runtime** ([`https://herdr.dev`](https://herdr.dev)) — powers Gemma-Prime's persistent `agy`, `codex`, and `claude` agent tabs and White House Red Phone hotline.
4. **`llama-server`** compiled with CUDA (`-DGGML_CUDA=ON`, `sm_72` on Xavier) + quantized **Gemma-4-E4B-it** (`:8091`) and **Gemma-4-26B-A4B-it** (`:8090`) GGUF weights on your SSD.

### 1-Command Preflight & Bootstrap

```bash
git clone https://github.com/alanchelmickjr/gemma-os.git
cd gemma-os

# 1. Verify SSD mount, system binaries, install Herdr >= 0.9.5 if missing,
#    compile native Rust bin/gemma-pulse on SSD, and link ~/.local/bin/gemma-os:
GEMMA_OS_STORAGE_ROOT=/path/to/mounted/ssd ./scripts/bootstrap_jetson.sh --install-herdr

# (Optional non-mutating health & prerequisite check at any time:)
./scripts/bootstrap_jetson.sh --check-only
```

### Wire `gemma-os` MCP Into Your Herdr Agents & Launch

```bash
# Register GemmaOS's 39-tool MCP server in Codex and Claude Code (inside your `codex`, `agy`, `claude` Herdr tabs)
codex mcp add gemma-os -- ~/.local/bin/gemma-os mcp
claude mcp add -s user gemma-os -- ~/.local/bin/gemma-os mcp

# Launch Steward (:8091), Executive (:8090), Rust gemma-pulse (DISARMED), and Command Deck (:8095)
~/.local/bin/gemma-os up

# Call Gemma-Prime directly over the White House Red Phone from any terminal
~/.local/bin/gemma-os red-phone "Status check on Job Spine and recurring loops"

# Run the full 64-Python + 2-Rust SSD verification suite
./scripts/build_gemma_pulse.sh
TMPDIR=/path/to/mounted/ssd/gemma-os/tmp PYTHONPATH=src python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

---

## ⏱️ Measured Real-Time Performance (64 GB Jetson AGX Xavier)

| Pipeline Stage | Engine / Subsystem | Measured Latency | Notes |
| :--- | :--- | ---: | :--- |
| **Lane-P0 GPU Preemption** | Native Rust `bin/gemma-pulse` (`Shutdown::Both` + `_check_client_aborted`) | **`< 25 ms`** | Aborts in-flight background P1/P2 work immediately on voice/chat |
| **Wake / Sleep Toggle** | `microWakeWord` PCAN MixConv + `Zipformer-KWS-3.3M` | **`< 8 ms` / frame** | `< 1.5%` CPU on `Cores 4,5`; `"Hello Gemma-Prime"` wakes & sleeps |
| **Acoustic STT Decode** | `Parakeet-TDT-0.6B-v2` (`sherpa-onnx` INT8, 6 threads) | **`460 – 1,220 ms`** | Non-safety `Cores 2–7` at `NI -14`; 450 ms consonant pre-roll |
| **Causal Recall & Scene** | `SalienceMemoryGraph` + `FreeRamContextManager` | **`3 – 32 ms`** | Relevance-gated 2-hop spreading + weight-over-time scene |
| **T1 Belief Plasticity** | Contrastive metric step + `SUPERSEDES` graph edge | **`< 5 ms`** | Triggered automatically on conversational corrections |
| **26B MoE KV Prefill** | `Gemma-4-26B-A4B-it` (`Q4_K_M`, `--swa-full`, Slot 0) | **`1,778 ms`** | **`95.5%` KV prefix hit** (`4,774` cached / `226` delta tokens) |
| **First Spoken Audio Out** | Live SSE token stream $\rightarrow$ `Kokoro-82M` (`af_heart`) | **`~3.2 – 3.9 s`** | Lead-in clause synthesizes in parallel while 26B generates |

---

## 🔧 Core Subsystems

### 1. Cooperative Dual-Model Heartbeat (`Navigator + Executive`)
* **`Steward-E4B` (`127.0.0.1:8091`):** Runs `Gemma-4-E4B-it` asynchronously during voice-quiet windows to score salience signals, store durable `OPEN_LOOP` / `CORRECTION` / `DECISION` / `CONCEPT` nodes, re-index refined `embedding_f32` vectors, and run Lane-P1 resume/email rubric triage.
* **`Executive-26B-A4B` (`127.0.0.1:8090`):** Runs `Gemma-4-26B-A4B-it` (`UD-Q4_K_M`) with `--swa-full` KV cache, zero-stall execution rules, and a 33-tool harness spanning Red Phone, recurring loops, Bubblewrap, Project Spine, outbound MCP, and LAN/web search.

### 2. Native Rust `gemma-pulse` 24/7 Preemptive Core & Recurring Loops
* **Zero-Crate Native Rust Reactor (`rust/gemma_pulse/src/main.rs`):** Compiles in `< 45 s` with 100% Rust stdlib (`~430 KB` binary, `< 3 MB` RSS). Always boots **`DISARMED`** until explicitly armed in the Command Deck (`⚡ PULSE`).
* **Standing Recurring Loops (`autonomous_recurring_loops`):** Seeded with **`LOOP-MAIL-HOURLY`** (`3600 s` interval via `codex` read-only Gmail sync) and extensible by Gemma-Prime herself (`recurring_loop_list` / `upsert` / `toggle` / `run`) with atomic SQLite lease claiming and 5-minute failure/timeout backoff.
* **Untrusted-Document Firewall (`tools=OFF`):** Resumes and emails dropped in `data/intake/inbox/` (`.pdf`, `.docx`, `.eml`, `.json`, `.txt`, `.html`) are wrapped inside `<untrusted_external_document>` and evaluated strictly with tool execution disabled, staging shortlisted candidate dossiers and `DRAFT_OUTBOX` replies for 1-tap operator approval.

### 3. Salience-Weighted Graph Memory, Attention Audit & Free-RAM Scene
* **Relevance-Gated Recall & Post-Trimming Reinforcement:** Monotonic `max(0.0, sem_cos)` relevance gating eliminates environmental-similarity monopolies (`fidelity_score >= 0.85`), 2-hop causal spreading pulls linked architectural decisions, and `recall_count` increments strictly on post-trim admitted memories.
* **3-Stage Attention Flight Recorder (`attention_audit.jsonl`):** Logs `FRAME_CURATE`, `PROMPT_PACK`, and `STEWARD_DIGEST` telemetry on SSD, paired with `gemma_attention_audit` quantifying `information_drop` and `ghost_context`.

### 4. Full-Duplex Hardware-AEC Voice, `microWakeWord` & Lifting Wavelets
* **Anker PowerConf Integration (`291a:3301`):** Hardware AEC + Report `0x02` Telephony LEDs (Blue DOA listening, Red mute sync, Breathing Green speech) and `< 50 ms` Silero VAD barge-in.
* **Daubechies–Antonini `CDF 9/7` (`bior4.4`) Wavelets (`src/gemma_os/wavelets.py`):** Zero-dependency $O(N)$ lifting DWT/IDWT (`< 1e-11` error), Garrote BayesShrink consonant preservation (`> 5 dB` SNR gain), and 20-D personal speaker profiling.

### 5. 5-Color Desktop & iPhone Pocket Command Deck (`http://127.0.0.1:8095`)
* **5-Color Unified Live Stream:** Every actor is visually distinct at a glance in `#chatLog`:
  1. **Brass Gold:** `OPERATOR` (Alan)
  2. **Plasma Cyan:** `GEMMA-OS` (Gemma-Prime $\rightarrow$ Operator)
  3. **Verdigris Emerald:** `☎ AGY@HERDR → GEMMA` (inbound agent hotline & Work Order submissions)
  4. **Aetheric Violet:** `☎ GEMMA → AGENT` / `☎ ALAN VIA GEMMA → AGY@HERDR` (outbound Gemma-Prime dispatches & single-console `/agy <msg>` operator hotline relays to `agy` / `codex` / `claude`)
  5. **Burnished Copper-Coral:** `⚡ GEMMA-PULSE // AUTONOMOUS` (live P1 sieve, P2 dossiers & recurring loops)
* **iPhone 16e / iPhone SE Pocket Cockpit (`<= 819px`):** `100dvh` (`visualViewport --vvh`) zero-outer-scroll flex layout, 4-tab thumb dock (`CHAT` | `GAUGES` | `SPINE / PIPE` | `LOGS`), 1-line Nixie ticker, and `16px` no-zoom auto-growing 1-line pill composer.

### 6. Deterministic Safety Gates, Coffee-Shop Security & Crypto-Vault
* **Public Wi-Fi / Tailnet Hardening:** `Host` DNS-rebinding allowlist (`localhost`, `127.0.0.1`, Tailscale `100.64.0.0/10` / `*.ts.net`), `Sec-Fetch-Site` + `Origin` + `Content-Type: application/json` CSRF enforcement, `Content-Security-Policy`, and cloud-metadata / local-control-plane SSRF guards on `net_fetch`.
* **Fail-Closed `Herdr` Tab Isolation & Host `herdr_heal`:** Only tabs explicitly named in `allowed_tab_labels` and enabled on the Command Deck switchboard (`AGY: ON`, `CODEX: ON`, `CLAUDE: ON`) can be read or prompted—protecting separate research tabs with `GateViolationError`. Host-side `herdr_heal` strips `HERDR_ENV` and safely recovers crashed `herdr` sockets (`ECONNREFUSED` + inode revalidation) without ever spawning duplicate servers.

---

## 🔁 Progressive Multi-Agent Engineering Workflow

Locked permanently in Gemma-Prime's immutable standing rules (`R-PROGRESSIVE-REVIEW-AND-COMMITS`):

1. **Liberal Atomic Commits ("Git Is Your Free Time Machine"):** Commit locally for each independent logic change—never bundle feature code, review fixes, bootstrap scripts, and doc updates into a single commit.
2. **Progressive (Non-Repetitive) Outside Reviews:**
   * **`agy`** implements & commits the change locally on SSD-backed `main`.
   * **`codex`** runs the first independent read-only review $\rightarrow$ assumptions are tested empirically, real findings are fixed and committed (`fix(codex-review): ...`).
   * **`claude`** (`/review`) runs the second pass against the **already-hardened** commit $\rightarrow$ assumptions are verified with a grain of salt, real findings are fixed and committed (`fix(claude-review): ...`).
3. **Push Only Tested Green Iterations:** Run `./scripts/build_gemma_pulse.sh` + the full SSD `unittest` suite and `git push origin main` only when every test is green.

---

## 📂 Repository Layout

```text
gemma-os/
├── rust/gemma_pulse/         # Zero-crate native Rust 24/7 preemptive autonomous reactor (<25ms P0 yield)
├── bin/
│   ├── gemma-os              # Zero-install CLI, Socket Daemon & 39-tool MCP stdio launcher
│   └── gemma-pulse           # Compiled release binary built reproducibly on SSD
├── src/gemma_os/
│   ├── orchestrator.py       # 24/7 MasterOrchestrator, staged boot, gemma-pulse supervisor & consolidation
│   ├── pulse_engine.py       # Autonomous intake sieve (PDF/DOCX/EML), untrusted-doc firewall & recurring loops
│   ├── coordinator.py        # Cooperative Steward+Executive loop, 3-stage attention audit & SSE streamer
│   ├── memory_graph.py       # Proprioceptive SalienceMemoryGraph (SQLite WAL), 2-hop recall & SUPERSEDES
│   ├── ram_context.py        # Dynamic /proc/meminfo Free-RAM Hot Bank & weight-over-time scene focus
│   ├── sandbox.py            # Bubblewrap SSD sandbox, fail-closed Herdr bridge, Red Phone & host herdr_heal
│   ├── duplex_audio.py       # Anker PowerConf HID LEDs, Parakeet/Moonshine STT & streamed Kokoro TTS
│   ├── wakeword.py           # 10ms microWakeWord MixConv + Zipformer KWS + non-safety CPU affinity
│   ├── wavelets.py           # Daubechies-Antonini CDF 9/7 lifting denoiser & 20-D speaker adapter
│   ├── plasticity.py         # T1 (<5ms) online contrastive metric learning & T2 Volta CUDA0 AdamW replay
│   ├── lora_hotswap.py       # T3 FP16 GGUF LoRA validator (sm_72 gate), hot-swap & automatic rollback
│   ├── project_spine.py      # Relational Project/Repo registry, AI PM Job Spine & AGY@HERDR Work Orders
│   ├── mcp_server.py         # 39-tool inbound MCP stdio server (NDJSON & Content-Length framing)
│   ├── mcp_client.py         # Outbound MCP stdio client hub with VAULT_REF secret injection
│   ├── vault.py              # 0600 AES-256-GCM encrypted credential vault & automatic secret scrubber
│   ├── dashboard.py          # CSRF/DNS-rebinding hardened HTTP/JSON telemetry & Command Deck server (:8095)
│   └── ui/dashboard.html     # 5-color Desktop + iPhone 16e/SE Space-Edge Steampunk Command Deck UI
├── scripts/
│   ├── bootstrap_jetson.sh   # Turnkey open-source Jetson / Linux preflight & setup script
│   ├── ensure_herdr.sh       # Herdr (>= 0.9.5) runtime checker & installer
│   ├── build_gemma_pulse.sh  # Reproducible SSD-only Cargo test + release build (auto-cleans scratch)
│   └── train_microwakeword_5080.py
├── docs/                     # 13 deep-dive architecture & mathematical specifications
├── tests/                    # 64 Python + 2 Rust end-to-end & unit verification tests (SSD-isolated)
└── .env.example              # Complete typed configuration template (zero magic numbers)
```

---

## 📚 Architecture & Engineering Specifications (`docs/`)

* [**System Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — Cooperative Navigator + Executive topology, single-bus GPU arbitration, Architect-By-Default read-only gate, and 3-tier memory hierarchy.
* [**Memory & Salience Graph (`docs/MEMORY_GRAPH_SPEC.md`)**](docs/MEMORY_GRAPH_SPEC.md) — Proprioceptive snapshots, salience equations, coupled exponential forgetting, `SUPERSEDES` causal revision, and `AttentionFrame` schema.
* [**Continuous Temporal Stream & Free-RAM Context (`docs/CONTINUOUS_RAM_CONTEXT_SPEC.md`)**](docs/CONTINUOUS_RAM_CONTEXT_SPEC.md) — 6-turn block-anchored KV-prefix stability, `/proc/meminfo` dynamic free-RAM hot context bank, and Steward weight-over-time scene focus.
* [**Master Orchestrator, Chat & Full-Duplex Audio (`docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md`)**](docs/ORCHESTRATOR_CHAT_AND_DUPLEX_AUDIO.md) — Sequential staged boot, zero-flag conversational correction plasticity, SSE clause streaming, and `< 50 ms` Silero barge-in.
* [**`microWakeWord`, Non-LLM STT Benchmark & Core Pinning (`docs/MICROWAKEWORD_AND_STT_ARCHITECTURE.md`)**](docs/MICROWAKEWORD_AND_STT_ARCHITECTURE.md) — Streaming MixConv + Zipformer KWS, 450 ms circular pre-roll, `Parakeet-TDT-0.6B-v2` vs `Moonshine-Base` benchmarks, and non-safety Carmel core precedence.
* [**Daubechies & Antonini Biorthogonal Lifting Wavelets (`docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md`)**](docs/DAUBECHIES_ANTONINI_WAVELET_STUDY.md) — $O(N)$ `CDF 9/7` (`bior4.4`) lifting steps, non-negative Garrote BayesShrink consonant preservation, and 20-D speaker-adaptive subband profiling.
* [**Real-Time Multi-Timescale Plasticity (`docs/REALTIME_TRAINING_AND_E2E_TESTS.md`)**](docs/REALTIME_TRAINING_AND_E2E_TESTS.md) — T1 `< 5 ms` online contrastive metric learning, T2 Volta `CUDA0` AdamW replay, and T3 `FP16` GGUF LoRA hot-swap & rollback.
* [**Encrypted Vault, Priority Tiers & PowerConf HID LEDs (`docs/VAULT_PRIORITIES_AND_LED_STATES.md`)**](docs/VAULT_PRIORITIES_AND_LED_STATES.md) — `0600` AES-256-GCM vault, `VAULT_REF:*` pointers, secret redaction, and Anker Report `0x02` Telephony LEDs.
* [**Space-Edge Steampunk Command Deck (`docs/STEAMPUNK_DASHBOARD_SPEC.md`)**](docs/STEAMPUNK_DASHBOARD_SPEC.md) — Desktop & iPhone pocket cockpit UI (`:8095`), 5-color unified stream, hardware/memory chronometers, mechanical odometer, and Gantt pipeline waterfall chart.
* [**Bubblewrap (`bwrap`) Sandbox & LAN/Internet Harness (`docs/SANDBOX_AND_NETWORK_SPEC.md`)**](docs/SANDBOX_AND_NETWORK_SPEC.md) — Kernel VFS isolation, SSD `/workspace` & `/tmp` redirection, polyglot `symbol_outline`, and Executive tool loop.
* [**Bidirectional UNIX Socket, CLI & MCP Bridge (`docs/BIDIRECTIONAL_BRIDGE_MCP.md`)**](docs/BIDIRECTIONAL_BRIDGE_MCP.md) — Streaming `0600` UNIX socket RPC, zero-daemon SQLite WAL fallback, and MCP stdio server.
* [**Project Registry, Job Spine & Outbound MCP Hub (`docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md`)**](docs/PROJECT_SPINE_AND_MCP_CLIENT_SPEC.md) — Relational `projects` / `job_tasks` / `work_orders`, built-in `gemma_diag` MCP server, and `VAULT_REF` outbound MCP hub.
* [**Manual-Read `herdr` Work-Order Supervision (`docs/HERDR_MANUAL_WORK_ORDER_SUPERVISION.md`)**](docs/HERDR_MANUAL_WORK_ORDER_SUPERVISION.md) — Zero-phantom-`IN_PROGRESS` rule, `AGY_INBOX.md` handoff contract, and deterministic `SubagentWorkOrderGate` review flow.

---

## 📜 License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) for full details.
