# Space-Edge Steampunk Command Deck & Telemetry Dashboard Specification

> **Design Principle:** Zero external CDNs, zero bloated JS frameworks, and zero fake telemetry. Every analog brass gauge, Nixie readout, retrieval chrono-scope, vault lockbox indicator, and teletype chat response is driven by live hardware sensors (`sysfs` / `procfs`) and the embedded SQLite WAL `SalienceMemoryGraph` on the Jetson AGX Xavier SSD.

---

## 1. Visual & Interaction Architecture ("Aether-Volta Mk.IV Bridge")

The dashboard blends **deep-space orbital telemetry** (obsidian hull `#07090d`, Cerenkov cyan plasma arcs, emerald pilot lamps) with **tactile Victorian/steampunk brass instrumentation** (riveted gunmetal bulkheads, chamfered brass bezels, animated SVG planetary gearwork, 240° analog needle manometers, and warm Nixie amber readouts):

1. **Volta `sm_72` Engine Room (Hardware Dials):**
   * **Volta GPU Load & Die Temp Dial (`0–100%`):** Reads Jetson `nvgpu` load directly from `/sys/devices/gpu.0/load` (`permille / 10.0`) and `GPU-therm` (`°C`) from `/sys/class/thermal/thermal_zone*`.
   * **Carmel 8-Core CPU Tachometer (`0–100%`):** Computes real delta CPU utilization across `/proc/stat` ticks alongside `CPU-therm` and `Tboard_tegra` (`°C`).
   * **64 GB Unified LPDDR4x Reservoir Dial:** Tracks unified CPU+GPU memory pressure from `/proc/meminfo` (`MemTotal - MemAvailable`).
   * **Verified SSD Hull Storage Gauge:** Reads `os.statvfs(GEMMA_OS_STORAGE_ROOT)` (`Used / Free GiB`).
2. **Proprioceptive Memory & Retrieval Chrono-Scope (Memory & Plasticity Dials):**
   * **Salience Pressure Manometer (`0.00–1.00`):** Live mean retained salience $S(t) = S_0 e^{-\lambda \Delta t}$ across active graph nodes, plus 4-tier priority distribution (`CRITICAL_LOCKED`, `OPERATIONAL_HIGH`, `EPISODIC_STANDARD`, `EPHEMERAL_NOISE`).
   * **Retrieval Resonance & Plasticity Galvanometer:** Tracks cumulative recall hits (`SUM(recall_count)`), published `AttentionFrame` count, `<5 ms` T1 online contrastive training steps, EMA loss, pending Volta `CUDA0` replay triplets, and causal edge counts (`SUPERSEDES`, `CAUSED`).
   * **Interactive Recall Probe:** Fires live `recall` queries from the dashboard, displaying ranked memory cards, retained salience bars, causal lineage edges, and kicking the retrieval needle in real time.
3. **Aetheric Crypto-Vault Brass Lockbox (`AES-256-GCM`):**
   * Displays `.vault.key` (`0400`) and `vault.aes256gcm` (`0600`) seal status and `CRITICAL_LOCKED` `VAULT_REF:<key>` capability pointers—**never transmitting plaintext secrets over HTTP**.
   * Includes a masked **"Seal Sensitive Memory / Password"** hatch (`POST /api/vault/seal`) that encrypts credentials directly into `EncryptedVault` and registers `VAULT_REF:<key>` without passing secrets through LLM prompts or chat history.
4. **Aether-Teletype Conversational Chat Console:**
   * Stateful text chat coupled to `ConversationalSession` (`Steward-E4B` pre-turn `AttentionFrame` + `Executive-26B-A4B` MoE response).
   * Scrubs accidental inline secrets via `scrub_potential_secrets` *before* retaining chat history or building prompts.
   * Flashes a live **"PLASTICITY ENGAGED"** telegraph banner whenever a conversational correction (`"No, use X instead..."`) supersedes a prior belief in `<5 ms`.
   * Includes physical brass toggles for **Native Thinking Trace**, **Consolidate & Prune**, **Volta `CUDA0` Replay**, and **Ignite / Shutdown Engines (`gemma-os up` / `down`)**.
5. **Half-Screen Zero-Scroll Cockpit + Mobile Responsive Stack & Live Chrono-Logs:**
   * **Slim Single-Row Masthead (`~34 px`):** Half-height header bar on half-screen/desktop (`>= 820 px`) that stacks cleanly on mobile (`< 820 px`).
   * **Half-Size 6-Dial Top Binnacle (`76 × 56 px` SVG Chronometers):** All six analog brass gauges (`VOLTA GPU`, `CARMEL CPU`, `64G RAM`, `NVME SSD`, `SALIENCE`, `RETRIEVALS`) sit in a single compact strip across the top (`6 × 1` on `>= 820 px`, `3 × 2` on mobile), locking the desktop/half-screen view to `100vh` with **zero outer page scrolling**.
   * **Live System & Model Log Tail (`ALL` / `ORCH` / `STEWARD` / `EXEC`):** Streams secret-scrubbed log tails from `${GEMMA_OS_LOG_DIR}/{master_orchestrator,steward_server,executive_server}.log` directly inside the right-hand instrument stack.

6. **Anker PowerConf Full-Duplex Voice & Physical LED Controls in Console Header:**
   * **True Live Voice State Badge:** Reflects real hardware/daemon state (`VOICE OFF`, `STARTING...`, `LISTENING`, `MUTED`, `THINKING`, `SPEAKING`) rather than a static label.
   * **Inline Console Controls (`VOICE ON / OFF`, `MUTE / UNMUTE`, `SHUSH`):** Starts/stops the managed `48 kHz` hardware-AEC voice daemon (`AlwaysOpenPowerConfEars` + `InterruptibleKokoroMouth` + `PowerConfLedController`), toggles instant microphone mute (driving both USB HID Report `0x02` and `/sys/class/leds/*::mute/brightness` Red Ring LED + `pactl set-source-mute`), cuts off TTS playback on demand (`SHUSH`), and streams spoken voice transcripts directly into the Teletype Chat Console and `VOICE` log tab (`voice_duplex.log`).

---

## 2. HTTP & JSON API Contract (`GemmaOSDashboardServer`)

Configured via `.env` / `GemmaOSConfig` (`DASHBOARD_ENABLED=true`, `DASHBOARD_HOST=127.0.0.1`, `DASHBOARD_PORT=8095`, `DASHBOARD_POLL_INTERVAL_MS=2000`):

| Endpoint | Method | Purpose | Security Invariant |
| :--- | :--- | :--- | :--- |
| `/` | `GET` | Serves self-contained Space-Edge Steampunk Command Deck (`dashboard.html`) | Localhost bind (`127.0.0.1`) by default; zero external network requests |
| `/api/telemetry` | `GET` | Unified JSON payload (`hardware`, `memory`, `retrievals`, `vault`, `engines`, `voice`) | `vault` block exposes `VAULT_REF:*` metadata only—zero secret values |
| `/api/logs` | `GET` | Tails `${GEMMA_OS_LOG_DIR}/*.log` (`?source=all\|orchestrator\|voice\|steward\|executive&lines=60`) | Scrubs every line through `scrub_potential_secrets` before serialization |
| `/api/chat` | `POST` | Runs one `ConversationalSession` turn or `/command` (`{"message": "...", "enable_thinking": false}`) | Scrubs inline secrets before `history` append; gracefully reports offline Executive state if `:8090` is stopped |
| `/api/voice` | `POST` | Controls Anker PowerConf duplex voice & physical LEDs (`{"action": "start" \| "stop" \| "mute" \| "unmute" \| "shush"}`) | Scrubs spoken transcripts via `scrub_potential_secrets` and confines IPC state files to `${GEMMA_OS_DATA_DIR}` |
| `/api/recall` | `POST` | Executes live salience-weighted causal recall (`{"query": "...", "max_slots": 6}`) | Reinforces recalled nodes and returns scores + 1-hop causal edges |
| `/api/vault/seal` | `POST` | Seals sensitive password/token (`{"key_name": "...", "secret_value": "...", "description": "..."}`) | Writes directly to `0600` AES-256-GCM SSD vault + `VAULT_REF:*` pointer; response never echoes `secret_value` |
| `/api/orchestrator` | `POST` | Executes `{"action": "up" \| "down" \| "consolidate" \| "cuda_replay"}` | Runs under `StorageBoundaryGate` and `SingleBusGpuArbiter` |
