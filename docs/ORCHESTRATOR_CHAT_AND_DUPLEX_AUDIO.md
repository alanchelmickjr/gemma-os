# Master Orchestrator, Conversational Learning, Consolidation & PowerConf Full-Duplex Audio

This document specifies GemmaOS's always-on process supervisor, conversational real-time correction loop, background long-term consolidation worker, and Anker PowerConf hardware-AEC full-duplex voice pipeline.

All timeouts, audio sample rates, VAD windows, and intervals are configured via named fields in `GemmaOSConfig` / [`.env.example`](../.env.example)—zero hardcoded magic numbers.

---

## 1. Independent Master Orchestrator (`gemma-os up | down | ps`)

`MasterOrchestrator` (`src/gemma_os/orchestrator.py`) supervises the entire local GemmaOS runtime without external cloud dependencies or container sprawl:

```mermaid
flowchart TB
    Master["MasterOrchestrator\n(PID & State File on SSD)"]
    Master -->|"Supervises & Healthchecks"| Steward["Steward Server (:8091)\nGemma-4-E4B-it (CUDA0)"]
    Master -->|"Supervises & Healthchecks"| Exec["Executive Server (:8090)\nGemma-4-26B-A4B-it MoE (CUDA0)"]
    Master -->|"Hosts 0600 Socket"| Sock["UnixSocketDaemon\n(gos.sock on SSD)"]
    Master -->|"Periodic Quiet-Window Check"| Consol["LongTermConsolidationWorker\n(SingleBusGpuArbiter: PHASE_IDLE_CONSOLIDATION)"]
```

* **Crash Recovery & Health Monitoring:** Polls `/health` every `HEALTHCHECK_INTERVAL_SECONDS`; automatically restarts either `llama-server` child if it exits unexpectedly while preserving PID/state metadata under `${GEMMA_OS_DATA_DIR}/orchestrator_state.json`.
* **Graceful Teardown (`gemma-os down`):** Sends `SIGTERM`, waits cleanly for child model servers and the UNIX socket to flush SQLite WAL checkpoints, and removes PID/socket files.

---

## 2. Long-Term Background Consolidation Worker

Runs inside `MasterOrchestrator` on a `CONSOLIDATION_CHECK_INTERVAL_SECONDS` tick:

1. **Quiet-Window Gate:** Checks elapsed time since the last active user/MCP turn. Consolidation runs *only* when idle time $\ge \text{IDLE\_CONSOLIDATION\_QUIET\_SECONDS}$.
2. **Bus Arbitration:** Acquires `SingleBusGpuArbiter("PHASE_IDLE_CONSOLIDATION")` so background GPU replay never collides with an incoming user turn.
3. **Three Consolidation Passes:**
   * **Forgetting Pass:** Calls `SalienceMemoryGraph.run_consolidation_cycle()` to prune decayed low-salience traces ($S_0 e^{-\lambda \Delta t} < \text{LOW\_SALIENCE\_PRUNE\_THRESHOLD}$).
   * **Volta `CUDA0` Contrastive Replay (T2):** Runs `OnlinePlasticityEngine.run_cuda_replay_batch()` when `pending_cuda_triplets > 0`.
   * **LoRA Crystallization Manifest (T3):** Exports locked high-salience `CORRECTION` / `PROCEDURAL` lessons to `consolidated_lessons.jsonl` and emits a versioned `lora_manifest_v<N>.json` once accumulated lessons reach `LORA_CRYSTALLIZE_THRESHOLD`.

---

## 3. Conversational Chat & Automatic Correction Plasticity (`gemma-os chat`)

`ConversationalSession` (`src/gemma_os/chat_session.py`) drives both terminal text chat and full-duplex voice turns:

* **Sliding Dialogue + Live `AttentionFrame`:** Maintains bounded turn history (`CHAT_HISTORY_MAX_TURNS`) while prepending a fresh, Steward-curated `AttentionFrame` before each `26B-A4B` turn.
* **Zero-Flag Real-Time Correction Learning:** When the operator issues a natural-language correction (e.g., *"no, stop doing X, use Y instead"*) referencing the previous turn's recalled memory, `ConversationalSession`:
  1. Supersedes the offending recalled belief via `supersede_node` (or records a high-salience `CORRECTION` node when no specific prior node was active),
  2. Fires an immediate `<5 ms` T1 contrastive metric step (`record_recall_feedback`) promoting the new correction over the rejected memory,
  3. Rebuilds the `AttentionFrame` *before* `Executive-26B-A4B` replies—so the correction takes effect on the very turn it is spoken.
* **Operator Control Commands:** `/status`, `/frame`, `/rules`, `/loops`, `/think on|off`, `/consolidate`, `/quit`.

---

## 4. Anker PowerConf Hardware-AEC Full-Duplex Audio (`gemma-os voice`)

### 4.1 Hardware Ground Truth (Jetson AGX Xavier + Anker PowerConf USB)
1. **Onboard Hardware DSP:** Anker PowerConf (`USB ID 291a:3301`) performs Acoustic Echo Cancellation (AEC), Noise Suppression (NS), and Automatic Gain Control (AGC) **in hardware**. Software AEC/NS must **never** be stacked on top.
2. **PulseAudio Freeze-Safe Hotplug Binding:** On this Xavier, `~/.config/pulse/default.pa` intentionally disables `module-udev-detect` and `module-switch-on-connect` to prevent desktop freezes on USB hotplug. Direct ALSA `hw:` capture leaves the PowerConf USB capture endpoint muted. Therefore, `PowerConfDuplexAudio`:
   * Locates the PowerConf ALSA card dynamically **by name** (`CARD=PowerConf` via `/proc/asound/cards`, never a hardcoded card index that shifts across reboots).
   * Registers dedicated PulseAudio endpoints (`powerconf_in`, `powerconf_out` at `AUDIO_SAMPLE_RATE_HZ=48000`, `s16le`, `1ch`) via `pactl load-module` if not already loaded.
   * Keeps a persistent `parec` capture stream open so PowerConf's blue LED ring and mic array stay active continuously.

### 4.2 True Full-Duplex Barge-In State Machine
* **Continuous Ears (`SenseVoice-Small int8 ONNX` + `Silero VAD` via `sherpa-onnx`):** Captures `48 kHz` mono PCM continuously, resamples `48 kHz -> 16 kHz` (3:1 polyphase), and runs `Silero VAD` even while `Kokoro TTS` is speaking.
* **Interruptible Streamed Mouth (`Kokoro-82M ONNX` $\rightarrow$ `48 kHz` `paplay`):** Splits `Executive-26B-A4B` responses into sentence chunks, synthesizes `24 kHz -> 48 kHz`, and streams each sentence through an interruptible `paplay` handle.
* **Instant Barge-In:** Because PowerConf's hardware AEC cancels its own speaker output at the mic array, any `Silero VAD` speech trigger while speaking is genuine operator speech. `PowerConfDuplexAudio` immediately terminates the active `paplay` process (`<50 ms`), drops queued unspoken sentences, transcribes the operator's interruption via `SenseVoice-Small`, and routes it straight into `ConversationalSession`.
