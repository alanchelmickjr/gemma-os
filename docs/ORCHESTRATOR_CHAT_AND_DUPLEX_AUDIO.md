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
* **MAXN & USB-UAS Sequential Model Staging:** On Jetson AGX Xavier MAXN, loading both `5 GB` (`E4B`) and `16.8 GB` (`26B-A4B`) GGUF weights simultaneously over USB SuperSpeed UAS (`tegra-xusb`) can saturate the 32-tag UAS queue (`uas_eh_abort_handler`). `MasterOrchestrator` therefore brings the Steampunk Command Deck (`:8095`) online in `<0.2s`, loads `Steward-E4B (:8091)` **first**, waits for `:8091/health == 200 OK`, and only then loads `Executive-26B-A4B (:8090)` followed by automatic Anker PowerConf voice resume (`WAKE: GEMMA-PRIME`).
* **Boot-Time Persistence (`/etc/fstab` + `deploy/gemma-os.service`):** Installed via `scripts/install_boot_service.py` (using `VAULT_REF:host_sudo_password`): mounts verified SSD `UUID=c60f3495-69e9-4df7-aac4-0e1fc33e873f` at boot (`nofail,x-systemd.device-timeout=20s`) before starting `gemma-os.service` (`After=network-online.target sound.target user@1001.service`).
* **Graceful Teardown (`gemma-os down`):** Sends `SIGTERM` (preserving `voice_enabled` autostart preference across reboots) with a 20s barrier + `SIGKILL` escalation so two `26B` instances can never overlap.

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

### 4.1 Hardware Ground Truth (Jetson AGX Xavier + Anker PowerConf A3321 `291a:3301`)
1. **Onboard Hardware DSP & Hard Noise Gate:** Anker PowerConf (`USB ID 291a:3301`) performs Acoustic Echo Cancellation (AEC), Noise Suppression (NS), Automatic Gain Control (AGC), and 6-mic beamforming **in hardware**. During quiet room silence, its onboard DSP noise expander clamps frames to exact digital `0x0000` and opens immediately (`peak > 5000`) on human speech. Software AEC/NS must **never** be stacked on top.
2. **PulseAudio `module-alsa-card` vs Silent Raw `hw:`:** On this Xavier, `~/.config/pulse/default.pa` intentionally disables `module-udev-detect` and `module-switch-on-connect` to prevent USB hotplug freezes. Crucially, direct ALSA `hw:` (`module-alsa-source device=hw:CARD=PowerConf,DEV=0`) lacks `HW_MUTE_CTRL` and returns permanent digital zeros on PowerConf A3321. Therefore, `ensure_powerconf_pulseaudio_endpoints`:
   * Discovers the PowerConf ALSA card dynamically **by name** (`PowerConf` via `/proc/asound/cards`).
   * Unloads any legacy raw-`hw:` `gemma_powerconf_*` modules and registers the full card via `pactl load-module module-alsa-card device_id=<idx> name=<idx>` with profile `output:analog-stereo+input:mono-fallback` (`alsa_input.<idx>.mono-fallback` & `alsa_output.<idx>.analog-stereo` at `48000 Hz s16le`).
   * Pulses USB Audio Class Feature Unit `FU_MUTE` (`amixer Mic Capture Switch off -> on`, `Mic Capture Volume 100%`, `iface=CARD,name='Keep Interface' on`, `pactl set-source-mute 0`) so Anker's internal DSP capture gate never stays latched across hangup.
3. **USB HID Telephony LEDs & Bidirectional Physical Mute Sync (`/dev/hidrawN`, Report `0x02`):**
   * Uses `/dev/hidrawN` exclusively (never `/sys/class/leds/input*::mute/brightness`, whose async kernel `hidinput_led_worker` transmits `[0x02, 0x00, 0x00]` and drops `Off-Hook`).
   * Output masks: `LISTENING = 0x11` (`Off-Hook | Mic`), `MUTED = 0x03` (`Off-Hook | Mute` $\rightarrow$ Solid Red Ring), `THINKING = 0x09` (`Off-Hook | Hold`), `SPEAKING = 0x05` (`Off-Hook | Ring` $\rightarrow$ Breathing Green Ring), `OFF = 0x00`.
   * Input Report `0x02` byte 1 bit 2 (`0x04`, `Phone Mute`) is **absolute hardware mute state** (`02 07 00` = muted, `02 03 00` = unmuted). `poll_hardware_mute_state(current_muted)` synchronizes both physical Mute and physical Unmute taps back to `voice_control.json` and the Dashboard without false-triggering on Off-Hook greeting echoes.

### 4.2 True Full-Duplex Barge-In State Machine
* **Continuous Ears (`SenseVoice-Small int8 ONNX` `ASR_LANGUAGE=en` + `Silero VAD` via `sherpa-onnx`):** Captures `48 kHz` mono PCM continuously, resamples `48 kHz -> 16 kHz` (3:1 polyphase), and runs `Silero VAD` even while `Kokoro TTS` is speaking.
* **Interruptible Streamed Mouth (`Kokoro-82M ONNX` $\rightarrow$ `48 kHz` `paplay`):** Splits `Executive-26B-A4B` responses into sentence chunks, synthesizes `24 kHz -> 48 kHz`, and streams each sentence through an interruptible `paplay` handle.
* **Instant Barge-In:** Because PowerConf's hardware AEC cancels its own speaker output at the mic array, any `Silero VAD` speech trigger while speaking is genuine operator speech. `InterruptibleKokoroMouth.barge_in()` immediately terminates the active `paplay` process (`<50 ms`) and drops queued sentences.

### 4.3 `"Hello Gemma-Prime"` Wakeword & Rolling Conversation Window
* **Wake-Phrase Gate (`VOICE_WAKEWORD_ENABLED=true`, `VOICE_WAKEWORD_PHRASE="Hello Gemma-Prime"`):**
  * While in `WAKE_STANDBY`, ambient room speech is ignored until the operator speaks **`"Hello Gemma-Prime"`** (matching phonetic SenseVoice English spellings including `"Hello Gemma-Prime"`, `"Hello, Jim a prime"`, `"Hello Jema Prime"`, `"Hello Jemma Prime"`, `"Hello Gema Prime"`).
  * **Standalone Wake (`"Hello Gemma-Prime"`):** Immediately opens the active conversation window (`VOICE_CONVERSATION_WINDOW_SECONDS=45`), replies `"Yes, Alan? I'm listening."` via Kokoro TTS with zero LLM wait, and enters `LISTENING`.
  * **Inline Wake + Command (`"Hello Gemma-Prime, <request>"`):** Opens the conversation window and executes `<request>` immediately in one turn.
  * **Rolling Conversation Window & Sleep Command:** Refreshes for `45s` after each completed spoken reply so multi-turn dialogue never requires repeating the wakeword; saying `"stand by"` or `"go to sleep"` returns immediately to `WAKE_STANDBY`. Live `WAKE: ON / OFF` toggle is exposed in the Command Deck.
