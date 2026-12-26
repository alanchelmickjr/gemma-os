# Encrypted Memory Vault, Priority Tiers & Anker PowerConf HID LED States

> **Core Security Invariant:** Stateless frontier AI sessions come and go, so GemmaOS must persist privileged machine capabilities across sessions—**without ever storing plaintext secrets in `memory_nodes`, `AttentionFrame` prompts, logs, `argv`, or git.**

---

## 1. Two-Part Secret Persistence: Encrypted Vault + Graph Capability Pointer

Storing raw credentials inside an LLM memory graph is a critical vulnerability: active recall would inject plaintext passwords directly into LLM prompts and MCP tool transcripts.

GemmaOS splits secret persistence into two strictly separated layers:

1. **AES-256-GCM Encrypted Vault (`src/gemma_os/vault.py`, on verified SSD):**
   * Uses OpenSSL `libcrypto` (`EVP_aes_256_gcm`) authenticated encryption with a unique 96-bit random IV and 128-bit authentication tag per seal operation.
   * **Key Isolation:** 256-bit machine key stored at `${GEMMA_OS_DATA_DIR}/.vault.key` (`0400` owner-only); encrypted payload stored at `${GEMMA_OS_DATA_DIR}/vault.aes256gcm` (`0600` owner-only). Both are gitignored (`data/`, `*secret*`, `*.key`).
   * **Zero-Leak Privileged Execution (`exec_sudo`):** Pipes `host_sudo_password` directly over an in-memory `stdin` descriptor to `sudo -S -p ""`—never placing secrets in command-line arguments (`ps aux`), environment variables, or LLM tool responses.
2. **Graph Capability Pointer (`VAULT_REF:<secret_name>` in `SalienceMemoryGraph`):**
   * Whenever a secret is stored in `EncryptedVault`, GemmaOS automatically registers a **`CRITICAL_LOCKED`** (`salience = 1.0`, `decay_lambda = 0.0`) pointer node in `SalienceMemoryGraph` containing *only* the key identifier and usage purpose (e.g., `VAULT_REF:host_sudo_password — Host robot sudo capability available via GemmaOS vault`).
   * Result: GemmaOS and future MCP sessions always remember *that* root/credential capability exists and *how* to invoke it, while plaintext values never enter model context.
3. **Automatic Secret-Scrubbing Gate at Memory Ingest:**
   * `scrub_potential_secrets(text)` scans every summary entering `SalienceMemoryGraph.ingest_node` and redacts inline tokens/passwords (`ghp_*`, `gho_*`, `sk-*`, `password=...`, `VAULT_SECRET:...`) before SQLite persistence.

---

## 2. Explicit 4-Tier Memory Priority Hierarchy

In addition to continuous multi-signal salience scoring, GemmaOS supports explicit priority tiers governing retention floors and forgetting behavior:

| Priority Tier | Initial Salience Floor | Decay Rate ($\lambda$) | Eviction Policy | Intended Use |
| :--- | ---: | ---: | :--- | :--- |
| **`CRITICAL_LOCKED`** | `1.00` | `0.0` (Immortal) | Never pruned; only retired via `SUPERSEDES` | Standing rules, `VAULT_REF:*` capability pointers, safety boundaries |
| **`OPERATIONAL_HIGH`** | `max(S_0, 0.85)` | `0.0` (Locked) | Retained until explicitly closed or superseded | Open commitment loops, verified operator corrections, hardware quirks |
| **`EPISODIC_STANDARD`** | Clamped `S_0` (Invariant I) | $\frac{\ln 2}{T_{1/2}}(1 - S_0)$ | Competitive `AttentionFrame` slot eviction | Normal architectural decisions, benchmark runs, subagent outcomes |
| **`EPHEMERAL_NOISE`** | `min(S_0, 0.15)` | $2 \times$ base decay | Pruned on next idle consolidation cycle | Transient greetings, low-signal status chatter |

---

## 3. Anker PowerConf (`291a:3301` / `A3321`) Physical LED State Machine

Decoded directly from the Anker PowerConf's 191-byte USB HID Report Descriptor (`Report ID 0x02`, Usage Page `0x08` LEDs):

* **Host Permission Setup:** `/etc/udev/rules.d/99-anker-powerconf.rules` grants `GROUP="audio", MODE="0660"` to `idVendor=="291a", idProduct=="3301"` `/dev/hidraw*` and `/sys/class/leds/*::mute/brightness` so GemmaOS drives LEDs from user space without runtime root privileges.
* **3-Byte HID Output Report (`[0x02, led_mask, 0x00]`):**
  * Bit 0 (`0x01`): `Off-Hook` (Active Call LED)
  * Bit 1 (`0x02`): `Mute` (Red LED Ring)
  * Bit 2 (`0x04`): `Ring` (Blinking Call Indicator)
  * Bit 3 (`0x08`): `Hold`
  * Bit 4 (`0x10`): `Microphone`

| Voice Assistant State | PowerConf Ring / Call LEDs | HID `0x02` Mask | Behavior |
| :--- | :--- | :--- | :--- |
| **`LISTENING`** | Solid Blue Ring + Directional Voice Arc (Firmware Auto) + Active Call | `0x01` (`Off-Hook`) | Persistent `parec` keeps blue mic ring & DOA tracking live |
| **`THINKING`** | Blinking Call Indicator + Blue Ring | `0x05` (`Off-Hook \| Ring`) | Pulses while `Steward-E4B` + `Executive-26B-A4B` reason |
| **`SPEAKING`** | Active Call + Mic Ready (Barge-In Armed) | `0x11` (`Off-Hook \| Mic`) | Streams Kokoro `48 kHz`; hardware AEC active for `<50 ms` barge-in |
| **`MUTED / STANDBY`** | **Red LED Ring** | `0x02` (`Mute`) | Visual confirmation that voice loop is paused or muted |
