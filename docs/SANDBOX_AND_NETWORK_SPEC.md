# GemmaOS Bubblewrap (`bwrap`) Sandbox, Repository & LAN/Internet Harness

## 1. Objective & Design Principles

To act as a true 24/7 co-architect on the **64 GB NVIDIA Jetson AGX Xavier**, Gemma (`Gemma-4-26B-A4B-it` Executive) needs hands-on computer access—running commands, inspecting and testing repositories, talking to devices and services on the **LAN** (`eth0` / `tailscale0` / `localhost`), and fetching or searching the **Internet**—without ever endangering host credentials, system eMMC wear, or unleased repository files.

Following GemmaOS's core rule (*"Enforce at the gate, don't ask at the door"*), isolation is enforced by the Linux kernel VFS and namespace layer via **Bubblewrap (`bwrap`)** rather than prompt-level promises.

---

## 2. Kernel Namespace & SSD-Only Filesystem Layout (`GemmaBubblewrapSandbox`)

Every command executed by Gemma runs inside an ephemeral `bwrap` container (`--unshare-pid --unshare-ipc --unshare-uts --die-with-parent --hostname gemma-sandbox`) with the following deterministic mount table:

| Host Source | Sandbox Mount | Mode | Purpose & Invariant |
| :--- | :--- | :--- | :--- |
| `/usr` (+ `/bin`, `/sbin`, `/lib`, `/lib64` symlinks) | `/usr`, `/bin`, `/sbin`, `/lib`, `/lib64` | `--ro-bind` | Read-only OS userland, `git`, `python3`, `curl`, `ip`, `rg`. |
| `realpath(/etc/resolv.conf)`, `/etc/hosts`, `/etc/nsswitch.conf`, `/etc/ssl`, `/etc/ca-certificates`, `/etc/alternatives` | `/etc/...` | `--ro-bind` | Full DNS resolution and TLS/HTTPS root CA verification inside `--share-net`. |
| `${GEMMA_OS_TMP_DIR}/gemma_sandbox_tmp` | `/tmp` and `/var/tmp` | `--bind` (RW) | **Transparent SSD Redirect:** Even if a tool inside the sandbox hardcodes `/tmp`, every byte lands on the verified SSD, never system eMMC (`/`). |
| `${GEMMA_OS_DATA_DIR}/gemma_sandbox_home` | `/workspace` (`$HOME`) | `--bind` (RW) | Gemma's persistent personal SSD home & scratch workspace. |
| `${GEMMA_OS_STORAGE_ROOT}` | `${GEMMA_OS_STORAGE_ROOT}` | `--ro-bind` | Read-only access to SSD repos, `miniforge3` toolchains, and datasets. |
| `/home/robot/<non-dot-entry>` | `/home/robot/<non-dot-entry>` | `--ro-bind` | Read-only access to operator repos & docs (`dexter-*`, `gemma-os`, `AGENTS.md`) while **omitting all dotfiles** (`~/.ssh`, `~/.gnupg`, `~/.claude*`, `~/.gemini`, `~/.config`, `~/.bash_history`). |
| `/dev/null` | `${GEMMA_OS_DATA_DIR}/vault.aes256gcm` & `.vault.key` | `--ro-bind` | **Kernel Vault Masking:** Reading the AES-256-GCM vault or master key inside `bwrap` fails at the kernel boundary (`EACCES` / 0-byte `/dev/null`), guaranteeing zero vault exposure. |
| `WriteLease.allowed_paths` *(optional)* | Matching repo subpaths | `--bind` (RW) | Validated by `ArchitectReadOnlyGate`; upgrades **only** explicitly leased paths to read-write. |

---

## 3. LAN & Internet Access (`--share-net` + `SandboxNetworkClient`)

1. **Full LAN + Internet Namespace (`--share-net`):**
   * Preserves host network interfaces (`lo`, Gigabit LAN `eth0`, Tailscale `tailscale0`, and WAN gateway) when `SANDBOX_NET_ENABLED=true`.
   * Allows Gemma to inspect LAN endpoints, query local robot/telemetry HTTP APIs, run `curl`/`python3` network diagnostics, and pull public documentation.
2. **Structured HTTP/LAN Fetch (`net_fetch`):**
   * Supports `GET` and `POST` across both **LAN** (`http://192.168.*`, `http://10.*`, `http://100.*`, `http://127.0.0.1:*`) and **Internet** (`https://...`).
   * Automatically converts HTML documents to clean, token-efficient readable text (stripping `<script>`, `<style>`, and noisy markup), preserves JSON/plain-text payloads verbatim, runs `scrub_potential_secrets`, and caps output to `SANDBOX_MAX_OUTPUT_CHARS`.
3. **Zero-Key Live Web Search (`web_search`):**
   * Queries DuckDuckGo Lite (`POST https://lite.duckduckgo.com/lite/`) for live web titles, URLs, and snippets, with automatic fallback to the Wikipedia JSON Search API if rate-limited.

---

## 4. Bounded Executive Agentic Tool Loop (`CooperativeCoordinator`)

During `run_executive_turn` (serving `gemma-os chat`, `gemma-os ask`, full-duplex Anker PowerConf `voice`, MCP `gemma_consult_architect`, and the Steampunk Dashboard `/api/chat`):

1. When `enable_sandbox_tools` is enabled (`SANDBOX_TOOLS_ENABLED=true`), Executive `Gemma-4-26B-A4B-it` is equipped with four tools:
   * `sandbox_exec(command, cwd)` — Execute bash/git/python/LAN commands inside `GemmaBubblewrapSandbox`.
   * `repo_read(path, start_line, end_line)` — Read files or list directories safely (rejecting dotfiles and vault paths).
   * `net_fetch(url, method)` — Fetch any LAN or Internet HTTP/HTTPS endpoint.
   * `web_search(query, max_results)` — Search the live Internet.
2. **Protocol & Bus Discipline:**
   * Gemma emits `<tool_call>{"tool": "...", "args": {...}}</tool_call>` when she needs live evidence from the computer, repos, LAN, or web.
   * `SingleBusGpuArbiter` holds `PHASE_EXECUTIVE` **only** during each `llama-server` forward pass and **releases the GPU bus lock while `bwrap` or network I/O runs**, keeping telemetry and Steward responsive.
   * Bounded to at most `SANDBOX_MAX_TOOL_STEPS` iterations (default `5`), after which Gemma synthesizes her final grounded answer.
3. **Full Auditability:**
   * Every sandbox command, exit code, duration, and LAN/Internet URL is logged with secret scrubbing to `${GEMMA_OS_LOG_DIR}/sandbox.log` (`[SANDBOX]`) and streamed live into the Steampunk Dashboard's **Chrono-Logs (`SANDBOX` / `ALL`)** tab alongside a **`SANDBOX: ON/OFF`** bridge toggle.

---

## 5. Configuration Surface (`.env.example` / `GemmaOSConfig`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BWRAP_BIN` | `/usr/bin/bwrap` | Path to Linux Bubblewrap binary. |
| `SANDBOX_HOME_DIR` | `${GEMMA_OS_DATA_DIR}/gemma_sandbox_home` | Gemma's persistent SSD `/workspace` (`$HOME`). |
| `SANDBOX_TMP_DIR` | `${GEMMA_OS_TMP_DIR}/gemma_sandbox_tmp` | SSD backing directory mounted at `/tmp` & `/var/tmp` inside `bwrap`. |
| `SANDBOX_TOOLS_ENABLED` | `true` | Enables Gemma's autonomous tool loop during Executive turns. |
| `SANDBOX_NET_ENABLED` | `true` | Enables `--share-net` (LAN + Internet) inside `bwrap` and network tools. |
| `SANDBOX_CMD_TIMEOUT_SECONDS` | `25` | Per-command execution timeout inside `bwrap`. |
| `SANDBOX_NET_TIMEOUT_SECONDS` | `12` | Per-request timeout for `net_fetch` / `web_search`. |
| `SANDBOX_MAX_OUTPUT_CHARS` | `8000` | Maximum scrubbed tool output characters injected back into context. |
| `SANDBOX_MAX_TOOL_STEPS` | `5` | Maximum tool-call steps per Executive turn. |
