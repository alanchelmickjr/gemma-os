# Continuous Temporal Stream, Free-RAM Context Cache & Asynchronous Steward Culling

## 1. Philosophy: Full-Time Context (No "ChatGPT Sessions" or Compaction Cliffs)

Conventional LLM chat wrappers treat conversations as disposable, isolated threads that accumulate raw text until hitting a sudden **"compaction trigger"**, stalling the user while lossily flattening context—and wiping UI history on browser refresh.

On a **64 GB NVIDIA Jetson AGX Xavier** (`~25–27 GiB` used by Dual Gemma 4 models, leaving **`>34 GiB` of free unified LPDDR4x RAM**), GemmaOS treats interaction as **one continuous, time-aware life stream**:

1. **Zero Session Separation (`temporal_dialogue_stream`):** Every turn across Dashboard Text, CLI `chat`, and Anker PowerConf `voice` appends immediately to a persistent SQLite WAL stream with wall-clock epoch, channel, prompt/completion token counts, latency (`ms` and `tok/s`), recall hits, and Bubblewrap tool counts. Browser refreshes hydrate seamlessly from `GET /api/chat/history`.
2. **Real-Time Per-Turn Micro-Culling (No Compaction Cliff):** Instead of waiting for a 32K token cliff, **Steward (`Gemma-4-E4B-it` `:8091`)** digests each completed `(Operator, GemmaOS)` exchange asynchronously right after Executive replies—extracting commitments (`OPEN_LOOP`), architectural `DECISION`s, `CORRECTION`s, and `CONCEPT`s into `SalienceMemoryGraph` and promoting high-value turns into the resident RAM bank while low-salience chatter naturally rolls out of the immediate verbatim tail.
3. **Dynamic Free-RAM Context Allocation (`FreeRamContextManager`):** Continuously samples `/proc/meminfo` (`MemAvailable`), reserves a safe OS/CUDA floor (`FREE_RAM_RESERVE_MIB`), and uses surplus free unified RAM to maintain both a zero-disk **In-RAM High-Value Episode Bank** and a dynamically scaled **Prompt Token Budget** (recent verbatim stream + RAM-pinned high-value episodes + temporal scene telemetry).
4. **Explicit Temporal Scene Awareness:** Every `AttentionFrame` and prompt carries current local wall-clock time, day-of-week, elapsed delta since the operator's previous turn (`"just now"`, `"14m 22s ago"`, `"yesterday"`), and per-turn timestamps so Gemma reasons over real time.

---

## 2. Dynamic Free-RAM Budget Model

Let $M_{\text{avail}}$ be live `MemAvailable` (MiB) from `/proc/meminfo` and $M_{\text{reserve}}$ be `FREE_RAM_RESERVE_MIB` (default `8192 MiB` = `8 GiB` safety headroom):

$$M_{\text{surplus}} = \max(0,\; M_{\text{avail}} - M_{\text{reserve}})$$

* **Resident In-RAM High-Value Bank (`HotRamEpisodeBank`):** Retains full verbatim high-salience turns (`pinned_high_value=1`, corrections, commitments, decisions, and sandbox/network findings) in resident memory up to `min(RAM_CONTEXT_CACHE_MAX_MIB, 0.05 * M_surplus)`. Lookup latency is `<0.05 ms` with zero disk I/O.
* **Dynamic Prompt Context Budget (`B_prompt` tokens):** Scales smoothly between `RAM_CONTEXT_MIN_PROMPT_TOKENS` (`2048`) and `RAM_CONTEXT_MAX_PROMPT_TOKENS` (`20480`, well inside `EXECUTIVE_CTX_TOKENS=32768`):
  * **60% Verbatim Temporal Tail:** Most recent chronological turns with timestamps and channel tags.
  * **40% High-Value RAM-Pinned Episodes:** Highest-salience older episodes outside the immediate verbatim tail, scored by salience + lexical overlap with the current query.

---

## 3. Two-Phase Non-Blocking Steward Pipeline

1. **Pre-Turn (`PHASE_PRE_FRAME`, `<3 ms`):**
   * Evaluates expanded deterministic anchors (natural-language commitments such as *"I need to..."*, *"I will ... tomorrow"*, *"remind me"*, *"remember that"*; corrections; rule touches; faults), queries `SalienceMemoryGraph.recall()`, and assembles `FreeRamContextManager` temporal context without blocking Executive startup on a multi-second HTTP call.
2. **Post-Turn (`PHASE_STEWARD_DIGEST`, Asynchronous Background Worker):**
   * Immediately after Executive finishes generating and releases `SingleBusGpuArbiter`, the background Steward worker acquires `PHASE_STEWARD_DIGEST` (with `STEWARD_DIGEST_TIMEOUT_SECONDS=15`) and sends the completed exchange + active open loops to `Steward-E4B (:8091)`.
   * Steward culls noise (`should_store: false`), ingests durable commitments/facts/decisions (`OPEN_LOOP`, `DECISION`, `CORRECTION`, `CONCEPT`), marks `pin_high_value: true` turns in `temporal_dialogue_stream` + `HotRamEpisodeBank`, and closes resolved `OPEN_LOOP` IDs when the operator confirms completion.

---

## 4. Command Deck UX: Mechanical Odometer, Per-Reply Telemetry & Offscreen Auto-Fold

* **Per-Reply Token & Speed Stamp:** Every Gemma reply displays timestamp, relative age, `completion_tokens`, wall time (`s`), throughput (`tok/s`), `REC` hits, and `BWRAP` tool count.
* **Mechanical Rolling-Drum Retrievals Odometer:** Because cumulative retrievals are a monotonically increasing counter rather than a percentage gauge, the 6th binnacle slot renders a 6-digit brass/obsidian rolling-drum odometer alongside `FRAMES` and `RAM CTX` readouts.
* **Offscreen 5-Line Reply Folding:** As Gemma replies scroll above the `#chatLog` viewport (observed via `IntersectionObserver`), long replies automatically fold into **Header + 5 preview lines** with a one-click `[▸ EXPAND]` / `[▾ FOLD]` latch, keeping temporal context scannable without visual clutter.
