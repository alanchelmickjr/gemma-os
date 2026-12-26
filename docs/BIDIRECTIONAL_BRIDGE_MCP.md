# Bidirectional Socket, CLI & MCP Bridge Specification

GemmaOS and Frontier AI agents (Antigravity `agy`, Gemini CLI `gemini`, Claude Code, Codex) operate in **two-way symbiosis**:

1. **Inbound (`Frontier AI -> GemmaOS`):** Stateless frontier sessions connect to GemmaOS via **Model Context Protocol (MCP)** stdio (`gemma-os mcp`) or the **`gemma-os` CLI**, backed by a local `0600` **UNIX Domain Socket** on the verified SSD.
2. **Outbound (`GemmaOS -> Frontier AI`):** GemmaOS invokes frontier agents (`agy --print`, `gemini -p`) strictly through a deterministic **[`SubagentWorkOrder`](MEMORY_GRAPH_SPEC.md#5-subagentworkorder-wire-contract-gemma-os-rightarrow-stateless-frontier-subagent)** harness—forcing read-only `--mode plan` whenever no `WriteLease` is active and gating every returned git diff before acceptance.

---

## 1. Unified Local Topology

```mermaid
flowchart TB
    subgraph Frontier["Stateless Frontier Agents (Antigravity agy / Gemini / Claude / Codex)"]
        AGY["Antigravity (agy) / IDE"]
        Headless["Headless Subagent Process\n(agy --print / gemini -p)"]
    end

    MCP["gemma-os mcp\n(JSON-RPC 2.0 Stdio Adapter)"]
    CLI["gemma-os CLI\n(Operator / Script Wrapper)"]
    Sock[["UNIX Domain Socket (0600 on SSD)\ngemma_os.sock"]]

    subgraph Daemon["GemmaOS Local Authority (SSD + Volta CUDA0)"]
        Graph[("SalienceMemoryGraph\n(SQLite WAL)")]
        Coord["CooperativeCoordinator\n(E4B Steward + 26B-A4B Executive)"]
        Runner["FrontierSubagentRunner\n(SubagentWorkOrderGate)"]
    end

    AGY <-->|"MCP Tools (stdio)"| MCP
    MCP <-->|"NDJSON RPC"| Sock
    CLI <-->|"NDJSON RPC"| Sock
    Sock <--> Graph
    Sock <--> Coord
    Sock <--> Runner
    Runner -->|"Bounded WorkOrder\n(--mode plan by default)"| Headless
    Headless -->|"Diff & Exit Gate"| Runner
```

* **Zero-Daemon Resilient Fallback:** If `gemma-os daemon` is running on `GEMMA_OS_SOCKET_PATH`, both `gemma-os mcp` and the `gemma-os` CLI route through the live socket in `<1 ms`. If the socket daemon is offline, commands transparently open `SalienceMemoryGraph` (SQLite WAL multi-reader safe) and `SingleBusGpuArbiter` (`flock` cross-process safe) directly in-process—so **MCP tools never fail even before the background daemon starts**.

---

## 2. UNIX Domain Socket Protocol (`GEMMA_OS_SOCKET_PATH`)

* **Location:** `${GEMMA_OS_TMP_DIR}/gemma_os.sock` (verified by `StorageBoundaryGate`, file mode `0600`).
* **Framing:** Single-line UTF-8 NDJSON request $\rightarrow$ single-line UTF-8 NDJSON response per connection.
* **Request Envelope:**
  ```json
  {"id": "req_01", "method": "attention_frame", "params": {"query": "audit CUDA build", "scene_summary": "Checking sm_72 flags"}}
  ```
* **Response Envelope:**
  ```json
  {"id": "req_01", "ok": true, "result": {"frame_id": "af_..."}}
  ```

---

## 3. Inbound MCP Server (`gemma-os mcp`)

Implements **MCP JSON-RPC 2.0** over `stdin`/`stdout` (auto-detecting both standard MCP newline-delimited JSON-RPC and `Content-Length` framed headers for compatibility across all MCP hosts).

### Exposed MCP Tools

| Tool Name | Purpose | Gate / Side Effect |
| :--- | :--- | :--- |
| `gemma_status` | Live health check of socket/graph counts, open loops, rules, model endpoints, and SSD/RAM proprioception. | Read-only |
| `gemma_attention_frame` | Runs Steward + proprioceptive recall to publish and return a slot/token-budgeted `AttentionFrame`. | Enforces frame slot & token caps |
| `gemma_recall` | Queries `SalienceMemoryGraph` with coupled decay, proprioceptive state congruence, and 1-hop causal spreading. | Increments recall reinforcement |
| `gemma_store_memory` | Stores an `EPISODE`, `DECISION`, `CORRECTION`, `OPEN_LOOP`, or `CONCEPT` node with optional causal edges. | Clamps unanchored vibes (`Invariant I`) |
| `gemma_supersede_belief` | Cooperatively "changes its mind": inserts new belief, links `SUPERSEDES`, and retires outdated node from active recall. | Preserves full lineage via `explain_lineage` |
| `gemma_close_loop` | Marks an `OPEN_LOOP` resolved and optionally links a `VERIFIED_BY` resolution decision. | Releases $\lambda=0$ open-loop lock |
| `gemma_consolidate` | Triggers an idle consolidation cycle: prunes decayed noise and exports high-salience corrections to LoRA SFT JSONL. | `StorageBoundaryGate` verified |
| `gemma_consult_architect` | Sends a code/ML architectural question through `Steward (E4B)` $\rightarrow$ `AttentionFrame` $\rightarrow$ `Executive (26B-A4B)`. | Arbitrated via `SingleBusGpuArbiter` |

### Antigravity (`agy`) Registration
* **Global:** `~/.gemini/config/mcp_config.json`
* **Workspace Plugin:** `.agents/plugins/gemma-os/mcp_config.json`

---

## 4. Outbound Frontier Subagent Harness (`GemmaOS -> agy / gemini`)

When GemmaOS invokes Antigravity (`AGY_CLI_BIN`) or Gemini CLI (`GEMINI_CLI_BIN`) as a coding/comprehension subagent or design harness:

1. **Contract Validation (`Invariant II`):** `SubagentWorkOrderGate.validate_outbound_order` rejects missing IDs, empty objectives, protected branches (`main`/`master`), or unbounded write leases.
2. **Physical Read-Only Flag Enforcement:**
   * When `write_lease.granted == False` (the default `ARCHITECT_READ_ONLY_DEFAULT=true` mode for design review, code comprehension, and graph auditing):
     * `agy`: invoked with `--print --mode plan --output-format json --log-file <SSD_LOG>`
     * `gemini`: invoked with `--approval-mode plan -p <STRUCTURED_WORK_ORDER_PROMPT>`
   * When `write_lease.granted == True` (explicitly scoped file write lease on a feature branch):
     * `agy`: invoked with `--print --mode accept-edits --output-format json --log-file <SSD_LOG>`
     * `gemini`: invoked with `--approval-mode auto_edit -p <STRUCTURED_WORK_ORDER_PROMPT>`
3. **SSD Environment Isolation:** Subprocess `TMPDIR` is pinned to `GEMMA_OS_TMP_DIR` on the verified SSD.
4. **Post-Run Diff & Branch Audit:** Before returning success, `FrontierSubagentRunner` diffs `git status --porcelain` & active branch against pre-run state through `SubagentWorkOrderGate.verify_returned_changes`, runs any `required_commands`, and records the causal episode in `SalienceMemoryGraph`.
