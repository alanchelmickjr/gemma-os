# Gemma-Prime -> Antigravity (`herdr`) Manual-Read Work-Order & Supervision Architecture

**Workflow Goal:** Gemma-Prime (`26B-A4B`) acts as **AI Project Manager, Co-Architect, and Code Supervisor**—never writing production repository code directly, and never spawning hidden headless background coding agents without logs. Instead, Gemma-Prime queues bounded **Work Orders** into a transparent **Manual-Read Inbox** on the SSD (`data/work_orders/AGY_INBOX.md` + SQLite `work_orders`), which the active **Antigravity (`agy`) agent in Alan's `herdr` terminal window** reads, claims, executes transparently, and submits back to Gemma-Prime for deterministic diff & test supervision.

---

## 1. Honest Task State Invariant (Zero Ghost `IN_PROGRESS` Tasks)

1. **`READY` (Unclaimed / Queued in `AGY_INBOX.md`):**
   - When Gemma-Prime (or Alan) creates or assigns a coding task to `AGY@HERDR` (`FRONTIER_SUBAGENT`), the task stays **`READY`** (`work_order.status = 'QUEUED'`) until an actual worker claims it.
   - Tasks are **never** seeded or placed in `IN_PROGRESS` without a live claiming actor and an active `job_runs` audit trail.
2. **`IN_PROGRESS` (Explicitly Claimed by Named Worker):**
   - Entered **only** when `work_order_claim` (or manual operator `START`) records the concrete `claimed_by` actor/session (e.g., `AGY@HERDR`) into `work_orders`, `job_runs`, and `logs/work_orders.log`.
3. **`VERIFYING` (Submitted by `AGY@HERDR` for Gemma-Prime Supervision):**
   - Entered when `work_order_submit` posts the commit SHA, changed file list, and test verification summary.
   - Appears automatically in Gemma-Prime's pre-turn `AttentionFrame` (`pending_supervision`) so she knows work is waiting for her review.
4. **`DONE` (Supervised & Signed Off by Gemma-Prime or Operator):**
   - Gemma-Prime invokes `work_order_review`, which deterministically checks the repository's git branch and changed files against `SubagentWorkOrderGate` (`allowed_paths` / `forbidden_paths`) alongside her `git_inspect` / `repo_read` code review, logging her verdict into `logs/work_orders.log` and marking the task `DONE` (or returning `CHANGES_REQUESTED` -> `READY`).

---

## 2. Manual-Read File & SQLite Protocol

- **Human & Agent Manual-Read Queue:** `${GEMMA_OS_DATA_DIR}/work_orders/AGY_INBOX.md` (symlink-accessible at `/home/robot/gemma-os/data/work_orders/AGY_INBOX.md`) + individual JSON envelopes `${GEMMA_OS_DATA_DIR}/work_orders/WO-XXX.json`.
- **Live Audit Stream:** `${GEMMA_OS_LOG_DIR}/work_orders.log` — surfaced in the Dashboard's **Live Chrono-Logs** under the dedicated **`SPINE`** tab (`ALL | ORCH | SPINE | VOICE | BWRAP | E4B | 26B`) AND summarized inline on every `SPINE & PM` task card (`latest_run` + `work_order` badge).
- **Bidirectional Tools:**
  - **Gemma-Prime (`GemmaToolHarness`):**
    - `work_order_assign`: Creates/links a Job Spine task and writes a scoped Work Order for `AGY@HERDR` into `AGY_INBOX.md`.
    - `work_order_review`: Supervises a `SUBMITTED` (`VERIFYING`) Work Order against git branch/path gates and records `APPROVE` (`DONE`) or `REQUEST_CHANGES` (`READY`).
  - **Antigravity in `herdr` (`gemma-os` MCP Server & `gemma-os` CLI / Python):**
    - Manual read of `/home/robot/gemma-os/data/work_orders/AGY_INBOX.md` or MCP `gemma_work_order_inbox`
    - MCP `gemma_work_order_claim` (`READY` -> `IN_PROGRESS` with visible `AGY@HERDR` ownership & logs)
    - MCP `gemma_work_order_submit` (`IN_PROGRESS` -> `VERIFYING` with commit SHA, changed files & test summary)
