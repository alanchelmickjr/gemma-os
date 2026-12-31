# Coding work and epics in GemmaOS

## Start from the board

1. Open **Spine & PM**, select an active project and open **Task details and acceptance**.
2. Choose **Epic for Gemma** for the parent. Give it a description and an acceptance command. Add **Coding task for AGY** children with the parent ID, any prerequisite IDs, and a command that checks each change. A plain manual task belongs to the operator.
3. Enter a decision for Codex when the requirements need judgment. Agent-created coding tasks and critical coding tasks request a decision by default. Codex also reviews each submitted revision.
4. Check the Pulse switchboard before arming it. The same switch controls mail and other recurring jobs. While disarmed, the board and explicit manual actions remain available. Check the project, branch, scope and workloads before enabling dispatch.

The steward checks the title and requirements against operator text or tracked repository content. Commands must be backed by the source or the registered project test command. Saving the complete brief in the dashboard is an explicit operator confirmation. Unsupported proposals stay in backlog. Older rows without evidence remain visible and ineligible for automatic dispatch. Check for existing work before confirming any legacy brief.

Use `gemma_steward_research` with a quote and project ID to search the README and up to 32 tracked documentation files. A named source can be `repo:docs/plan.md`, `turn:123` or the `doc:` reference from a successful HTTPS GET. Web excerpts support attributed memory only. A matching quote proves what the source says. Verify the underlying claim before relying on it. A changed source needs a fresh check.

## Dispatch and verification

Pulse handles one eligible action per idle tick, preferring submitted work. A pending question reserves its reviewer while independent work can continue. Each repository has at most one open work order. A task stays ready until a worker claims it.

* AGY reads its private JSON brief, claims with `gemma_work_order_claim` using `work_order_id` and `claim_key`, and keeps the returned lease token private. For manual delivery choose **Queue**, then **Brief** and give the instruction to AGY. The local CLI equivalent is `gemma-os claim WO-001 --brief /path/to/brief.json`. Use the real order ID and path.
* AGY works within the listed paths on local `main`, tests on the SSD and commits locally. It can renew using `gemma_task_renew_lease`. Use `gemma_work_order_submit` with the order ID, claim token as `lease_token`, attempt ID, summary and commit SHA. Gemma derives the changed paths from Git and checks the repository is clean. The scheduler never pushes.
* Codex and Claude each receive a separate read-only request. Each verdict must refer to the current call and full commit SHA. A reviewer can request changes or hold for evidence. On revision, both reviewers must evaluate the new commit. Findings about a prior revision are advice for the builder.
* **Verify** runs the same gate as Pulse. It requires two approvals for the submitted attempt and a passing command in a private, network-isolated Bubblewrap checkout of that commit. The sandbox uses system Python and SSD scratch. Run hardware-specific tests separately in the installed runtime. No worker or dashboard shortcut can mark a coding order done.
* A passing check releases dependents waiting on that prerequisite. Manual holds remain. Gemma verifies an epic after every child has a verified attempt and the parent check passes. Historical done labels alone cannot certify an epic.

## Recovery

The project database records requests, replies, lease attempts, revisions and verification output. The Red Phone queue uses `red_phone_dispatch.sqlite3` under the SSD data directory. Startup restores queued calls and watchers. A lost delivery receipt requires reconciliation. A late, matching verdict can still resolve a pending review.

* Check the terminal and Git before using **Retry**. It invalidates the prior request. Use it after a hold, lost pane or missing answer only when the previous request has stopped.
* Stop a running worker before **Cancel**. Cancellation invalidates its claim and holds the task for editing. Existing commits and audit records remain. Review any unexpected changes to main before issuing another order.
* **Hold** and **Resume** control scheduling. Three unsuccessful coding attempts put the task on hold. Revoking or expiring a lease fences stale submissions. Reopening a prerequisite rechecks dependent work.
* The worker key limits claims to the holder of the brief. The local service, operator account and files on that account are trusted. Terminal messages depend on the configured Herdr panes and their permissions. Keep the AGY, Codex and Claude tabs separate.

The manual inbox remains in `data/work_orders/AGY_INBOX.md`. The dashboard shows the source, outstanding decision and current agent responses. The work-order audit log is in `logs/work_orders.log`.
