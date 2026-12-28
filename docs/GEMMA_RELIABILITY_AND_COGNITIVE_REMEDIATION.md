# Gemma-Prime Reliability, Grounding & Cognitive Architecture Remediation Notes

**Recorded:** `2026-12-27 PST`  
**Platform:** NVIDIA Jetson AGX Xavier (64 GB Unified RAM, Volta `sm_72`) — `GemmaOS` (`main`)  
**Sources:** Live operational trace (`Turns #160–#222`), `codex` (`G01–G25` & memory audit), `claude` / `claude_code_reviewer` (`w7:p7` & `w7:p8` read-only architectural audits), and `agy` verification against live SQLite + Gmail ground truth.

---

## 1. Executive Summary: Why Gemma-Prime Still Needs Work

While Gemma-Prime's hardware substrate (26B-A4B Executive + E4B Steward, PowerConf duplex voice, Bubblewrap SSD sandbox, dynamic Herdr multi-agent bridge, and `gemma-pulse` Rust timer) is operational, **five cognitive & orchestration reliability flaws** currently prevent Gemma-Prime from acting as a zero-babysitting autonomous PM/Controller for Alan:

1. **Ungrounded Confabulation Echo Chamber:** Inventing unverified facts (e.g., *"Cyberwave Track 2: Agentic Workflow"*) and writing them into Spine tasks/memories, which then re-inject into every future prompt as trusted `ACTIVE_SPINE_FOCUS`.
2. **Hollow & Incomplete Spine Planning:** Dropping critical downstream deliverables (Codex `#25` & `#26`), inverting dependencies (`TSK-014` before `TSK-015`), omitting `G01–G03` schema foundations, and inserting SQLite tasks with `description = null` and `acceptance_check = null` while leaving the real spec in ephemeral chat text.
3. **"Memory Rich, Context Poor" Admission & Salience Drift:** Reinforcing recalled memories *before* prompt truncation, letting high-salience emotional/argument episodes crowd out task-specific technical facts, and using only ~5k tokens of history out of the 32k context / 64 GB RAM budget.
4. **Passive "Standing By" Stalls & Branch-Rule Friction:** Looping *"I am standing by monitoring red_phone"* across 7 turns instead of taking concrete PM actions, misinterpreting `ARCHITECT_READ_ONLY` vs. `work_order_assign`, and defaulting work orders to `feat/agy-work-order` in conflict with Alan's single-branch `main` rule.
5. **Lack of Executed Verification Gates (`G04 / G14 / G15 / G16`):** Allowing `create_task`, `update_task`, and `review_work_order` to mark tasks `DONE` without atomic lease/attempt ownership (`task_attempts`) or independent test-command exit-0 evidence.

---

## 2. Detailed Root-Cause Breakdown & Code Remediation Map

### Failure Mode A — Self-Reinforcing Hallucination Echo Chamber
* **Observed Incident:** Before `codex` retrieved the verbatim Cyberwave Gmail threads, Gemma-Prime synthesized a fabricated competition category (*"Cyberwave Track 2: Agentic Workflow"*) by conflating generic hackathon patterns / doc concepts, then persisted `TSK-013: Integrate CyberWave Track 2 (Agentic Workflow) requirements into GemmaOS roadmap`. Even after `codex` ingested Rishabh's Dec 27 email (`cohort3-final-sim`, Simulation Track), `TSK-013` remained `READY` in `job_tasks` and kept feeding `"Track 2 (Agentic Workflow)"` back into Gemma's attention frame.
* **Code Root Cause:**
  * `ProjectJobSpine.create_task()` (`src/gemma_os/project_spine.py:329`) and `SalienceMemoryGraph.ingest_node()` (`src/gemma_os/memory_graph.py`) do not distinguish **verified primary-source facts** (`evidence_ref` pointing to an email digest, file SHA, URL fetch, or commit) from **unverified hypotheses/drafts**.
  * `CooperativeCoordinator.curate_pre_turn_frame()` (`src/gemma_os/coordinator.py`) injects active Spine task titles verbatim as authoritative context.
* **Required Fix:**
  1. Add provenance tagging (`source_ref` / `verified: bool`) to Spine tasks and `DECISION`/`CONCEPT` nodes.
  2. Enforce standing rule `R-GROUNDED-SPINE-NO-HALLUCINATION`: Gemma-Prime MUST NOT invent external contest rules, APIs, or tab names; external requirements must cite a retrieved email/doc/file, and contradicted Spine tasks must be immediately superseded or retitled.

### Failure Mode B — Hollow Spine Tasks, Dropped Deliverables & Inverted Dependencies
* **Observed Incident:** Given Codex's 26-task backlog and `G01–G25` dependency graph (`RP-1798426286-022` / `RP-1798426385-023`), Gemma-Prime:
  * Created `TSK-013..TSK-017` in SQLite with `description: null`, `acceptance_check: null`, and `assignee: GEMMA_26B` (never creating actionable `AGY_INBOX.md` work orders).
  * Left `TSK-018` (*SSD-backed persistence / `G02`*) out of SQLite entirely despite `TSK-014` and `TSK-016` depending on `AttemptID`s from `G02`.
  * Ordered `TSK-014` (*Unified Terminal State Gate*) ahead of `TSK-015` (*Atomic Task Leasing*).
  * **Dropped Codex `#25` (Cyberwave simulation demo) and `#26` (Submission package + one-shot post-submit code freeze)** — meaning 100% completion of her Spine would have missed the Dec 31 10:29 AM PST contest deadline.
* **Code Root Cause:**
  * `create_task()` allows `READY` engineering tasks without `description`, `acceptance_check`, or `depends_on` prerequisites (`G03`).
  * No single terminal `DONE` validator exists across `create_task(state="DONE")`, `update_task(state="DONE")`, and `review_work_order(decision="APPROVE")`.
* **Required Fix (`G01–G06`, `G10`, `G13–G16`):**
  1. Add `task_attempts` table (`attempt_id`, `task_id`, `lease_owner`, `lease_token`, `lease_expires_epoch`, `artifact_sha`, `test_cmd`, `test_exit_code`, `test_output_digest`) and `depends_on_json` on `job_tasks`.
  2. Reject `READY` transitions on coding tasks lacking `description` or `acceptance_check`; block claims when `depends_on` prerequisites are not `DONE`.
  3. Route **every** transition to `DONE` through a single `verify_and_complete_task()` gate requiring active lease ownership + executed `acceptance_check` (`exit_code == 0`) or explicit operator override (`actor == "ALAN"`).

### Failure Mode C — "Memory Rich, Context Poor" (Salience vs. Semantic Conflict)
* **Observed Incident (Verified independently by `claude_code_reviewer` and `codex` against `b8ec3a9`):**
  * Gemma-Prime runs with `-c 32768` on a 64 GB Jetson with ~17 GiB free unified RAM, yet `ram_context.py` admits only ~2,400 verbatim tokens + ~1,400 pinned tokens (~5k total) and `coordinator.py` admits only 6 memory summaries on `TEXT` (2 on `VOICE`).
  * **Pre-truncation reinforcement bug:** `recall()` increments `recall_count` / exposure reinforcement *before* channel packing truncates or drops excess memories — artificially inflating salience on memories the 26B model never actually saw.
  * **Lexical-hash & salience dominance:** 256-D lexical hashing + high-salience floors (`OPERATIONAL_HIGH >= 0.85`, `CRITICAL_LOCKED = 1.0`) allow emotionally salient past corrections or unrelated active tasks to outrank semantically critical details for the *current* task.
  * **Mutating auditor bug:** `audit_attention_fidelity(query=...)` can trigger live frame persistence/reinforcement during what should be a read-only diagnostic probe.
* **Required Fix:**
  1. Make `audit_attention_fidelity` strictly non-mutating (`read_only=True`, zero DB writes/reinforcement).
  2. Move recall reinforcement **after** final prompt assembly so only memories actually packed into the 26B prompt receive exposure credit; track usefulness separately from mere selection.
  3. Partition/weight recall by the **currently active Spine `task_id` / goal** (`G07` frozen per-task context snapshot) and deduplicate across `ACTIVE_RULES`, `OPEN_COMMITMENT_LOOPS`, `RECALLED_MEMORIES`, and `PINNED_TURNS`.
  4. Replace 256-D lexical hash vectors with RAM-resident neural embeddings + adjacency cache (leveraging idle Jetson unified RAM while keeping >8 GiB reserve).

### Failure Mode D — Passive Waiting Loops, Routing Guessing & Single-Branch (`main`) Friction
* **Observed Incident:**
  * Across Turns `#211–#217`, Gemma-Prime repeated *"I am standing by and monitoring the red_phone"* 7 times instead of moving parallel Spine prep forward.
  * Before `3f4cf71`, she guessed Herdr tab names (`claude` vs `claude_2`) when encountering a permission block.
  * Legacy `WO-005` / `WO-006` required `git_branch_required="feat/agy-work-order"`, causing `SubagentWorkOrderGate` to reject valid `main`-branch commits (`[GATE BLOCKED: Subagent returned changes on branch 'main', expected 'feat/agy-work-order']`) even though Alan's standing rule mandates **single branch `main` only — no stray branches or PRs**.
* **Required Fix:**
  1. Change `project_spine.py` / `SubagentWorkOrderGate` default `git_branch_required` to `"main"` (enforcing `allowed_paths`, `forbidden_paths`, clean diff scope, and `acceptance_check` pass on `main`), and close stale `WO-006`.
  2. Inject the live permitted tab list from `data/herdr_agents.json` (`allowed_tab_labels`) directly into Gemma's tool/proprioception summary so she never guesses or touches private reviewer tabs (`claude_code_reviewer`).
  3. Persist outbound Red-Phone spool entries in SQLite (`G12/G18`) so restarts never drop queued agent obligations.

### Failure Mode E — Volta `sm_72` Gemma-4 `iswa` `q8_0` KV-Cache Invariant (Fixed in `b8ec3a9`)
* **Root Cause & Permanent Guardrail:** `--cache-reuse` non-prefix RoPE chunk shifting corrupts Gemma 4's interleaved Sliding Window Attention (`llama_kv_cache_iswa`) `q8_0` KV cache on Volta `sm_72` after mid-generation task cancellation (`neutralize neutralize...`). Keep `--cache-reuse` permanently disabled (prefix-only LCP cache reuse is safe and fast), honor `max_tokens=1` on boot prewarm, and keep `cache_prompt=False` on Lane-P2 background evaluations.

---

## 3. Execution Order for Fixing Gemma-Prime Alongside Cyberwave Delivery

1. **Spine Foundation & `main`-Branch Gate Alignment (`TSK-014` + `TSK-015` merged):** `task_attempts` + `depends_on` + atomic leases + unified `DONE` gate with executed `acceptance_check` + `main`-branch default + retire stale `WO-006`.
2. **Read-Only Audit + Post-Packing Reinforcement & Task-Scoped Admission (`TSK-017` Phase 1):** Fix pre-truncation reinforcement inflation, non-mutating `audit_attention_fidelity`, cross-tier deduplication, and task-scoped recall weighting.
3. **Durable SQLite Red-Phone Spool & Per-Task Context Snapshot (`TSK-016`):** Crash-safe dispatch spool on SSD + frozen work-order context packets.
4. **Cyberwave Physical AI Integration & Frozen One-Shot Submission (`Codex #25 & #26`):** Connect GemmaOS to Cyberwave Digital Twin / Simulation + Unitree workflow, verify end-to-end, capture `<3m` video, and freeze submitted release tag/repo.
