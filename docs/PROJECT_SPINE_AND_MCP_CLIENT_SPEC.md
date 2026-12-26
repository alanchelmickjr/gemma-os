# Relational Project/Repo Knowledge, Visible AI PM Job Spine & Outbound MCP Client Spec

## 1. Motivation ("PM for the AI")

Individual `OPEN_LOOP` memory nodes capture isolated reminders, but real engineering across multiple repositories (`gemma-os`, `dexter-runtime-candidate`, calibration suites, ML pipelines) requires **relational structure**:

* **Projects & Repositories (`projects`):** First-class awareness of every local codebase, its verified SSD/home path, active branch, `HEAD` commit, test runner command, and standing rules.
* **AI Job Spine & Visible Task Board (`job_tasks` & `job_runs`):** A structured task graph (`BACKLOG` $\rightarrow$ `READY` $\rightarrow$ `IN_PROGRESS` $\rightarrow$ `VERIFYING` $\rightarrow$ `DONE` / `BLOCKED`) tied by foreign key to `project_id`, parent epic/spine `parent_task_id`, causal `memory_nodes`, and `WriteLease` scopes—rendered live in the Steampunk Command Deck so Alan and Gemma share one visible engineering board.
* **Expanded Native Tools & Outbound MCP Client (`McpClientHub`):** GemmaOS already *exposes* an inbound MCP server to frontier agents; adding an **outbound MCP Client** lets Gemma (`26B-A4B`) discover and invoke external MCP servers alongside richer repo/code-intelligence tools.

---

## 2. Relational Schema (SQLite WAL Extension)

```mermaid
erDiagram
    PROJECTS ||--o{ JOB_TASKS : "owns"
    PROJECTS ||--o{ PROJECT_MEMORIES : "grounds"
    JOB_TASKS ||--o{ JOB_TASKS : "parent_task_id"
    JOB_TASKS ||--o{ JOB_RUNS : "executes"
    MEMORY_NODES ||--o{ PROJECT_MEMORIES : "links"
```

### 2.1 `projects` Table
* `project_id` (`TEXT PRIMARY KEY`, e.g. `proj_gemma_os`, `proj_dexter_runtime`)
* `name` (`TEXT NOT NULL`)
* `repo_path` (`TEXT NOT NULL`)
* `default_branch` (`TEXT`), `last_seen_branch` (`TEXT`), `last_head_sha` (`TEXT`)
* `test_command` (`TEXT`, e.g. `python3 -B scripts/run_test.py -- ...`)
* `status` (`'ACTIVE' | 'PAUSED' | 'ARCHIVED'`)
* `summary` (`TEXT`), `updated_at_epoch` (`REAL`)

### 2.2 `job_tasks` Table (The Job Spine)
* `task_id` (`TEXT PRIMARY KEY`, e.g. `TSK-001`)
* `project_id` (`TEXT REFERENCES projects(project_id)`)
* `parent_task_id` (`TEXT REFERENCES job_tasks(task_id)`)
* `title` (`TEXT NOT NULL`)
* `description` (`TEXT`)
* `state` (`'BACKLOG' | 'READY' | 'IN_PROGRESS' | 'VERIFYING' | 'BLOCKED' | 'DONE'`)
* `priority` (`'P0_CRITICAL' | 'P1_HIGH' | 'P2_NORMAL' | 'P3_LOW'`)
* `assignee` (`'GEMMA_26B' | 'STEWARD_E4B' | 'FRONTIER_SUBAGENT' | 'OPERATOR'`)
* `linked_node_id` (`TEXT REFERENCES memory_nodes(node_id)`)
* `acceptance_check` (`TEXT`)
* `created_at_epoch` (`REAL`), `updated_at_epoch` (`REAL`), `completed_at_epoch` (`REAL`)

### 2.3 `job_runs` Table (Execution Audit Spine)
* `run_id` (`TEXT PRIMARY KEY`)
* `task_id` (`TEXT NOT NULL REFERENCES job_tasks(task_id) ON DELETE CASCADE`)
* `actor` (`TEXT NOT NULL`)
* `status` (`'RUNNING' | 'SUCCEEDED' | 'FAILED'`)
* `summary` (`TEXT`), `artifact_or_commit` (`TEXT`)
* `started_at_epoch` (`REAL`), `finished_at_epoch` (`REAL`)

---

## 3. Master Feature & Tooling Backlog (Tracked List)

1. **Visible Steampunk Task Board & Job Spine UI (`SPINE` Tab in Command Deck):**
   * Compact zero-scroll board grouped by Project/Repo + Status pills (`IN_PROGRESS`, `READY`, `VERIFYING`, `BLOCKED`, `DONE`), quick `+ TASK` bar, project filter dropdown, and one-click state transitions.
2. **Automatic Local Repo Indexer (`ProjectRegistry.scan_workspace`):**
   * Auto-discovers git repositories across `/home/robot` and `${GEMMA_OS_STORAGE_ROOT}`, indexing active branches, dirty state, `AGENTS.md` rules, and linking memories per repo.
3. **PM Tools for Gemma & Steward (`task_list`, `task_create`, `task_update`, `project_list`, `project_link_memory`):**
   * Steward automatically proposes/updates `job_tasks` when Alan mentions multi-step project work; Gemma queries active project tasks in her `AttentionFrame` and updates task progress as she verifies steps.
4. **Expanded Code-Intelligence Tools inside `GemmaToolHarness`:**
   * `code_search(pattern, repo_path, glob)` (fast `rg` symbol/regex search inside `bwrap`).
   * `git_inspect(repo_path, action)` (`status`, `log`, `diff`, `branches` without raw shell boilerplate).
5. **Outbound MCP Client Hub (`src/gemma_os/mcp_client.py`):**
   * Connects Gemma (`26B-A4B`) as an **MCP Client** to external stdio/SSE MCP servers declared in `${GEMMA_OS_DATA_DIR}/mcp_client_servers.json` (with SSD `TMPDIR` enforced and secrets resolved solely via `VAULT_REF:*` pointers, never plaintext env files), exposing `mcp_list_tools` and `mcp_call_tool` directly inside Gemma's tool loop!
