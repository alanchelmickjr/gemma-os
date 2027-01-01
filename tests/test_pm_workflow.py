"""Exercise the real board, scheduler, repository, sandbox and SQLite through a fake terminal."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from gemma_os.gates import GateViolationError
from gemma_os.sandbox import HerdrOrchestrationBridge
from gemma_os.socket_bridge import GemmaOSService
from test_project_spine_and_mcp_client import SpineFixture


class Terminal(HerdrOrchestrationBridge):
    def __init__(self, cfg):
        super().__init__(cfg, host_home_dir=cfg.tmp_dir)
        self.extra_agents = [
            dict(agent="claude", pane_id="review", terminal_id="terminal-review",
                 tab_label="claude_code_reviewer", agent_status="idle", permitted_for_gemma=True)]
        self.wires = []
        self.answer = ""
        self.status = "idle"
        self.code = 0

    def get_status(self):
        return dict(available=True, tab_discovery_ok=True, agents=[
            dict(agent=name, pane_id=name, tab_label=name, permitted_for_gemma=True,
                 agent_status=self.status) for name in ("agy", "codex", "claude")
        ] + getattr(self, "extra_agents", []))

    def _run_herdr(self, command, **kwargs):
        self.wires.append(command)
        self.answer = ""
        return self.code, "", ""

    def read_output(self, *args, **kwargs):
        return dict(output=self.wires[-1][-1] + "\n" + self.answer)

    def packet(self):
        return json.loads(Path(self.wires[-1][-1].split(" Read ")[1].split(" and follow")[0]).read_text())

    def respond(self, verdict="APPROVE", revision=None):
        brief = self.packet()
        self.answer = f"PM_RESULT {brief['call_id']} {revision or brief['revision']} {verdict} fixture evidence"


class ProjectWorkflowTest(SpineFixture):
    def setUp(self):
        super().setUp()
        self.repo = Path(self.test_root) / "fixture"
        self.repo.mkdir()
        (self.repo / "src").mkdir()
        self.git("init", "-q")
        self.git("symbolic-ref", "HEAD", "refs/heads/main")
        self.commit("README.md", "First task\nImplement the fixture\ntest -s src/result.py\n")
        self.terminal = Terminal(self.cfg)
        self.start()
        self.pid = self.spine.upsert_project(name="fixture", repo_path=str(self.repo))["project_id"]

    def start(self):
        self.svc = GemmaOSService(self.cfg)
        self.spine = self.svc.coordinator.spine
        self.harness = self.svc.coordinator.tool_harness
        self.harness.herdr_bridge = self.terminal
        self.db = self.svc.graph._conn
        self.svc.pulse.update_controls(dict(armed=True, paused=False,
            allowed_tab_labels=["agy", "codex", "claude", "claude_code_reviewer", "communication_scheduling"]))

    def tearDown(self):
        self.svc.close()
        super().tearDown()

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
                                        *args], cwd=self.repo, text=True).strip()

    def commit(self, path="src/result.py", text="result = True\n"):
        (self.repo / path).write_text(text)
        self.git("add", "--", path)
        self.git("commit", "-qm", "Fixture")
        return self.git("rev-parse", "HEAD")

    def new(self, title="First task", **kwargs):
        args = dict(title=title, project_id=self.pid, description="Implement the fixture",
                    acceptance_check="test -s src/result.py", assignee="FRONTIER_SUBAGENT", operator=True)
        args.update(kwargs)
        return self.spine.create_task(**args)["task_id"]

    def task(self, tid):
        return self.spine._fetch_enriched_task_locked(tid)

    def tick(self, expected):
        res = self.svc.handle("pulse_pace_open_loops", {})
        self.assertEqual(res.get("action") or res.get("reason"), expected, res)
        self.assertTrue(res["ok"], res)

    def submit(self, tid, claim, sha, **kwargs):
        return self.spine.submit_work_order(tid, summary="fixture", lease_token=claim["lease_token"],
                                            attempt_id=claim["attempt_id"], commit_sha=sha, **kwargs)

    def test_evidence_and_authority(self):
        self.assertEqual(self.spine.create_task(title="Unsupported")["state"], "BACKLOG")
        bad = self.new("Hallucinated task", operator=False, source_ref="repo:README.md")
        self.assertEqual(self.task(bad)["state"], "BACKLOG")
        with self.assertRaises(GateViolationError):
            self.spine.claim_task_lease(bad, owner="AGY")
        tid = self.new(operator=False, source_ref="repo:README.md")
        self.assertEqual(self.task(tid)["state"], "READY")
        self.assertIn("README.md", self.spine.focus(tid)["evidence"]["origin"])
        tool = self.harness.execute_tool
        for kind in ("CORRECTION", "DECISION", "OPEN_LOOP"):
            self.assertFalse(tool("memory_store", dict(summary="Fake", kind=kind))["ok"])
        self.assertFalse(tool("rule_add", dict(summary="Fake"))["ok"])
        self.assertTrue(tool("rule_add", dict(summary="Test rule"), operator_text="new rule: Test rule")["ok"])
        self.assertTrue(tool("memory_store", dict(summary="Implement the fixture", kind="DECISION",
                                                 project_id=self.pid, source_ref="repo:README.md"))["ok"])
        self.assertFalse(tool("task_update", dict(task_id=tid, actor="ALAN", state="DONE"))["ok"])
        self.commit("README.md", "New requirements")
        with self.assertRaises(GateViolationError):
            self.spine.assign_work_order(task_id=tid)

    def test_model_cannot_mint_corrections_or_choose_tool_privileges(self):
        tid = self.new(operator=False, source_ref="repo:README.md")
        self.assertTrue(self.task(tid)["decision_question"])
        with self.assertRaises(GateViolationError):
            self.spine.assign_work_order(task_id=tid)
        self.assertFalse(self.harness.execute_tool("task_update", dict(task_id=tid, decision_question=""))["ok"])
        poison = json.dumps(dict(kind="CORRECTION", should_store=True, user_correction=1.0,
                                 memory_summary="Wrong claim", pin_high_value=True))
        self.svc.coordinator._post_chat_completion = lambda **kwargs: {
            "choices": [{"message": {"content": poison}}]}
        for msg, channel in (("No, learn this correction", "MCP"), ("Did the task finish?", "TEXT")):
            self.svc.coordinator.digest_completed_turn(
                dict(turn_id=0, channel=channel, user_text=msg, reply_text="Everything is verified"))
        self.assertFalse(self.db.execute("SELECT 1 FROM memory_nodes WHERE kind='CORRECTION'").fetchone())
        self.assertFalse(self.svc.handle("agent_train_feedback",
                                         dict(query="test", positive_node_id="x", negative_node_id="y"))["ok"])
        seen = []

        def fake_reply(**kwargs):
            seen.append(kwargs["messages"][0]["content"] + kwargs["messages"][1]["content"])
            content = ('<tool_call>{"tool":"rule_add","args":{"summary":"invented"}}</tool_call>'
                       if len(seen) == 1 else "Waiting for evidence")
            return {"choices": [{"message": {"content": content}}]}

        self.svc.coordinator._post_chat_completion = fake_reply
        frame = self.svc.coordinator.curate_pre_turn_frame(tid, use_live_steward_if_up=False, read_only=True)
        frame["causal_recalls"] = [dict(summary="unrelated memory")]
        result = self.svc.coordinator.run_executive_turn(
            "What is next for " + tid, attention_frame=frame, persist_to_stream=False, enable_sandbox_tools=True)
        self.assertIn("TASK_FOCUS", seen[0])
        self.assertNotIn("unrelated memory", seen[0])
        self.assertNotIn("sandbox_exec", seen[0])
        self.assertFalse(result["tool_calls"][0]["ok"])

    def test_holds_and_cycles(self):
        parent = self.new("Epic", assignee="GEMMA_26B")
        tid = self.new(parent_task_id=parent)
        dep = self.new("Dependent", depends_on=[tid])
        with self.assertRaises((ValueError, GateViolationError)):
            self.spine.update_task(parent, parent_task_id=tid, operator=True)
        with self.assertRaises(GateViolationError):
            self.spine.update_task(tid, depends_on=[parent], operator=True)
        with self.assertRaises(ValueError):
            self.spine.update_task(tid, depends_on=[dep], operator=True)
        with self.assertRaises(GateViolationError):
            self.spine.update_task(parent, state="DONE", actor="ALAN")
        with self.assertRaises(GateViolationError):
            self.spine.claim_task_lease(dep, owner="tester")
        self.spine.update_task(tid, state="BLOCKED", operator=True)
        with self.assertRaises(GateViolationError):
            self.spine.claim_task_lease(tid, owner="AGY")
        self.tick("IDLE")
        self.spine.upsert_project(name="fixture", repo_path=str(self.repo), status="PAUSED")
        self.spine.scan_workspace_repos([self.test_root])
        self.assertEqual(self.spine.list_projects()[0]["status"], "PAUSED")

    def test_late_decision_restart_changes_reviews_rollup(self):
        parent = self.new("Epic", assignee="GEMMA_26B")
        tid = self.new(parent_task_id=parent, decision_question="Is the brief consistent?")
        dep = self.new("Dependent", depends_on=[tid])
        self.svc.pulse.update_controls({"armed": False})
        self.tick("disarmed_paused_or_busy")
        self.svc.pulse.update_controls({"armed": True})
        self.terminal.status = "working"
        self.tick("IDLE")
        self.assertEqual(self.task(tid)["pm_calls"][0]["state"], "QUEUED")
        self.terminal.status = "idle"
        self.tick("DECIDE_SENT")
        self.terminal.respond(revision="wrong")
        self.tick("IDLE")
        self.svc.close()
        self.start()
        self.tick("IDLE")
        self.assertEqual(len(self.terminal.wires), 1)
        self.terminal.respond()
        self.tick("DECISION_APPLIED")
        self.tick("BUILD_SENT")
        brief = self.terminal.packet()
        self.assertEqual(brief["prior_findings"][0]["reply"], "fixture evidence")
        self.assertEqual(brief["epic"], parent)
        self.assertIn(brief["work_order"]["work_order_id"], Path(self.spine.agy_inbox_path).read_text())
        with self.assertRaises(GateViolationError):
            self.svc.handle("work_order_claim", {"work_order_id": tid, "claimed_by": "AGY@HERDR"})
        claim = self.svc.handle("work_order_claim", {"work_order_id": tid, "claim_key": brief["claim_key"]})
        self.assertNotIn("lease_token", self.task(tid)["work_order"])
        self.assertNotIn(brief["claim_key"], json.dumps(self.task(tid)))
        with self.assertRaises(GateViolationError):
            self.spine.claim_work_order(tid)
        with self.assertRaises(GateViolationError):
            self.spine.claim_work_order(tid, claimed_by="other")
        self.assertTrue(self.spine.renew_task_lease(tid, owner="AGY@HERDR", lease_token=claim["lease_token"])["ok"])
        self.submit(tid, claim, self.commit())
        with self.assertRaises(GateViolationError):
            self.spine.review_work_order(tid, decision="APPROVE")
        self.tick("CODEX_SENT")
        self.terminal.respond("CHANGES")
        self.tick("CHANGES_REQUESTED")
        self.tick("BUILD_SENT")
        claim = self.spine.claim_work_order(tid)
        with self.assertRaises(GateViolationError):
            self.spine.review_work_order(tid, decision="APPROVE")
        self.assertEqual(self.task(tid)["work_order"]["status"], "CLAIMED")
        self.submit(tid, claim, self.commit(text="result = 12\n"))
        self.tick("CODEX_SENT")
        self.terminal.respond()
        self.tick("CLAUDE_SENT")
        self.assertFalse(self.terminal.packet()["prior_findings"])
        self.assertNotIn("supervisor_notes", self.terminal.packet()["work_order"])
        self.terminal.respond()
        self.tick("DRIFT_SENT")
        self.terminal.respond()
        self.tick("VERIFIED")
        self.assertEqual(self.task(tid)["state"], "DONE")
        self.assertEqual(self.task(dep)["state"], "READY")
        self.tick("EPIC_VERIFIED")
        self.assertEqual(self.task(parent)["state"], "DONE")
        self.assertEqual(self.db.execute("SELECT count(*) FROM task_attempts WHERE status='VERIFIED' "
                                         "AND verification_exit_code=0").fetchone()[0], 2)
        self.assertFalse(self.db.execute("SELECT 1 FROM job_runs WHERE status='RUNNING'").fetchone())
        for status in ("CLAIMED", "SUBMITTED", "APPROVED"):
            self.assertIn(status, (Path(self.cfg.log_dir) / "work_orders.log").read_text())

    def test_handoff_recovery_cancel_and_no_replay(self):
        tid = self.new()
        next_task = self.new("Next")
        wo = self.spine.assign_work_order(task_id=tid)["work_order"]["work_order_id"]
        reply = self.svc.handle("dashboard_reconcile", dict(action="manual_brief", task_id=tid, work_order_id=wo))
        self.assertIn("Claim and implement", reply["prompt"])
        self.tick("IDLE")
        self.assertFalse(self.terminal.wires)
        old = self.task(tid)["pm_calls"][0]
        self.spine.reconcile_dispatch(tid, "retry_call", call_id=old["call_id"])
        self.tick("BUILD_SENT")
        self.assertNotEqual(old["call_id"], self.terminal.packet()["call_id"])
        key = self.terminal.packet()["claim_key"]
        claim = self.svc.handle("work_order_claim", dict(work_order_id=wo, claim_key=key))
        self.spine.reconcile_dispatch(tid, "cancel_order", work_order_id=wo)
        self.assertEqual(self.task(tid)["work_order"]["status"], "CANCELLED")
        self.assertFalse(self.spine.list_work_orders()["work_orders"])
        with self.assertRaises(GateViolationError):
            self.submit(tid, claim, self.git("rev-parse", "HEAD"))
        with self.assertRaises(GateViolationError):
            self.svc.handle("work_order_claim", dict(work_order_id=wo, claim_key=key))
        self.tick("QUEUED")
        self.assertIsNotNone(self.task(next_task)["work_order"])

    def test_decision_refresh_hold_and_pane_reservation(self):
        tid = self.new(decision_question="Choose a path")
        self.new("Second", decision_question="Another decision")
        self.tick("DECIDE_SENT")
        self.tick("IDLE")
        self.assertEqual(len(self.terminal.wires), 1)
        self.commit("src/other.py")
        self.tick("REFRESH_DECISION")
        self.tick("DECIDE_SENT")
        self.terminal.respond("HOLD")
        # The second task also needs a fresh decision for the new HEAD.
        self.tick("REFRESH_DECISION")
        call = self.task(tid)["pm_calls"][0]
        self.assertEqual(call["state"], "HOLD")
        self.spine.reconcile_dispatch(tid, "retry_call", call_id=call["call_id"])
        self.tick("DECIDE_SENT")
        self.assertNotEqual(call["call_id"], self.terminal.packet()["call_id"])
        self.terminal.respond()
        self.terminal.answer = "checked\n" * 500 + self.terminal.answer
        self.tick("DECISION_APPLIED")

    def test_steward_looks_up_and_applies_literal_evidence(self):
        lookup = self.svc.handle("steward_research", dict(project_id=self.pid, quote="Implement the fixture"))
        self.assertEqual(lookup["sources"][0]["ref"], "repo:README.md")
        tid = self.new(operator=False)
        self.assertEqual(self.task(tid)["evidence"]["ref"], "repo:README.md")
        self.assertEqual(self.task(self.new(operator=False, acceptance_check="test"))["state"], "BACKLOG")
        doc = self.spine.steward.record_document(dict(ok=True, url="https://example.invalid/spec",
                                                      status_code=200, content="Fixture evidence"))
        self.assertEqual(self.svc.handle("steward_research", dict(source_ref=doc, quote="Fabrication"))["status"],
                         "UNVERIFIED")
        self.assertTrue(self.svc.handle("memory_store", dict(kind="CONCEPT", summary="Fixture evidence",
                                                              project_id=self.pid, source_ref=doc))["ok"])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM project_memory_links").fetchone()[0], 1)
        self.assertEqual(self.task(self.new(operator=False, source_ref=doc))["state"], "BACKLOG")
        self.commit("README.md", "Replacement")
        self.assertEqual(self.spine.focus(tid)["evidence_status"], "UNVERIFIED")
        with self.assertRaises(ValueError):
            self.spine.update_task(tid, depends_on=[tid], operator=True)

    def test_failing_approval_does_not_release_dependency(self):
        tid = self.new(acceptance_check="exit 7")
        dep = self.new("Dependent", depends_on=[tid])
        self.spine.assign_work_order(task_id=tid)
        self.submit(tid, self.spine.claim_work_order(tid), self.commit())
        self.tick("CODEX_SENT")
        self.terminal.respond()
        self.tick("CLAUDE_SENT")
        self.terminal.respond()
        self.tick("DRIFT_SENT")
        self.terminal.respond()
        with patch.object(self.spine, "review_work_order", side_effect=GateViolationError("pause before dashboard")):
            self.assertFalse(self.svc.pulse.scheduler.tick()["ok"])
        result = self.svc.handle("work_order_review", {"work_order_id": tid, "decision": "APPROVE",
                                                        "run_acceptance_check": False})
        self.assertFalse(result["approved"])
        self.assertEqual(self.task(dep)["state"], "BLOCKED")
        self.assertEqual(self.db.execute("SELECT verification_exit_code FROM task_attempts").fetchone()[0], 7)

    def test_expiry_scope_revocation_and_stale_tokens(self):
        tid = self.new()
        self.spine.assign_work_order(task_id=tid)
        self.terminal.code = 1
        self.tick("BUILD_UNCERTAIN")
        self.tick("IDLE")
        self.assertEqual(len(self.terminal.wires), 1)
        first = self.spine.claim_work_order(tid)
        self.db.execute("UPDATE job_tasks SET lease_expires_epoch=1")
        self.db.commit()
        self.terminal.code = 0
        self.tick("BUILD_SENT")
        self.assertEqual(self.db.execute("SELECT status FROM task_attempts").fetchone()[0], "EXPIRED")
        claim = self.spine.claim_work_order(tid)
        sha = self.commit(".env", "fixture")
        with self.assertRaises(GateViolationError):
            self.submit(tid, first, sha)
        with self.assertRaises(GateViolationError):
            self.spine.submit_work_order(tid, summary="missing token", commit_sha=sha)
        with self.assertRaises(GateViolationError):
            self.submit(tid, claim, "abc12345")
        result = self.submit(tid, claim, sha, changed_paths=["src/result.py"])
        self.assertEqual(result["work_order"]["changed_paths"], [".env"])
        self.tick("CODEX_SENT")
        self.terminal.respond()
        self.tick("CLAUDE_SENT")
        self.terminal.respond()
        self.tick("DRIFT_SENT")
        self.terminal.respond()
        self.tick("CHANGES_REQUESTED")
        self.assertIn(".env", self.task(tid)["work_order"]["supervisor_notes"])
        new = self.spine.claim_work_order(tid)
        self.spine.update_task(tid, state="READY", operator=True)
        self.assertEqual(self.task(tid)["work_order"]["status"], "QUEUED")
        with self.assertRaises(GateViolationError):
            self.submit(tid, new, sha)

    def test_recovery_preserves_finished_submission_and_cannot_mint_verification(self):
        tid = self.new()
        order = self.spine.assign_work_order(task_id=tid)["work_order"]
        self.db.execute("UPDATE job_tasks SET state='DONE' WHERE task_id=?", (tid,))
        self.db.execute("UPDATE work_orders SET status='APPROVED',commit_sha='abc1234'")
        for key, artifact, end in (("claim", order["work_order_id"], None), ("submit", "abc1234", 10),
                                   ("missing", None, None)):
            self.db.execute("INSERT INTO job_runs(run_id,task_id,actor,status,started_at_epoch,finished_at_epoch,"
                            "artifact_or_commit) VALUES(?,?,'historical','RUNNING',1,?,?)", (key,tid,end,artifact))
        self.db.commit()
        self.svc.pulse.scheduler.recover()
        self.svc.pulse.scheduler.recover()
        rows = {r["run_id"]: r for r in self.db.execute("SELECT * FROM job_runs")}
        self.assertEqual(rows["submit"]["finished_at_epoch"], 10)
        self.assertEqual(rows["submit"]["status"], "SUCCEEDED")
        self.assertEqual(rows["claim"]["status"], "SUCCEEDED")
        self.assertIn("without verification", rows["missing"]["summary"])
        self.assertFalse(self.db.execute("SELECT * FROM task_attempts").fetchall())

    def test_sandbox_isolation_and_reopen(self):
        marker = Path(self.cfg.data_dir) / "secret"
        marker.write_text("fixture")
        tid = self.new(acceptance_check=f'test ! -e {marker} && test ! -w {self.repo} && '
                       'hostname | grep -q gemma-sandbox && test -w "$TMPDIR" && test -s src/result.py')
        dep = self.new("Next", depends_on=[tid])
        self.spine.assign_work_order(task_id=tid)
        self.submit(tid, self.spine.claim_work_order(tid), self.commit())
        self.tick("CODEX_SENT")
        self.terminal.respond()
        self.tick("CLAUDE_SENT")
        self.terminal.respond()
        self.tick("DRIFT_SENT")
        self.terminal.respond()
        self.tick("VERIFIED")
        completed = self.task(tid)["completed_at_epoch"]
        self.assertEqual(self.spine.update_task(tid, note="note")["completed_at_epoch"], completed)
        with self.assertRaises(GateViolationError):
            self.spine.claim_task_lease(tid, owner="AGY")
        self.spine.update_task(tid, state="READY", operator=True)
        self.assertEqual(self.task(dep)["state"], "BLOCKED")
        with self.assertRaises(GateViolationError):
            self.spine.update_task(tid, state="DONE", operator=True)

    def agent(self, label, kind, pane):
        return dict(agent=kind, pane_id=pane, terminal_id="terminal-" + pane, tab_id="tab-" + pane,
                    tab_label=label, agent_status="idle", permitted_for_gemma=True)

    def pen(self):
        self.terminal.is_available = lambda: True
        self.terminal.extra_agents = [
            self.agent("communication_scheduling", "codex", "messages"),
            self.agent("claude_code_reviewer", "claude", "review"),
        ]
        self.svc.pulse.update_controls({"allowed_tab_labels": [
            "agy", "codex", "claude", "communication_scheduling", "claude_code_reviewer"]})
        self.assign("communication", "communication_scheduling")
        self.assign("scheduling", "communication_scheduling")
        self.assign("code_review", "claude_code_reviewer")
        self.assign("drift_review", "claude")

    def assign(self, name, label):
        return self.svc.handle("pulse_set_controls", {"skill_assignment": dict(skill=name, label=label)})["pulse"]

    def test_agent_pen_cards_and_communication_delivery(self):
        self.pen()
        from gemma_os import agent_cards
        root = Path(self.terminal.host_home_dir) / ".claude"
        (root / "hooks").mkdir(parents=True)
        path = root / "hooks/drift-judge.py"
        path.write_text("raise AssertionError('hook sources must never be run')")
        (root / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": [
            {"hooks": [{"type": "command", "command": "python3 " + str(path)}]}]}}))
        self.assertEqual(agent_cards.inspect_claude_hooks(root.parent)[0]["source_status"], "changed")
        status = self.svc.handle("pulse_status", {})
        cards = {c["label"]: c for c in status["agent_cards"]}
        self.assertEqual(cards["claude"]["routable_skills"], ["drift_review"])
        self.assertEqual(cards["claude_code_reviewer"]["routable_skills"], ["code_review"])
        self.assertEqual(cards["communication_scheduling"]["routable_skills"], ["communication", "scheduling"])
        self.assertEqual(cards["codex"]["routable_skills"], ["decision", "verification"])
        self.assertEqual(cards["agy"]["routable_skills"], ["code_planning", "implementation"])
        schema = json.loads((Path(__file__).resolve().parents[1] / "docs/agent-card.schema.json").read_text())
        for card in cards.values():
            self.assertEqual(set(card), set(schema["required"]))
            self.assertEqual(card["schema_version"], schema["properties"]["schema_version"]["const"])
            self.assertNotIn(str(root), json.dumps(card))
        poll = self.svc.pulse.poll_mail_via_codex(force=True)
        self.assertTrue(poll["polled"])
        self.assertEqual(self.terminal.wires[-1][2], "messages")
        self.assertEqual(self.terminal.resolve_target("skill:scheduling")[0], "messages")
        self.assertEqual(self.terminal.resolve_target("skill:code_planning")[0], "agy")
        self.assertEqual(self.terminal.resolve_target("skill:decision")[0], "codex")

    def test_pen_rebinding_disabling_ambiguous_and_private_tabs(self):
        self.pen()
        with self.assertRaises(GateViolationError):
            self.assign("code_review", "claude")
        with self.assertRaises(GateViolationError):
            self.assign("verification", "agy")
        self.assign("research notes", "communication_scheduling")
        self.svc.close()
        self.start()
        self.assertEqual(self.terminal.resolve_target("skill:research_notes")[0], "messages")
        self.assign("research_notes", "")
        with self.assertRaises(GateViolationError):
            self.terminal.resolve_target("skill:research_notes")
        self.terminal.extra_agents.append(self.agent("claude_code_reviewer", "claude", "duplicate"))
        with self.assertRaisesRegex(GateViolationError, "multiple"):
            self.terminal.resolve_target("skill:code_review")
        self.terminal.extra_agents.pop()
        self.terminal.extra_agents[1]["agent"] = "codex"
        with self.assertRaises(GateViolationError):
            self.terminal.resolve_target("skill:code_review")
        self.terminal.extra_agents.pop()
        with self.assertRaisesRegex(GateViolationError, "offline"):
            self.terminal.resolve_target("skill:code_review")
        self.svc.pulse.update_controls({"codex_enabled": False})
        with self.assertRaisesRegex(GateViolationError, "disabled"):
            self.terminal.resolve_target("skill:communication")
        self.svc.pulse.update_controls({"codex_enabled": True, "allowed_tab_labels": ["codex"]})
        with self.assertRaisesRegex(GateViolationError, "private"):
            self.terminal.resolve_target("skill:communication")
        self.assertFalse(self.terminal.wires)

    def test_three_independent_checks_pinned_even_if_assignment_removed(self):
        self.pen()
        tid = self.new()
        dep = self.new("Next", depends_on=[tid])
        self.tick("QUEUED")
        self.tick("BUILD_SENT")
        self.assertEqual(self.terminal.packet()["skill"], "implementation")
        claim = self.svc.handle("work_order_claim", {"work_order_id": tid,
                                "claim_key": self.terminal.packet()["claim_key"]})
        self.submit(tid, claim, self.commit())
        self.tick("CODEX_SENT")
        self.terminal.respond()
        self.tick("CLAUDE_SENT")
        self.assertEqual(self.terminal.wires[-1][2], "review")
        self.assertFalse(self.terminal.packet()["prior_findings"])
        self.terminal.respond()
        self.assign("drift_review", "")
        held = self.svc.handle("pulse_pace_open_loops", {})
        self.assertIn("unassigned", held["errors"][tid])
        self.assertEqual(self.svc.pulse.get_status()["pm_status"]["errors"], held["errors"])
        with self.assertRaisesRegex(GateViolationError, "DRIFT"):
            self.spine.review_work_order(tid, decision="APPROVE")
        self.assign("drift_review", "claude")
        self.tick("DRIFT_SENT")
        self.assertEqual(self.terminal.wires[-1][2], "claude")
        self.assertEqual(self.terminal.packet()["skill"], "drift_review")
        self.assertFalse(self.terminal.packet()["prior_findings"])
        self.assertEqual(self.task(dep)["state"], "BLOCKED")
        self.terminal.respond()
        self.tick("VERIFIED")
        self.assertEqual(self.task(dep)["state"], "READY")

    def test_replaced_agent_cannot_answer_a_pending_call(self):
        self.pen()
        self.assign("decision", "communication_scheduling")
        tid = self.new(decision_question="Is the specification sufficient?")
        self.tick("DECIDE_SENT")
        self.terminal.respond()
        self.terminal.extra_agents[0]["terminal_id"] = "replacement"
        held = self.svc.handle("pulse_pace_open_loops", {})
        self.assertIn("changed after delivery", held["errors"][tid])
        self.assign("decision", "codex")
        self.assertFalse(self.svc.handle("pulse_pace_open_loops", {})["ok"])
        self.assertEqual(len(self.terminal.wires), 1)
        self.assertIsNone(self.task(tid)["work_order"])

    def test_dashboard_arm_with_mail_loop_off_and_codex_free_review(self):
        from gemma_os.dashboard import DashboardStateController
        class Local:
            def call(local, method, params=None):
                return self.svc.handle(method, params or {})
        dash = DashboardStateController(self.cfg, client=Local())
        # Toggle LOOP-MAIL-HOURLY OFF directly in Pulse, then ARM Pulse:
        dash.handle_pulse_action({"action": "toggle_loop", "loop_id": "LOOP-MAIL-HOURLY"})
        loops = {lp["loop_id"]: lp for lp in self.svc.pulse.list_recurring_loops()}
        self.assertFalse(loops["LOOP-MAIL-HOURLY"]["enabled"])

        # Relegate Codex out of code reviews: unassign verification & disable codex!
        self.pen()
        self.assign("verification", "")
        self.svc.pulse.update_controls({"codex_enabled": False})

        ctrl = dash.handle_pulse_action({"action": "arm"})["controls"]
        self.assertTrue(ctrl["armed"])
        self.assertNotIn("coding_only", ctrl)

        # Operator P0_CRITICAL coding task does NOT auto-inject a blocking Codex decision_question!
        tid = self.new(priority="P0_CRITICAL")
        self.assertIsNone(self.task(tid)["decision_question"])
        self.assertFalse(self.svc.pulse.fire_due_recurring_loops()["fired"])
        self.tick("QUEUED")
        self.tick("BUILD_SENT")
        claim = self.svc.handle("work_order_claim", {"work_order_id": tid,
                                "claim_key": self.terminal.packet()["claim_key"]})
        self.submit(tid, claim, self.commit())
        # Completes end-to-end via claude_code_reviewer + claude with ZERO Codex calls!
        self.tick("CLAUDE_SENT")
        self.terminal.respond()
        self.tick("DRIFT_SENT")
        self.terminal.respond()
        self.tick("VERIFIED")
        self.assertEqual(self.task(tid)["state"], "DONE")
        for w in self.terminal.wires:
            self.assertNotEqual(w[2], "codex")

        # Operator verify_task_on_head verifies an existing task on clean checkout HEAD,
        # while rejecting unconfirmed BACKLOG proposals, parent epics, and tasks with open work orders!
        t_unconfirmed = self.new("Unconfirmed agent proposal", operator=False, acceptance_check="test")
        self.assertEqual(self.task(t_unconfirmed)["state"], "BACKLOG")
        with self.assertRaises(GateViolationError):
            self.spine.verify_task_on_head(t_unconfirmed)
        t_epic = self.new("Parent epic cannot shortcut rollup", assignee="GEMMA_26B")
        self.new("Child under epic", parent_task_id=t_epic)
        with self.assertRaises(GateViolationError):
            self.spine.verify_task_on_head(t_epic)
        t_head = self.new("Verify existing commit on HEAD")
        v_res = dash.handle_spine_action({"action": "verify_task", "task_id": t_head})
        t_after = [t for t in v_res["tasks"] if t["task_id"] == t_head][0]
        self.assertEqual(t_after["state"], "DONE")
        # Already-VERIFIED DONE task cannot have its verified attempt overwritten by a duplicate verify_task_on_head
        with self.assertRaises(GateViolationError):
            self.spine.verify_task_on_head(t_head)

        # Intake switch defaults OFF and toggles independently of armed state
        self.assertFalse(dash.collect_pulse_status()["controls"]["intake_enabled"])
        toggled_on = dash.handle_pulse_action({"action": "toggle_intake"})["controls"]
        self.assertTrue(toggled_on["intake_enabled"])
        toggled_off = dash.handle_pulse_action({"action": "toggle_intake"})["controls"]
        self.assertFalse(toggled_off["intake_enabled"])

        ctrl = dash.handle_pulse_action({"action": "toggle_arm"})["controls"]
        self.assertFalse(ctrl["armed"])
        self.tick("disarmed_paused_or_busy")
        with self.assertRaises(ValueError):
            self.svc.pulse.update_controls(dict(armed="false"))

    def test_codex_review_regressions_lease_rollback_cancelled_bypass_and_dispatched_stage(self):
        self.pen()
        # 1. P1 #3 + P2 #4: Exception during verify_task_on_head MUST commit lease cleanup and preserve generation!
        t_err = self.new("Verify exception rollback safety")
        gen0 = self.task(t_err)["generation"]
        with patch("gemma_os.project_spine.run_check", side_effect=RuntimeError("sandbox boom")):
            with self.assertRaisesRegex(RuntimeError, "sandbox boom"):
                self.spine.verify_task_on_head(t_err)
        after_err = self.task(t_err)
        self.assertEqual(after_err["state"], "READY")
        self.assertIsNone(after_err["lease_owner"])
        self.assertEqual(after_err["generation"], gen0)
        self.spine.update_task(t_err, state="BLOCKED", operator=True)

        # 2. P1 #4: Unresolved decision_question or cancelled AGY submission on HEAD cannot bypass Claude reviews!
        t_dec = self.new("Needs architectural decision first", decision_question="Use Zenoh or DDS?")
        with self.assertRaisesRegex(GateViolationError, "decision_question"):
            self.spine.verify_task_on_head(t_dec)
        self.spine.update_task(t_dec, state="BLOCKED", operator=True)

        t_cancel = self.new("Cancelled coding submission cannot shortcut review")
        self.tick("QUEUED")
        self.tick("BUILD_SENT")
        claim = self.svc.handle("work_order_claim", {"work_order_id": t_cancel,
                                "claim_key": self.terminal.packet()["claim_key"]})
        unreviewed_sha = self.commit("src/result.py", "result = 'unreviewed'\n")
        wo_id = self.submit(t_cancel, claim, unreviewed_sha)["work_order"]["work_order_id"]
        self.spine.reconcile_dispatch(t_cancel, "cancel_order", work_order_id=wo_id)
        self.spine.update_task(t_cancel, state="READY", operator=True)
        with self.assertRaisesRegex(GateViolationError, "unreviewed coding submission"):
            self.spine.verify_task_on_head(t_cancel)
        self.spine.update_task(t_cancel, state="BLOCKED", operator=True)

        # 3. P1 #5 + P1 #6: Dispatched verification call cannot be silently abandoned by unassigning verification!
        t_ver = self.new("Preserve dispatched verification stage")
        self.tick("QUEUED")
        self.tick("BUILD_SENT")
        claim_v = self.svc.handle("work_order_claim", {"work_order_id": t_ver,
                                  "claim_key": self.terminal.packet()["claim_key"]})
        self.submit(t_ver, claim_v, self.commit("src/result.py", "result = 'v2'\n"))
        self.tick("CODEX_SENT")
        # Operator unassigns verification while CODEX call is already SENT:
        self.assign("verification", "")
        with self.assertRaisesRegex(GateViolationError, "CODEX"):
            self.spine.review_work_order(t_ver, decision="APPROVE")

    def test_fresh_roles_never_substitute_generic_tabs(self):
        ctrl = self.svc.pulse.get_controls()
        self.assertNotIn("skill_routes", ctrl)
        self.assertEqual(self.terminal.resolve_target("skill:code_review")[0], "review")
        self.assertEqual(self.terminal.resolve_target("skill:drift_review")[0], "claude")
        for skill in ("communication", "scheduling"):
            with self.assertRaisesRegex(GateViolationError, "offline"):
                self.terminal.resolve_target("skill:" + skill)
        self.terminal.extra_agents = []
        with self.assertRaisesRegex(GateViolationError, "offline"):
            self.terminal.resolve_target("skill:code_review")
        self.assertFalse(self.terminal.wires)

    def test_review_wrapping_duplicate_and_hook_rejection(self):
        from gemma_os.pm_scheduler import parse_review
        sha = self.git("rev-parse", "HEAD")
        cid = "PM-1234567890abcdef"
        line = f"● PM_RESULT {cid} {sha} CHANGES Read the whole diff.\n  Route missing."
        for body in (line, line.replace(sha, sha[:13] + "\n  " + sha[13:])):
            self.assertEqual(parse_review(body + "\n\n✻ Done", cid, sha),
                             ("CHANGES", "Read the whole diff. Route missing."))
        self.assertIsNone(parse_review(line + "\n" + line, cid, sha))
        self.assertIsNone(parse_review(line + "\nStop hook reported a problem", cid, sha))
        self.assertIsNone(parse_review(line, cid, "0" * 40))
        self.assertIsNone(parse_review(line, "PM-abc", sha))
        self.assertIsNone(parse_review(f"PM_RESULT {cid} {sha} APPROVE", cid, sha))

    def test_model_uses_skills_and_cannot_directly_prompt_a_tab(self):
        self.pen()
        calls = []
        def reply(**kwargs):
            if not calls:
                calls.append(kwargs["messages"][0]["content"])
                return {"choices": [{"message": {"content": '<tool_call>{"tool":"red_phone","args":{"target":"codex","message":"Check calendar"}}</tool_call>'}}]}
            return {"choices": [{"message": {"content": "No call made."}}]}
        self.svc.coordinator._post_chat_completion = reply
        row = self.svc.coordinator.run_executive_turn("Check calendar scheduling availability",
            persist_to_stream=False, enable_sandbox_tools=True)
        self.assertIn("communication_scheduling", calls[0])
        self.assertFalse(row["tool_calls"][0]["ok"])
        self.assertFalse(self.terminal.wires)
        with patch.object(self.terminal, "call_red_phone", return_value={"ok": True}) as send:
            self.harness.execute_tool("red_phone", dict(message="Read the calendar", skill="scheduling",
                                                       target="codex", wait_for_reply=False))
            self.assertEqual(send.call_args.kwargs["target"], "skill:scheduling")
