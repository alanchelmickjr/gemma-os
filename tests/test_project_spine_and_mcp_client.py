"""Tests for Relational Project/Repo Registry, Visible AI PM Job Spine & Outbound MCP Client Hub."""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import unittest
import urllib.request
from typing import Any, Dict

from gemma_os.config import GemmaOSConfig
from gemma_os.dashboard import DashboardStateController, GemmaOSDashboardServer
from gemma_os.salience import SalienceSignals
from gemma_os.socket_bridge import GemmaOSService

_VERIFIED_SSD_TMP = "/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f/dexter-work-20260912/tmp"


def _http_get_json(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ProjectSpineAndMcpClientTest(unittest.TestCase):
    def setUp(self) -> None:
        base_tmp = _VERIFIED_SSD_TMP if os.path.isdir(_VERIFIED_SSD_TMP) else os.environ.get("TMPDIR", "")
        self.assertTrue(base_tmp and os.path.isdir(base_tmp), "Verified SSD TMPDIR must exist")
        self.test_root = os.path.join(base_tmp, f"gos_spine_test_{os.getpid()}_{id(self)}")
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)
        os.makedirs(self.test_root, exist_ok=True)

        base_cfg = GemmaOSConfig.from_env()
        data_dir = os.path.join(self.test_root, "data")
        log_dir = os.path.join(self.test_root, "logs")
        tmp_dir = os.path.join(self.test_root, "tmp")
        self.cfg = dataclasses.replace(
            base_cfg,
            storage_root=self.test_root,
            data_dir=data_dir,
            log_dir=log_dir,
            tmp_dir=tmp_dir,
            memory_graph_db_path=os.path.join(data_dir, "graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(data_dir, "lora_jsonl"),
            socket_path=os.path.join(data_dir, "gos.sock"),
            sandbox_home_dir=os.path.join(data_dir, "gemma_sandbox_home"),
            sandbox_tmp_dir=os.path.join(tmp_dir, "gemma_sandbox_tmp"),
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)

    def test_relational_project_discovery_job_spine_runs_and_attention_frame(self) -> None:
        # 1. Create a local git repo inside SSD test workspace
        repo_dir = os.path.join(self.test_root, "dexter-mini-repo")
        os.makedirs(repo_dir, exist_ok=True)
        subprocess.run(["git", "init", repo_dir], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        with open(os.path.join(repo_dir, "servo_driver.py"), "w", encoding="utf-8") as fh:
            fh.write("def calibrate_joint_torque():\n    return 42.5\n")

        svc = GemmaOSService(self.cfg)
        try:
            discovered = svc.coordinator.spine.scan_workspace_repos(roots=[self.test_root])
            self.assertEqual(len(discovered), 1)
            proj_id = discovered[0]["project_id"]
            self.assertEqual(discovered[0]["name"], "dexter-mini-repo")

            # Link a causal memory node to this specific repository
            mem_id = svc.graph.ingest_node(
                kind="DECISION",
                summary="Keep joint torque calibration helper pure FP32.",
                signals=SalienceSignals(consequence=0.8, rule_touch=0.6),
            )
            link_res = svc.handle("project_link_memory", {"project_id": proj_id, "node_id": mem_id})
            self.assertTrue(link_res["ok"])

            # Create two tasks on the Job Spine tied to proj_id
            t1 = svc.handle(
                "task_create",
                {
                    "title": "Audit calibrate_joint_torque precision",
                    "project_id": proj_id,
                    "priority": "P0_CRITICAL",
                    "state": "READY",
                    "assignee": "GEMMA_26B",
                },
            )["task"]
            t2 = svc.handle(
                "task_create",
                {
                    "title": "Order new large high-speed NVMe drive",
                    "project_id": proj_id,
                    "priority": "P1_HIGH",
                    "state": "IN_PROGRESS",
                    "assignee": "OPERATOR",
                },
            )["task"]
            self.assertEqual(t1["task_id"], "TSK-001")
            self.assertEqual(t2["task_id"], "TSK-002")

            # Advance TSK-001 -> DONE and verify job_runs audit record + completed_at_epoch
            done_t1 = svc.handle(
                "task_update",
                {
                    "task_id": "TSK-001",
                    "state": "DONE",
                    "note": "Verified pure FP32 return path",
                    "artifact_or_commit": "1fec53b",
                },
            )["task"]
            self.assertEqual(done_t1["state"], "DONE")
            self.assertIsNotNone(done_t1["completed_at_epoch"])

            runs = svc.graph._conn.execute(
                "SELECT status, summary, artifact_or_commit FROM job_runs WHERE task_id = 'TSK-001'"
            ).fetchall()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "SUCCEEDED")
            self.assertEqual(runs[0]["artifact_or_commit"], "1fec53b")

            # AttentionFrame automatically embeds active Job Spine focus (TSK-002; TSK-001 excluded since DONE!)
            frame = svc.handle("attention_frame", {"query": "What tasks are active on our spine?"})
            self.assertIn("job_spine_active", frame)
            active_ids = [item["task_id"] for item in frame["job_spine_active"]]
            self.assertIn("TSK-002", active_ids)
            self.assertNotIn("TSK-001", active_ids)

            # Expanded code_search & git_inspect tools work inside bwrap
            cs = svc.handle("code_search", {"pattern": "calibrate_joint_torque", "path": repo_dir})
            self.assertTrue(cs["ok"], f"code_search failed: {cs}")
            self.assertIn("calibrate_joint_torque", cs["stdout"])

            gi = svc.handle("git_inspect", {"repo_path": repo_dir, "action": "status"})
            self.assertTrue(gi["ok"], f"git_inspect failed: {gi}")
        finally:
            svc.close()

    def test_outbound_mcp_client_hub_with_vault_ref_and_dashboard_spine_ui(self) -> None:
        # 1. Write a miniature external stdio MCP server script on the SSD
        stub_mcp_script = os.path.join(self.test_root, "stub_ext_mcp.py")
        with open(stub_mcp_script, "w", encoding="utf-8") as fh:
            fh.write(
                "import json, os, sys\n"
                "for line in sys.stdin:\n"
                "    msg = json.loads(line)\n"
                "    mid = msg.get('id')\n"
                "    m = msg.get('method')\n"
                "    if m == 'initialize':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'capabilities':{}}}) + '\\n')\n"
                "    elif m == 'tools/list':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'tools':[{'name':'ping_sensor','description':'Read robot bus'}]}})+'\\n')\n"
                "    elif m == 'tools/call':\n"
                "        has_key = bool(os.environ.get('EXT_API_KEY') == 'VaultedMcpKey_5544')\n"
                "        tmpdir = os.environ.get('TMPDIR', '')\n"
                "        sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'auth_ok':has_key,'tmpdir':tmpdir}})+'\\n')\n"
                "    sys.stdout.flush()\n"
            )

        svc = GemmaOSService(self.cfg)
        try:
            # Seal secret in EncryptedVault and register MCP server referencing VAULT_REF:ext_mcp_secret
            secret_val = "VaultedMcpKey_5544"
            svc.handle("vault_set", {"key_name": "ext_mcp_secret", "secret_value": secret_val})
            svc.handle(
                "mcp_client_register",
                {
                    "name": "dexter_bus_mcp",
                    "command": sys.executable,
                    "args": ["-B", stub_mcp_script],
                    "env": {"EXT_API_KEY": "VAULT_REF:ext_mcp_secret"},
                    "description": "External robot sensor MCP",
                },
            )
            # Verify mcp_client_servers.json on disk contains ZERO plaintext secrets!
            with open(svc.mcp_client.config_path, "r", encoding="utf-8") as cfh:
                raw_cfg = cfh.read()
            self.assertNotIn(secret_val, raw_cfg)
            self.assertIn("VAULT_REF:ext_mcp_secret", raw_cfg)

            listed = svc.handle("mcp_list", {})
            self.assertTrue(listed["ok"])
            self.assertEqual(listed["servers"]["dexter_bus_mcp"]["tools"][0]["name"], "ping_sensor")
            self.assertIn("gemma_diag", listed["servers"])
            self.assertTrue(listed["servers"]["gemma_diag"]["ok"])
            diag_tool_names = [t["name"] for t in listed["servers"]["gemma_diag"]["tools"]]
            self.assertIn("sqlite_graph_stats", diag_tool_names)
            self.assertIn("git_branch_health", diag_tool_names)
            self.assertIn("ssd_storage_audit", diag_tool_names)

            called = svc.handle("mcp_call", {"server": "dexter_bus_mcp", "tool": "ping_sensor", "arguments": {}})
            self.assertTrue(called["ok"])
            self.assertTrue(called["result"]["auth_ok"])
            self.assertEqual(called["result"]["tmpdir"], self.cfg.tmp_dir)

            diag_db = svc.handle("mcp_call", {"server": "gemma_diag", "tool": "sqlite_graph_stats", "arguments": {}})
            self.assertTrue(diag_db["ok"], f"sqlite_graph_stats failed: {diag_db}")
            self.assertFalse(diag_db["result"]["isError"])
            self.assertTrue(diag_db["result"]["structuredContent"]["db_exists"])

            diag_ssd = svc.handle("mcp_call", {"server": "gemma_diag", "tool": "ssd_storage_audit", "arguments": {}})
            self.assertTrue(diag_ssd["ok"], f"ssd_storage_audit failed: {diag_ssd}")
            self.assertTrue(diag_ssd["result"]["structuredContent"]["ssd_boundary_compliant"])

            diag_git = svc.handle("mcp_call", {"server": "gemma_diag", "tool": "git_branch_health", "arguments": {"log_limit": 3}})
            self.assertTrue(diag_git["ok"], f"git_branch_health failed: {diag_git}")
            self.assertTrue(diag_git["result"]["structuredContent"]["ok"])
        finally:
            svc.close()

        # 2. Verify Dashboard /api/spine + visible SPINE & PM tab HTML
        ctrl = DashboardStateController(self.cfg)
        srv = GemmaOSDashboardServer(self.cfg, host="127.0.0.1", port=0, controller=ctrl)
        srv.start_in_background()
        try:
            with urllib.request.urlopen(f"{srv.url}/", timeout=5.0) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("SPINE &amp; PM", html)
            self.assertIn("paneSpine", html)
            self.assertIn("createSpineTask", html)

            created = _http_post_json(
                f"{srv.url}/api/spine",
                {"action": "create_task", "title": "Wire RealSense depth MCP tool", "priority": "P1_HIGH"},
            )
            self.assertTrue(created["ok"])
            self.assertEqual(len(created["spine"]["tasks"]), 1)
            tid = created["spine"]["tasks"][0]["task_id"]

            updated = _http_post_json(
                f"{srv.url}/api/spine",
                {"action": "update_task", "task_id": tid, "state": "IN_PROGRESS"},
            )
            self.assertTrue(updated["ok"])
            self.assertEqual(updated["spine"]["tasks"][0]["state"], "IN_PROGRESS")
        finally:
            srv.shutdown()

    def test_manual_read_work_order_assign_claim_submit_and_supervise_gate(self) -> None:
        import subprocess

        repo_dir = os.path.join(self.test_root, "wo_repo")
        os.makedirs(repo_dir, exist_ok=True)
        subprocess.run(["git", "init", repo_dir], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(["git", "-C", repo_dir, "checkout", "-b", "feat/wo-test"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        svc = GemmaOSService(self.cfg)
        try:
            proj = svc.handle("project_upsert", {"name": "wo-repo", "repo_path": repo_dir})
            pid = proj["project_id"]

            # 1. Gemma-Prime assigns a coding Work Order -> stays READY (never fake IN_PROGRESS!) & writes AGY_INBOX.md
            assigned = svc.handle(
                "work_order_assign",
                {
                    "title": "Implement wavelet shrinkage helper",
                    "objective": "Add bior4.4 lifting shrinkage helper in src/wavelet.py with unit tests.",
                    "project_id": pid,
                    "allowed_paths": ["src/", "tests/"],
                    "git_branch_required": "feat/wo-test",
                },
            )
            self.assertTrue(assigned["ok"])
            wo_id = assigned["work_order"]["work_order_id"]
            tid = assigned["task"]["task_id"]
            self.assertEqual(assigned["task"]["state"], "READY")
            self.assertEqual(assigned["task"]["assignee_label"], "AGY@HERDR")
            self.assertEqual(assigned["work_order"]["status"], "QUEUED")
            self.assertTrue(os.path.isfile(assigned["inbox_path"]))
            with open(assigned["inbox_path"], "r", encoding="utf-8") as ifh:
                inbox_md = ifh.read()
            self.assertIn(wo_id, inbox_md)
            self.assertIn("UNCLAIMED (awaiting manual read)", inbox_md)

            # 2. AGY@HERDR reads inbox and explicitly claims WO-001 -> flips to IN_PROGRESS with actor recorded!
            claimed = svc.handle(
                "work_order_claim",
                {"work_order_id": wo_id, "claimed_by": "AGY@HERDR (session-test)", "note": "Starting implementation"},
            )
            self.assertEqual(claimed["task"]["state"], "IN_PROGRESS")
            self.assertEqual(claimed["work_order"]["status"], "CLAIMED")
            self.assertEqual(claimed["work_order"]["claimed_by"], "AGY@HERDR (session-test)")

            # 3. AGY@HERDR submits out-of-scope path (.env) -> Gemma-Prime supervision gate deterministically rejects!
            svc.handle(
                "work_order_submit",
                {
                    "work_order_id": wo_id,
                    "summary": "Touched forbidden file accidentally",
                    "commit_sha": "deadbeef",
                    "changed_paths": ["src/wavelet.py", ".env"],
                },
            )
            rejected = svc.handle(
                "work_order_review",
                {"work_order_id": wo_id, "decision": "APPROVE", "notes": "Checking scope"},
            )
            self.assertFalse(rejected["approved"])
            self.assertFalse(rejected["gate_passed"])
            self.assertEqual(rejected["task"]["state"], "READY")
            self.assertEqual(rejected["work_order"]["status"], "CHANGES_REQUESTED")

            # 4. AGY@HERDR submits clean scoped files -> Gemma-Prime approves -> DONE!
            svc.handle(
                "work_order_submit",
                {
                    "work_order_id": wo_id,
                    "summary": "Clean scoped wavelet helper + 6 passing tests",
                    "commit_sha": "cafef00d",
                    "changed_paths": ["src/wavelet.py", "tests/test_wavelet.py"],
                },
            )
            approved = svc.handle(
                "work_order_review",
                {"work_order_id": wo_id, "decision": "APPROVE", "notes": "Verified clean diff and tests"},
            )
            self.assertTrue(approved["approved"])
            self.assertTrue(approved["gate_passed"])
            self.assertEqual(approved["task"]["state"], "DONE")
            self.assertEqual(approved["work_order"]["status"], "APPROVED")

            # Verify work_orders.log captured every lifecycle transition
            wo_log = os.path.join(self.cfg.log_dir, "work_orders.log")
            self.assertTrue(os.path.isfile(wo_log))
            with open(wo_log, "r", encoding="utf-8") as lfh:
                log_txt = lfh.read()
            self.assertIn("CLAIMED", log_txt)
            self.assertIn("SUBMITTED", log_txt)
            self.assertIn("APPROVED", log_txt)

            # 5. Verify rule_add, memory_store, and loop_close tools on GemmaToolHarness
            r_res = svc.handle(
                "rule_add",
                {"rule_id": "R-ELEGANCE", "summary": "Elegance = simplicity = genius"},
            )
            self.assertTrue(r_res["ok"], f"rule_add failed: {r_res}")
            self.assertEqual(r_res["rule_id"], "R-ELEGANCE")

            m_res = svc.handle(
                "memory_store",
                {"kind": "OPEN_LOOP", "priority": "OPERATIONAL_HIGH", "summary": "Verify loop closure tool"},
            )
            self.assertTrue(m_res["ok"], f"memory_store failed: {m_res}")
            loop_nid = m_res["node_id"]

            c_res = svc.handle(
                "loop_close",
                {"loop_id": loop_nid, "resolution_summary": "Verified end-to-end"},
            )
            self.assertTrue(c_res["ok"], f"loop_close failed: {c_res}")
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
