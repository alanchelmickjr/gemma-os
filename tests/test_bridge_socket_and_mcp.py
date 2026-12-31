"""Tests for Bidirectional UNIX Socket Daemon, MCP JSON-RPC Server, and Frontier Subagent Harness.

All sockets, logs, and SQLite WAL databases execute strictly under
GEMMA_OS_TMP_DIR on the verified SSD.
"""

import dataclasses
import io
import json
import os
import shutil
import stat
import unittest
from typing import Dict, List, Tuple

from gemma_os.config import GemmaOSConfig
from gemma_os.frontier_subagent import FrontierSubagentRunner
from gemma_os.gates import GateViolationError, SubagentWorkOrder, WriteLease
from gemma_os.mcp_server import GemmaOSMcpServer
from gemma_os.memory_graph import SalienceMemoryGraph
from gemma_os.socket_bridge import BridgeClient, GemmaOSService, UnixSocketDaemon


class BidirectionalSocketMcpAndSubagentTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"dg_bridge_test_{os.getpid()}")
        os.makedirs(self.test_root, exist_ok=True)
        self.cfg = dataclasses.replace(
            base_cfg,
            data_dir=self.test_root,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(self.test_root, "bridge_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(self.test_root, "lora_jsonl"),
            socket_path=os.path.join(self.test_root, "tmp", "gos.sock"),
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)

    def test_unix_socket_daemon_roundtrip_and_zero_daemon_fallback(self) -> None:
        daemon = UnixSocketDaemon(self.cfg)
        daemon.start_in_background()
        client = BridgeClient(self.cfg)
        try:
            # Verify 0600 owner-only permissions on UNIX domain socket
            mode = stat.S_IMODE(os.stat(self.cfg.socket_path).st_mode)
            self.assertEqual(mode, 0o600)

            r_rule = client.call("add_rule", {"rule_id": "R-01", "summary": "Keep scratch strictly on SSD."})
            self.assertEqual(r_rule["_transport"], "unix_socket")

            stored = client.call(
                "store_memory",
                {
                    "kind": "DECISION",
                    "summary": "Use 0600 UNIX socket on SSD for MCP and CLI multiplexing.",
                    "consequence": 0.9,
                    "commitment_loop": 0.7,
                },
            )
            self.assertEqual(stored["_transport"], "unix_socket")
            nid = stored["node_id"]

            frame = client.call(
                "attention_frame",
                {"query": "UNIX socket MCP multiplexing", "use_live_steward_if_up": False},
            )
            self.assertEqual(frame["_transport"], "unix_socket")
            self.assertIn(nid, [c["node_id"] for c in frame["causal_recalls"]])

            sup = client.call(
                "supersede_belief",
                {
                    "old_node_id": nid,
                    "new_summary": "Use 0600 UNIX socket with transparent SQLite WAL fallback.",
                    "rationale": "Guarantees MCP tools never fail even before daemon starts.",
                },
            )
            lineage = client.call("explain_lineage", {"node_id": sup["new_node_id"]})
            self.assertEqual(len(lineage["lineage"]), 2)
        finally:
            daemon.shutdown()

        # After daemon shutdown, BridgeClient must seamlessly fall back to direct SQLite WAL
        self.assertFalse(os.path.exists(self.cfg.socket_path))
        fallback_status = client.call("status")
        self.assertEqual(fallback_status["_transport"], "direct_sqlite_wal")
        self.assertEqual(len(fallback_status["active_rules"]), 1)

    def test_mcp_stdio_ndjson_and_content_length_framing(self) -> None:
        mcp = GemmaOSMcpServer(self.cfg)

        # 1. NDJSON stream (standard modern MCP stdio)
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "gemma_store_memory",
                    "arguments": {
                        "kind": "OPEN_LOOP",
                        "summary": "Benchmark bidirectional MCP bridge under concurrent load",
                        "commitment_loop": 1.0,
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "gemma_status", "arguments": {}},
            },
        ]
        in_buf = io.BytesIO(
            "".join(json.dumps(r) + "\n" for r in requests).encode("utf-8")
        )
        out_buf = io.BytesIO()
        mcp.serve_stdio(instream=in_buf, outstream=out_buf)

        lines = [json.loads(ln.decode("utf-8")) for ln in out_buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 4)  # notification produces no response
        self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "gemma-os")
        tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
        self.assertIn("gemma_attention_frame", tool_names)
        self.assertIn("gemma_consult_architect", tool_names)

        status_payload = json.loads(lines[3]["result"]["content"][0]["text"])
        self.assertTrue(lines[2]["result"]["isError"])
        self.assertNotIn("gemma_work_order_review", tool_names)
        self.assertEqual(len(status_payload["open_loops"]), 0)

        # 2. Content-Length framed JSON-RPC request
        cl_body = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
        cl_in = io.BytesIO(f"Content-Length: {len(cl_body)}\r\n\r\n".encode("ascii") + cl_body)
        cl_out = io.BytesIO()
        mcp.serve_stdio(instream=cl_in, outstream=cl_out)
        raw_reply = cl_out.getvalue()
        self.assertTrue(raw_reply.startswith(b"Content-Length:"))
        _, body_bytes = raw_reply.split(b"\r\n\r\n", 1)
        self.assertEqual(json.loads(body_bytes.decode("utf-8"))["id"], 99)

    def test_outbound_frontier_subagent_runner_plan_mode_and_diff_gate(self) -> None:
        captured_calls: List[Tuple[List[str], str, Dict[str, str]]] = []

        def fake_exec(cmd: List[str], cwd: str, env: Dict[str, str], timeout_sec: float) -> Tuple[int, str, str]:
            captured_calls.append((cmd, cwd, env))
            return 0, '{"result":"design review ok"}', ""

        graph = SalienceMemoryGraph(self.cfg)
        try:
            runner = FrontierSubagentRunner(self.cfg, graph, exec_fn=fake_exec)
            repo_dir = os.path.join(self.test_root, "isolated_repo")
            os.makedirs(repo_dir, exist_ok=True)
            import subprocess as _sp
            _sp.run(["git", "init", repo_dir], stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, check=True)
            _sp.run(
                ["git", "-C", repo_dir, "symbolic-ref", "HEAD", "refs/heads/feat/test-scope"],
                stdout=_sp.DEVNULL,
                stderr=_sp.DEVNULL,
                check=True,
            )

            # Read-only order MUST force `--mode plan` on agy and `--approval-mode plan` on gemini
            ro_order = SubagentWorkOrder(
                work_order_id="wo_ro_01",
                issued_by_frame_id="af_test_01",
                objective="Audit salience decay boundary conditions without touching files",
                git_branch_required="feat/test-scope",
                repo_root=repo_dir,
                write_lease=WriteLease(
                    lease_id="lease_ro",
                    repo_root=repo_dir,
                    allowed_paths=[],
                    granted=False,
                ),
            )
            agy_cmd = runner.build_cli_command(ro_order, provider="agy")
            self.assertIn("--mode", agy_cmd)
            self.assertEqual(agy_cmd[agy_cmd.index("--mode") + 1], "plan")

            gem_cmd = runner.build_cli_command(ro_order, provider="gemini")
            self.assertIn("--approval-mode", gem_cmd)
            self.assertEqual(gem_cmd[gem_cmd.index("--approval-mode") + 1], "plan")

            res = runner.dispatch(ro_order, provider="agy")
            self.assertEqual(res["return_code"], 0)
            self.assertEqual(captured_calls[-1][2]["TMPDIR"], self.cfg.tmp_dir)

            # Out-of-scope file mutation by subagent MUST be rejected by SubagentWorkOrderGate
            leased_order = SubagentWorkOrder(
                work_order_id="wo_write_02",
                issued_by_frame_id="af_test_01",
                objective="Update memory_graph docstring only",
                git_branch_required="feat/test-scope",
                repo_root=repo_dir,
                write_lease=WriteLease(
                    lease_id="lease_w",
                    repo_root=repo_dir,
                    allowed_paths=["src/gemma_os/memory_graph.py"],
                    forbidden_paths=[".env"],
                    granted=True,
                ),
            )
            with self.assertRaises(GateViolationError):
                runner.dispatch(
                    leased_order,
                    provider="agy",
                    extra_changed_paths=["UNSOLICITED_ROGUE_EDIT.py"],
                )
        finally:
            graph.close()


if __name__ == "__main__":
    unittest.main()
