"""End-to-end tests for Gemma's Bubblewrap (bwrap) SSD Sandbox, Repo Isolation & LAN/Web Harness."""

import dataclasses
import json
import os
import shutil
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

from gemma_os.config import GemmaOSConfig
from gemma_os.gates import GateViolationError, WriteLease
from gemma_os.mcp_server import GemmaOSMcpServer
from gemma_os.sandbox import (
    GemmaBubblewrapSandbox,
    GemmaToolHarness,
    SafeRepoReader,
    SandboxNetworkClient,
    extract_executive_tool_call,
)
from gemma_os.socket_bridge import GemmaOSService
from gemma_os.vault import EncryptedVault

_VERIFIED_SSD_TMP = "/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f/dexter-work-20260912/tmp"


class BubblewrapSandboxAndNetworkTest(unittest.TestCase):
    def setUp(self) -> None:
        base_tmp = os.environ.get("GEMMA_OS_TMP_DIR") or _VERIFIED_SSD_TMP
        self.assertTrue(os.path.realpath(base_tmp).startswith(os.path.dirname(_VERIFIED_SSD_TMP) + os.sep))
        self.assertTrue(base_tmp and os.path.isdir(base_tmp), "Verified SSD TMPDIR must exist")
        self.test_root = os.path.join(base_tmp, f"gos_bwrap_test_{os.getpid()}_{id(self)}")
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

    def test_bwrap_ssd_tmp_redirect_vault_and_dotfile_isolation_and_write_lease(self) -> None:
        self.assertTrue(os.path.isfile(self.cfg.bwrap_bin), "Bubblewrap /usr/bin/bwrap must be installed")

        # 1. Seal a secret into EncryptedVault inside data_dir
        vault = EncryptedVault(self.cfg)
        secret_fixture = "VaultFixtureSecret_998877"
        vault.set_secret("test_root_pwd", secret_fixture, description="Synthetic root test key")

        # 2. Build a synthetic host home with both hidden .ssh and a visible project repo
        fake_home = os.path.join(self.test_root, "fake_host_home")
        os.makedirs(os.path.join(fake_home, ".ssh"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, "sample_repo"), exist_ok=True)
        with open(os.path.join(fake_home, ".ssh", "id_ed25519"), "w", encoding="utf-8") as sfh:
            sfh.write("SUPER_PRIVATE_SSH_KEY")
        repo_file = os.path.join(fake_home, "sample_repo", "app.py")
        with open(repo_file, "w", encoding="utf-8") as rfh:
            rfh.write("VALUE = 1\n")

        sb = GemmaBubblewrapSandbox(self.cfg, host_home_dir=fake_home)

        # 3. Verify /tmp & /workspace land on SSD, hostname is isolated, and vault + .ssh are invisible
        probe = sb.exec_command(
            "hostname && "
            "echo ssd_tmp_ok > /tmp/bwrap_tmp_check.txt && "
            "echo ssd_ws_ok > /workspace/bwrap_ws_check.txt && "
            f"cat {repo_file} && "
            f"test ! -e {os.path.join(self.cfg.data_dir, 'vault.aes256gcm')} && echo VAULT_HIDDEN && "
            f"test ! -e {os.path.join(self.cfg.data_dir, '.vault.key')} && echo KEY_HIDDEN && "
            f"test ! -e {os.path.join(fake_home, '.ssh')} && echo SSH_HIDDEN"
        )
        self.assertTrue(probe["ok"], f"Sandbox probe failed: {probe}")
        self.assertIn("gemma-sandbox", probe["stdout"])
        self.assertIn("VALUE = 1", probe["stdout"])
        self.assertIn("VAULT_HIDDEN", probe["stdout"])
        self.assertIn("KEY_HIDDEN", probe["stdout"])
        self.assertIn("SSH_HIDDEN", probe["stdout"])

        # Verify files written to /tmp and /workspace inside bwrap landed physically on the verified SSD
        self.assertTrue(os.path.isfile(os.path.join(self.cfg.sandbox_tmp_dir, "bwrap_tmp_check.txt")))
        self.assertTrue(os.path.isfile(os.path.join(self.cfg.sandbox_home_dir, "bwrap_ws_check.txt")))
        self.assertFalse(os.path.exists("/tmp/bwrap_tmp_check.txt"))

        # 4. Verify read-only repo protection blocks unleased writes at the Linux kernel VFS (EROFS)
        ro_attempt = sb.exec_command(f"echo MUTATED > {repo_file}")
        self.assertFalse(ro_attempt["ok"])
        self.assertNotEqual(ro_attempt["return_code"], 0)
        with open(repo_file, "r", encoding="utf-8") as rfh:
            self.assertEqual(rfh.read(), "VALUE = 1\n")

        # 5. Granting an explicit bounded WriteLease upgrades ONLY sample_repo to read-write
        lease = WriteLease(
            lease_id="lease_test_01",
            repo_root=os.path.join(fake_home, "sample_repo"),
            allowed_paths=["app.py"],
            granted=True,
        )
        rw_attempt = sb.exec_command(f"echo 'VALUE = 2' > {repo_file}", write_lease=lease)
        self.assertTrue(rw_attempt["ok"], f"Leased write failed: {rw_attempt}")
        with open(repo_file, "r", encoding="utf-8") as rfh:
            self.assertEqual(rfh.read().strip(), "VALUE = 2")

    def test_safe_repo_reader_and_lan_web_network_harness(self) -> None:
        fake_home = os.path.join(self.test_root, "reader_home")
        os.makedirs(os.path.join(fake_home, ".ssh"), exist_ok=True)
        os.makedirs(os.path.join(fake_home, "project"), exist_ok=True)
        with open(os.path.join(fake_home, ".ssh", "config"), "w", encoding="utf-8") as fh:
            fh.write("Host secret")
        with open(os.path.join(fake_home, "project", "notes.txt"), "w", encoding="utf-8") as fh:
            fh.write("line one\nline two\nline three\n")

        reader = SafeRepoReader(self.cfg, host_home_dir=fake_home)
        with self.assertRaises(GateViolationError):
            reader.read_path(os.path.join(fake_home, ".ssh", "config"))
        with self.assertRaises(GateViolationError):
            reader.read_path(os.path.join(self.cfg.data_dir, ".vault.key"))

        listing = reader.read_path(os.path.join(fake_home, "project"))
        self.assertTrue(listing["ok"])
        self.assertIn("notes.txt", listing["entries"])

        sliced = reader.read_path(os.path.join(fake_home, "project", "notes.txt"), start_line=2, end_line=3)
        self.assertTrue(sliced["ok"])
        self.assertIn("2: line two", sliced["content"])

        # Local ephemeral LAN HTTP server testing HTML cleaning & secret scrubbing
        fake_ghp = "ghp_" + ("K" * 28)

        class _LanHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                payload = (
                    "<html><head><script>steal()</script><style>body{}</style></head>"
                    f"<body><h1>Dexter LAN Telemetry</h1><p>Sensor OK token={fake_ghp}</p></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        httpd = HTTPServer(("127.0.0.1", 0), _LanHandler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            net = SandboxNetworkClient(self.cfg)
            with self.assertRaises(GateViolationError):
                net.net_fetch("file:///etc/passwd")

            fetched = net.net_fetch(f"http://127.0.0.1:{port}/status")
            self.assertTrue(fetched["ok"])
            self.assertEqual(fetched["status_code"], 200)
            self.assertIn("Dexter LAN Telemetry", fetched["content"])
            self.assertNotIn("steal()", fetched["content"])
            self.assertNotIn(fake_ghp, fetched["content"])
        finally:
            httpd.shutdown()
            httpd.server_close()

        # Deterministic web_search parser test with mock opener
        sample_ddg_html = (
            '<table><tr><td><a rel="nofollow" href="https://example.org/bwrap" class="result-link">'
            "Bubblewrap Container Guide</a></td></tr>"
            '<tr><td class="result-snippet">Unprivileged Linux sandboxing tool.</td></tr></table>'
        ).encode("utf-8")
        mock_net = SandboxNetworkClient(
            self.cfg,
            opener_fn=lambda _req, _t: (200, {"content-type": "text/html"}, sample_ddg_html),
        )
        ws = mock_net.web_search("bubblewrap linux", max_results=3)
        self.assertTrue(ws["ok"])
        self.assertEqual(ws["provider"], "duckduckgo_lite")
        self.assertEqual(ws["results"][0]["title"], "Bubblewrap Container Guide")
        self.assertEqual(ws["results"][0]["url"], "https://example.org/bwrap")

    def test_executive_multistep_tool_loop_mcp_and_dashboard_logs(self) -> None:
        from gemma_os.dashboard import DashboardStateController

        parsed = extract_executive_tool_call(
            'Let me check.\n<tool_call>{"tool": "sandbox_exec", "args": {"command": "echo BWRAP_AGENT_77"}}</tool_call>'
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["tool"], "sandbox_exec")

        svc = GemmaOSService(self.cfg)
        exec_calls: List[List[Dict[str, str]]] = []

        def _mock_llm_post(**kwargs: Any) -> Dict[str, Any]:
            if kwargs.get("port") == self.cfg.steward_port:
                return {"choices": [{"message": {"content": '{"scene_summary":"sandbox test","should_store":false}'}}]}
            msgs = kwargs["messages"]
            exec_calls.append(list(msgs))
            if len(exec_calls) == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": '<tool_call>{"tool": "sandbox_exec", "args": {"command": "echo BWRAP_AGENT_77"}}</tool_call>'
                            }
                        }
                    ]
                }
            # Second call receives <tool_result> from real bwrap execution!
            last_user = msgs[-1]["content"]
            self.assertIn("BWRAP_AGENT_77", last_user)
            return {"choices": [{"message": {"content": "Sandbox confirmed output: BWRAP_AGENT_77."}}]}

        svc.coordinator._post_chat_completion = _mock_llm_post  # type: ignore[method-assign]
        try:
            turn = svc.handle("consult_architect", {"question": "Run echo BWRAP_AGENT_77 in your sandbox."})
            self.assertEqual(len(turn["tool_calls"]), 1)
            self.assertEqual(turn["tool_calls"][0]["tool"], "sandbox_exec")
            self.assertTrue(turn["tool_calls"][0]["ok"])
            self.assertIn("BWRAP_AGENT_77", turn["content"])

            # Verify MCP exposes all 4 new sandbox/LAN/web tools
            mcp = GemmaOSMcpServer(self.cfg)
            tools_list = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert tools_list is not None
            names = {t["name"] for t in tools_list["result"]["tools"]}
            for expected_tool in ("gemma_sandbox_exec", "gemma_repo_read", "gemma_net_fetch", "gemma_web_search"):
                self.assertIn(expected_tool, names)

            # Verify Dashboard collect_logs("sandbox") captures [SANDBOX] audit log lines
            dash_ctrl = DashboardStateController(self.cfg)
            sb_logs = dash_ctrl.collect_logs(source="sandbox", max_lines=20)
            self.assertTrue(any("BWRAP_AGENT_77" in ln for ln in sb_logs["lines"]))
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
