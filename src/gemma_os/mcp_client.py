"""Outbound Model Context Protocol (MCP) Client Hub for GemmaOS.

Allows Gemma (Executive 26B-A4B) herself to connect outbound as an MCP Client
to external stdio MCP servers configured in `${GEMMA_OS_DATA_DIR}/mcp_client_servers.json`:
- Enforces `TMPDIR=${GEMMA_OS_TMP_DIR}` on every spawned MCP subprocess (zero eMMC spills).
- Resolves `VAULT_REF:<key_name>` environment references via `EncryptedVault` at spawn time
  so API keys/tokens never sit in plaintext JSON config files.
- Scrubs returned tool payloads with `scrub_potential_secrets`.
"""

import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate
from .vault import EncryptedVault, scrub_potential_secrets
from .wakeword import make_background_yield_preexec


def build_builtin_gemma_diag_spec(cfg: GemmaOSConfig) -> Dict[str, Any]:
    """Returns the default stdio MCP server definition for local gemma-os diagnostics."""
    src_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    return {
        "command": sys.executable,
        "args": ["-B", "-m", "gemma_os.builtin_diag_mcp"],
        "env": {
            "PYTHONPATH": src_root,
            "GEMMA_OS_STORAGE_ROOT": cfg.storage_root,
            "GEMMA_OS_DATA_DIR": cfg.data_dir,
            "GEMMA_OS_LOG_DIR": cfg.log_dir,
            "GEMMA_OS_TMP_DIR": cfg.tmp_dir,
            "MEMORY_GRAPH_DB_PATH": cfg.memory_graph_db_path,
        },
        "description": "Built-in read-only GemmaOS SQLite graph, git branch, and SSD storage diagnostic MCP server",
    }


class OutboundMcpClientHub:
    """Connects GemmaOS outbound to external JSON-RPC 2.0 MCP stdio servers."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        vault: Optional[EncryptedVault] = None,
        config_path: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.gate = StorageBoundaryGate(cfg)
        self.vault = vault or EncryptedVault(cfg)
        os.makedirs(cfg.data_dir, exist_ok=True)
        self.config_path = config_path or os.path.join(cfg.data_dir, "mcp_client_servers.json")
        self.gate.assert_allowed_storage_path(self.config_path, purpose="outbound MCP client registry")
        if not os.path.isfile(self.config_path) or not self.load_servers():
            self._write_default_registry()

    def _write_default_registry(self) -> None:
        template = {
            "servers": {
                "gemma_diag": build_builtin_gemma_diag_spec(self.cfg),
            },
            "_doc": (
                "Register local or external stdio MCP servers for Gemma-Prime here: "
                '{"servers": {"name": {"command": "...", "args": [...], "env": {"API_KEY": "VAULT_REF:my_key"}}}}'
            ),
        }
        try:
            with open(self.config_path, "w", encoding="utf-8") as fh:
                json.dump(template, fh, indent=2, sort_keys=True)
        except OSError:
            pass

    def load_servers(self) -> Dict[str, Dict[str, Any]]:
        if not os.path.isfile(self.config_path):
            return {}
        try:
            with open(self.config_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            servers = data.get("servers") if isinstance(data, dict) else {}
            return servers if isinstance(servers, dict) else {}
        except (OSError, ValueError):
            return {}

    def register_server(
        self,
        name: str,
        *,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        description: str = "",
    ) -> Dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name or not command.strip():
            raise ValueError("MCP server 'name' and 'command' are required")
        # Never allow raw inline secrets in env; require VAULT_REF:<key> for sensitive values
        safe_env: Dict[str, str] = {}
        for k, v in (env or {}).items():
            val_str = str(v)
            if not val_str.startswith("VAULT_REF:"):
                val_str = scrub_potential_secrets(val_str)
            safe_env[str(k)] = val_str

        servers = self.load_servers()
        servers[clean_name] = {
            "command": command.strip(),
            "args": [str(a) for a in (args or [])],
            "env": safe_env,
            "description": scrub_potential_secrets(description),
        }
        with open(self.config_path, "w", encoding="utf-8") as fh:
            json.dump({"servers": servers}, fh, indent=2, sort_keys=True)
        return {"registered": clean_name, "server_count": len(servers)}

    def _build_child_env(self, spec_env: Dict[str, Any]) -> Dict[str, str]:
        os.makedirs(self.cfg.tmp_dir, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": self.cfg.sandbox_home_dir,
            "TMPDIR": self.cfg.tmp_dir,
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for k, raw_v in (spec_env or {}).items():
            v_str = str(raw_v)
            if v_str.startswith("VAULT_REF:"):
                v_key = v_str[len("VAULT_REF:") :].strip()
                env[str(k)] = self.vault.get_secret(v_key)
            else:
                env[str(k)] = v_str
        return env

    def _exchange_stdio_jsonrpc(
        self,
        server_name: str,
        requests: List[Dict[str, Any]],
        timeout_sec: Optional[float] = None,
    ) -> Dict[int, Dict[str, Any]]:
        servers = self.load_servers()
        if server_name not in servers:
            raise KeyError(
                f"MCP server '{server_name}' not configured in {self.config_path}. "
                f"Configured servers: {sorted(servers.keys())}"
            )
        spec = servers[server_name]
        cmd = [str(spec["command"])] + [str(a) for a in (spec.get("args") or [])]
        child_env = self._build_child_env(spec.get("env") or {})
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.cfg.sandbox_net_timeout_seconds)

        init_msgs = [
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "gemma-os-executive", "version": "0.1.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        ]
        stdin_blob = "".join(json.dumps(m) + "\n" for m in (init_msgs + requests)).encode("utf-8")

        proc = subprocess.run(
            cmd,
            input=stdin_blob,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env,
            timeout=eff_timeout,
            preexec_fn=make_background_yield_preexec(self.cfg),
            check=False,
        )
        out_text = proc.stdout.decode("utf-8", errors="replace")
        responses: Dict[int, Dict[str, Any]] = {}
        for line in out_text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                msg = json.loads(stripped)
                if isinstance(msg, dict) and isinstance(msg.get("id"), int):
                    responses[int(msg["id"])] = msg
            except json.JSONDecodeError:
                continue
        return responses

    def list_tools(self, server_name: Optional[str] = None) -> Dict[str, Any]:
        servers = self.load_servers()
        targets = [server_name] if server_name else sorted(servers.keys())
        catalog: Dict[str, Any] = {}
        for name in targets:
            if name not in servers:
                catalog[name] = {"ok": False, "error": f"Unknown MCP server '{name}'"}
                continue
            try:
                resps = self._exchange_stdio_jsonrpc(
                    name,
                    [{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}],
                )
                msg = resps.get(1, {})
                tools = (msg.get("result") or {}).get("tools") or []
                catalog[name] = {
                    "ok": "result" in msg,
                    "description": servers[name].get("description", ""),
                    "tools": [
                        {"name": t.get("name"), "description": t.get("description")}
                        for t in tools
                        if isinstance(t, dict)
                    ],
                }
            except Exception as exc:
                catalog[name] = {"ok": False, "error": scrub_potential_secrets(str(exc))}
        return {"ok": True, "config_path": self.config_path, "servers": catalog}

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        resps = self._exchange_stdio_jsonrpc(
            server_name.strip(),
            [
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": tool_name.strip(), "arguments": arguments or {}},
                }
            ],
        )
        msg = resps.get(2)
        if not msg:
            return {"ok": False, "server": server_name, "tool": tool_name, "error": "No JSON-RPC response from MCP server"}
        if "error" in msg:
            return {"ok": False, "server": server_name, "tool": tool_name, "error": scrub_potential_secrets(str(msg["error"]))}
        raw_res = json.dumps(msg.get("result"), ensure_ascii=False)
        safe_res = scrub_potential_secrets(raw_res)[: self.cfg.sandbox_max_output_chars]
        return {
            "ok": True,
            "server": server_name,
            "tool": tool_name,
            "result": json.loads(safe_res) if safe_res == raw_res[: self.cfg.sandbox_max_output_chars] and len(raw_res) <= self.cfg.sandbox_max_output_chars else safe_res,
        }
