"""Bubblewrap (bwrap) SSD Sandbox, Safe Repo Reader & LAN/Internet Tool Harness for GemmaOS.

Implements docs/SANDBOX_AND_NETWORK_SPEC.md:
- Kernel-isolated Bubblewrap container (--unshare-pid --unshare-ipc --unshare-uts --die-with-parent).
- Transparent SSD /tmp & /var/tmp redirection onto ${SANDBOX_TMP_DIR} (zero eMMC writes).
- Persistent SSD /workspace ($HOME) for Gemma at ${SANDBOX_HOME_DIR}.
- Read-only repository mounts (/home/robot/<non-dot> + ${GEMMA_OS_STORAGE_ROOT}) omitting all
  dotfiles (~/.ssh, ~/.gnupg, ~/.claude*, ~/.gemini, ~/.config, ~/.bash_history), with optional
  bounded WriteLease upgrade enforced by ArchitectReadOnlyGate.
- Kernel VFS vault masking (--ro-bind /dev/null over vault.aes256gcm & .vault.key).
- Full LAN (eth0 / tailscale0 / localhost) + Internet HTTPS access (--share-net, net_fetch, web_search).
"""

import errno
import fcntl
import hashlib
import html as html_lib
import ipaddress
import json
import os
import queue
import re
import signal
import socket
import stat
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import agent_pen
from .config import GemmaOSConfig
from .hotline import DeliveryJournal
from .unix_paths import _short_unix_socket_addr
from .gates import ArchitectReadOnlyGate, GateViolationError, StorageBoundaryGate, WriteLease
from .vault import scrub_potential_secrets
from .wakeword import make_background_yield_preexec

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCED_TOOL_RE = re.compile(r"```(?:tool_call|json)?\s*(\{\s*\"tool\"\s*:.*?\})\s*```", re.DOTALL)
_DDG_LINK_RE = re.compile(
    r"<a[^>]+href=['\"](?P<href>[^'\"]+)['\"][^>]*class=['\"][^'\"]*result-link[^'\"]*['\"][^>]*>(?P<title>.*?)</a>"
    r"|<a[^>]+class=['\"][^'\"]*result-link[^'\"]*['\"][^>]*href=['\"](?P<href2>[^'\"]+)['\"][^>]*>(?P<title2>.*?)</a>",
    re.DOTALL | re.IGNORECASE,
)
_DDG_SNIPPET_RE = re.compile(
    r"<td[^>]+class=['\"][^'\"]*result-snippet[^'\"]*['\"][^>]*>(.*?)</td>",
    re.DOTALL | re.IGNORECASE,
)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_MULTI_WS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")

_FORBIDDEN_REPO_TOKENS = (
    "vault.aes256gcm",
    ".vault.key",
    "gos.sock",
    "codex_home_backup",
)


class _ReadableHtmlExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-clean-text extractor (strips script/style/noscript)."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "header", "footer", "li", "tr", "br", "h1", "h2", "h3", "h4"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_clean_text(self) -> str:
        joined = "".join(self._chunks)
        lines = [_MULTI_WS_RE.sub(" ", ln).strip() for ln in joined.splitlines()]
        compact = "\n".join(ln for ln in lines if ln)
        return _MULTI_NL_RE.sub("\n\n", compact).strip()


def html_to_clean_text(raw_html: str) -> str:
    parser = _ReadableHtmlExtractor()
    try:
        parser.feed(raw_html)
        parser.close()
        extracted = parser.get_clean_text()
        if extracted:
            return extracted
    except Exception:
        pass
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    cleaned = html_lib.unescape(_HTML_TAG_STRIP_RE.sub(" ", cleaned))
    return _MULTI_WS_RE.sub(" ", cleaned).strip()


def _truncate_and_scrub(text: str, limit: int) -> str:
    safe = scrub_potential_secrets(text or "")
    if len(safe) <= limit:
        return safe
    return safe[:limit] + f"\n...[truncated {len(safe) - limit} chars]"


def append_sandbox_audit_log(cfg: GemmaOSConfig, message: str) -> None:
    gate = StorageBoundaryGate(cfg)
    os.makedirs(cfg.log_dir, exist_ok=True)
    log_path = os.path.join(cfg.log_dir, "sandbox.log")
    gate.assert_allowed_storage_path(log_path, purpose="sandbox audit log")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    safe = scrub_potential_secrets(message.replace("\n", " ")[:420])
    try:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] [SANDBOX] {safe}\n")
    except OSError:
        pass


def drop_all_process_capabilities_best_effort() -> None:
    """Clears Linux ambient/effective/permitted/inheritable capabilities before exec'ing bwrap.

    When MasterOrchestrator runs under systemd `AmbientCapabilities=CAP_SYS_NICE` (used by the
    real-time voice daemon), unprivileged `/usr/bin/bwrap` refuses to start (`rc=1: Unexpected
    capabilities but not setuid`) unless all capabilities are dropped in the child preexec hook.
    """
    if os.name != "posix":
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        # PR_CAP_AMBIENT = 47, PR_CAP_AMBIENT_CLEAR_ALL = 4
        libc.prctl(47, 4, 0, 0, 0)

        class _CapHeader(ctypes.Structure):
            _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

        class _CapData(ctypes.Structure):
            _fields_ = [
                ("effective", ctypes.c_uint32),
                ("permitted", ctypes.c_uint32),
                ("inheritable", ctypes.c_uint32),
            ]

        # _LINUX_CAPABILITY_VERSION_3 = 0x20080522
        hdr = _CapHeader(0x20080522, 0)
        data = (_CapData * 2)()
        libc.capset(ctypes.byref(hdr), ctypes.byref(data))
    except Exception:
        pass


class GemmaBubblewrapSandbox:
    """Executes commands inside Gemma's isolated SSD-backed Linux Bubblewrap (bwrap) container."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        host_home_dir: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.storage_gate = StorageBoundaryGate(cfg)
        self.read_only_gate = ArchitectReadOnlyGate(cfg)
        self.host_home_dir = os.path.abspath(host_home_dir or os.path.expanduser("~"))

        self.storage_gate.assert_allowed_storage_path(cfg.sandbox_home_dir, purpose="Gemma sandbox /workspace")
        self.storage_gate.assert_allowed_storage_path(cfg.sandbox_tmp_dir, purpose="Gemma sandbox /tmp")
        os.makedirs(cfg.sandbox_home_dir, mode=0o700, exist_ok=True)
        os.makedirs(cfg.sandbox_tmp_dir, mode=0o700, exist_ok=True)

    def build_bwrap_argv(
        self,
        command: str,
        *,
        cwd: Optional[str] = None,
        write_lease: Optional[WriteLease] = None,
        share_net: Optional[bool] = None,
        expose_herdr: bool = True,
        acceptance: bool = False,
    ) -> Tuple[List[str], str]:
        if not os.path.isfile(self.cfg.bwrap_bin):
            raise FileNotFoundError(f"Bubblewrap binary not found at '{self.cfg.bwrap_bin}'")

        net_on = self.cfg.sandbox_net_enabled if share_net is None else bool(share_net)
        if net_on and not self.cfg.sandbox_net_enabled:
            raise GateViolationError("Sandbox network access is disabled by SANDBOX_NET_ENABLED=false")

        os.makedirs(self.cfg.sandbox_home_dir, mode=0o700, exist_ok=True)
        os.makedirs(self.cfg.sandbox_tmp_dir, mode=0o700, exist_ok=True)

        argv: List[str] = [
            self.cfg.bwrap_bin,
            "--die-with-parent",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--hostname",
            "gemma-sandbox",
            "--share-net" if net_on else "--unshare-net",
            "--ro-bind",
            "/usr",
            "/usr",
        ]

        for sys_node in ("/bin", "/sbin", "/lib", "/lib64"):
            if os.path.islink(sys_node):
                argv.extend(["--symlink", os.readlink(sys_node), sys_node])
            elif os.path.isdir(sys_node):
                argv.extend(["--ro-bind", sys_node, sys_node])

        argv.extend(
            [
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                # Transparent SSD redirection for /tmp and /var/tmp (never hits eMMC)
                "--bind",
                self.cfg.sandbox_tmp_dir,
                "/tmp",
                "--bind",
                self.cfg.sandbox_tmp_dir,
                "/var/tmp",
            ]
        )

        # Read-only DNS & TLS root certificates for LAN + HTTPS
        for etc_path in (
            "/etc/ssl",
            "/etc/ca-certificates",
            "/etc/pki",
            "/etc/alternatives",
            "/etc/hosts",
            "/etc/nsswitch.conf",
            "/etc/localtime",
            "/etc/passwd",
            "/etc/group",
        ):
            if os.path.exists(etc_path):
                argv.extend(["--ro-bind", os.path.realpath(etc_path), etc_path])

        if os.path.exists("/etc/resolv.conf"):
            resolv_real = os.path.realpath("/etc/resolv.conf")
            if os.path.isfile(resolv_real):
                argv.extend(["--ro-bind", resolv_real, "/etc/resolv.conf"])

        # Read-only SSD storage root (models, python toolchains, SSD repos)
        storage_real = os.path.realpath(self.cfg.storage_root)
        if acceptance:
            # Expose only the detached source and the installed Pulse runtime to untrusted tests.
            # The apparent SSD root is an empty, private directory on that same filesystem.
            checkout = self.storage_gate.assert_allowed_storage_path(cwd or "", "mount verification checkout")
            private_volume = os.path.join(os.path.dirname(self.cfg.sandbox_tmp_dir), "volume")
            os.makedirs(private_volume, mode=0o700, exist_ok=True)
            argv.extend(["--bind", private_volume, storage_real, "--ro-bind", checkout, checkout])
            pulse_bin = os.path.join(storage_real, "gemma-os", "bin", "gemma-pulse")
            if os.path.isfile(pulse_bin):
                argv.extend(["--ro-bind", pulse_bin, pulse_bin])
        elif os.path.isdir(storage_real):
            argv.extend(["--ro-bind", storage_real, storage_real])
            if os.path.abspath(self.cfg.storage_root) != storage_real and os.path.exists(self.cfg.storage_root):
                argv.extend(["--ro-bind", storage_real, os.path.abspath(self.cfg.storage_root)])

        # Read-only non-dot entries of /home/robot (repos & docs ONLY — zero ~/.ssh, ~/.gnupg, ~/.config, etc.)
        # Start with --tmpfs over host_home_dir so dotfiles remain hidden even if host_home_dir is under storage_root.
        if not acceptance and os.path.isdir(self.host_home_dir):
            home_real = os.path.realpath(self.host_home_dir)
            argv.extend(["--tmpfs", home_real])
            if self.host_home_dir != home_real:
                argv.extend(["--tmpfs", self.host_home_dir])
            for entry in sorted(os.listdir(self.host_home_dir)):
                if entry.startswith("."):
                    continue
                host_entry = os.path.join(self.host_home_dir, entry)
                real_entry = os.path.realpath(host_entry)
                if os.path.exists(real_entry):
                    argv.extend(["--ro-bind", real_entry, host_entry])

        # Mask sensitive data/credential directories with empty tmpfs BEFORE mounting Gemma's SSD workspace,
        # completely hiding vault.aes256gcm, .vault.key, gos.sock (blocking socket privilege escalation),
        # and external credential backups from the sandbox VFS!
        masked_dirs = {
            os.path.realpath(self.cfg.data_dir),
            os.path.join(storage_real, "gemma-os", "data"),
            os.path.join(storage_real, "dexter-work-20260912", "codex_home_backup"),
        }
        for secret_dir in sorted(masked_dirs) if not acceptance else ():
            if os.path.isdir(secret_dir):
                argv.extend(["--tmpfs", secret_dir])

        # Gemma's dedicated read-write SSD workspace (/workspace + full SSD paths)
        sb_home_real = os.path.realpath(self.cfg.sandbox_home_dir)
        sb_tmp_real = os.path.realpath(self.cfg.sandbox_tmp_dir)
        argv.extend(
            [
                "--bind",
                sb_home_real,
                "/workspace",
                "--bind",
                sb_home_real,
                sb_home_real,
                "--bind",
                sb_tmp_real,
                sb_tmp_real,
            ]
        )

        # Surgically expose ONLY local Herdr CLI + live Herdr UNIX socket directory so Gemma-Prime
        # can supervise and drive coding agents (agy, codex, claude) in Herdr without exposing
        # ~/.ssh, ~/.gnupg, ~/.claude, ~/.gemini, or any other host dot-directories!
        herdr_bin_host = os.path.join(self.host_home_dir, ".local", "bin", "herdr")
        herdr_cfg_host = os.path.join(self.host_home_dir, ".config", "herdr")
        has_herdr_bridge = False
        if expose_herdr and os.path.isfile(herdr_bin_host):
            herdr_bin_real = os.path.realpath(herdr_bin_host)
            argv.extend(
                [
                    "--ro-bind",
                    herdr_bin_real,
                    "/workspace/.local/bin/herdr",
                    "--ro-bind",
                    herdr_bin_real,
                    herdr_bin_host,
                ]
            )
        if expose_herdr and os.path.isdir(herdr_cfg_host):
            herdr_cfg_real = os.path.realpath(herdr_cfg_host)
            argv.extend(
                [
                    "--bind",
                    herdr_cfg_real,
                    herdr_cfg_host,
                    "--bind",
                    herdr_cfg_real,
                    "/workspace/.config/herdr",
                ]
            )
            has_herdr_bridge = True

        # Optional bounded WriteLease upgrade (validated deterministically at ArchitectReadOnlyGate)
        if write_lease is not None and write_lease.granted:
            for allowed in write_lease.allowed_paths:
                candidate = (
                    allowed
                    if os.path.isabs(allowed)
                    else os.path.join(write_lease.repo_root, allowed)
                )
                self.read_only_gate.assert_mutation_allowed(candidate, lease=write_lease)
                cand_real = os.path.realpath(candidate)
                if os.path.exists(cand_real):
                    argv.extend(["--bind", cand_real, cand_real])

        # Environment inside sandbox
        trainer_bin_dir = os.path.dirname(os.path.realpath(self.cfg.trainer_python_bin))
        path_parts = [
            p
            for p in (
                "/workspace/.local/bin",
                trainer_bin_dir if not acceptance else "",
                "/usr/local/sbin",
                "/usr/local/bin",
                "/usr/sbin",
                "/usr/bin",
                "/sbin",
                "/bin",
            )
            if p
        ]
        argv.extend(
            [
                "--setenv",
                "PATH",
                ":".join(path_parts),
                "--setenv",
                "HOME",
                "/workspace",
                "--setenv",
                "TMPDIR",
                "/tmp",
                "--setenv",
                "LANG",
                "C.UTF-8",
                "--setenv",
                "PYTHONDONTWRITEBYTECODE",
                "1",
                "--setenv",
                "GIT_TERMINAL_PROMPT",
                "0",
            ]
        )
        # Never export HERDR_ENV / HERDR_PANE_ID inside bwrap: setting HERDR_ENV=1 triggers
        # Herdr's anti-nesting check ("recursive descent denied. there is, in fact, such a thing as too much herdr.").
        for nested_herdr_var in (
            "HERDR_ENV",
            "HERDR_PANE_ID",
            "HERDR_TERMINAL_ID",
            "HERDR_TAB_ID",
            "HERDR_WORKSPACE_ID",
        ):
            if nested_herdr_var in os.environ:
                argv.extend(["--unsetenv", nested_herdr_var])
        if has_herdr_bridge:
            argv.extend(
                [
                    "--setenv",
                    "HERDR_CONFIG_PATH",
                    os.path.join(herdr_cfg_host, "config.toml"),
                ]
            )

        if acceptance:
            # These paths are private writable SSD binds, unlike the read-only storage root.
            argv.extend(["--setenv", "GEMMA_OS_STORAGE_ROOT", storage_real,
                         "--setenv", "GEMMA_OS_TMP_DIR", sb_tmp_real,
                         "--setenv", "TMPDIR", sb_tmp_real,
                         "--setenv", "GEMMA_OS_DATA_DIR", os.path.join(sb_tmp_real, "data"),
                         "--setenv", "GEMMA_OS_LOG_DIR", os.path.join(sb_tmp_real, "logs"),
                         "--setenv", "PYTHONPATH", "src",
                         "--setenv", "EXECUTIVE_PORT", "18090",
                         "--setenv", "STEWARD_PORT", "18091",
                         "--setenv", "XDG_CACHE_HOME", os.path.join(sb_tmp_real, "cache")])
        effective_cwd = "/workspace"
        if cwd:
            wanted = cwd.strip()
            if wanted in ("/workspace", "/tmp"):
                effective_cwd = wanted
            elif wanted.startswith("/workspace/") or wanted.startswith("/tmp/"):
                effective_cwd = wanted
            else:
                real_cwd = os.path.realpath(wanted)
                if os.path.isdir(wanted) and not self._contains_hidden_home_segment(wanted):
                    effective_cwd = wanted
                elif os.path.isdir(real_cwd) and not self._contains_hidden_home_segment(real_cwd):
                    effective_cwd = real_cwd

        argv.extend(["--chdir", effective_cwd, "/bin/bash", "-c", command])
        return argv, effective_cwd

    def _contains_hidden_home_segment(self, path: str) -> bool:
        abs_p = os.path.abspath(path)
        home_prefix = self.host_home_dir.rstrip(os.sep) + os.sep
        if abs_p.startswith(home_prefix):
            rel = abs_p[len(home_prefix) :]
            first = rel.split(os.sep, 1)[0]
            if first.startswith("."):
                return True
        return False

    def exec_command(
        self,
        command: str,
        *,
        cwd: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        write_lease: Optional[WriteLease] = None,
        share_net: Optional[bool] = None,
        expose_herdr: bool = True,
        acceptance: bool = False,
    ) -> Dict[str, Any]:
        """Executes a shell command inside Gemma's Bubblewrap sandbox and returns scrubbed results."""
        if not command or not command.strip():
            raise ValueError("Sandbox 'command' cannot be empty")

        eff_timeout = float(timeout_sec if timeout_sec is not None else self.cfg.sandbox_cmd_timeout_seconds)
        argv, eff_cwd = self.build_bwrap_argv(
            command,
            cwd=cwd,
            write_lease=write_lease,
            share_net=share_net,
            expose_herdr=expose_herdr,
            acceptance=acceptance,
        )
        clean_env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/workspace",
            "TMPDIR": "/tmp",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_TERMINAL_PROMPT": "0",
        }
        t0 = time.monotonic()
        timed_out = False
        bg_preexec = make_background_yield_preexec(self.cfg)

        def _bwrap_preexec() -> None:
            try:
                os.setsid()
            except OSError:
                pass
            if bg_preexec is not None:
                bg_preexec()
            drop_all_process_capabilities_best_effort()

        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            env=clean_env,
            preexec_fn=_bwrap_preexec if os.name == "posix" else None,
        )
        try:
            out_bytes, err_bytes = proc.communicate(timeout=eff_timeout)
            rc = int(proc.returncode if proc.returncode is not None else 0)
            raw_out = (out_bytes or b"").decode("utf-8", errors="replace")
            raw_err = (err_bytes or b"").decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                out_bytes, _ = proc.communicate(timeout=2.0)
            except Exception:
                out_bytes = b""
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
            raw_out = (out_bytes or b"").decode("utf-8", errors="replace")
            raw_err = f"Command timed out after {eff_timeout:.1f}s inside Bubblewrap sandbox."

        dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if acceptance:
            raw_out = raw_out[-self.cfg.sandbox_max_output_chars:]
            raw_err = raw_err[-(self.cfg.sandbox_max_output_chars // 2):]
        out_clean = _truncate_and_scrub(raw_out.strip(), self.cfg.sandbox_max_output_chars)
        err_clean = _truncate_and_scrub(raw_err.strip(), self.cfg.sandbox_max_output_chars // 2)

        append_sandbox_audit_log(
            self.cfg,
            f"bwrap exec rc={rc} ({dur_ms}ms) cwd={eff_cwd} cmd={command.strip()[:180]}",
        )
        return {
            "ok": rc == 0 and not timed_out,
            "return_code": rc,
            "timed_out": timed_out,
            "duration_ms": dur_ms,
            "cwd": eff_cwd,
            "sandbox_workspace": self.cfg.sandbox_home_dir,
            "sandbox_tmp": self.cfg.sandbox_tmp_dir,
            "stdout": out_clean,
            "stderr": err_clean,
        }


class SafeRepoReader:
    """Fast, secret-safe repository directory & file reader respecting sandbox boundaries."""

    def __init__(self, cfg: GemmaOSConfig, host_home_dir: Optional[str] = None) -> None:
        self.cfg = cfg
        self.host_home_dir = os.path.abspath(host_home_dir or os.path.expanduser("~"))

    def _assert_readable(self, target_path: str) -> str:
        raw = target_path.strip()
        if raw == "/workspace" or raw.startswith("/workspace/"):
            rel = raw[len("/workspace") :].lstrip("/")
            mapped = os.path.join(self.cfg.sandbox_home_dir, rel)
        elif raw == "/tmp" or raw.startswith("/tmp/"):
            rel = raw[len("/tmp") :].lstrip("/")
            mapped = os.path.join(self.cfg.sandbox_tmp_dir, rel)
        else:
            mapped = os.path.abspath(raw)

        real_p = os.path.realpath(mapped)
        for tok in _FORBIDDEN_REPO_TOKENS:
            if tok in os.path.basename(real_p) or tok in real_p.split(os.sep):
                raise GateViolationError(f"SafeRepoReader blocked protected credential path '{target_path}'")

        # Block hidden dotfiles/dotdirs inside host home (e.g., ~/.ssh, ~/.gnupg, ~/.config)
        for candidate in (os.path.abspath(mapped), real_p):
            home_prefix = self.host_home_dir.rstrip(os.sep) + os.sep
            if candidate.startswith(home_prefix):
                rel = candidate[len(home_prefix) :]
                first = rel.split(os.sep, 1)[0]
                if first.startswith("."):
                    raise GateViolationError(f"SafeRepoReader blocked hidden host dot-path '{target_path}'")

        if os.path.basename(real_p) == ".env":
            raise GateViolationError("SafeRepoReader blocked reading live '.env' file")

        return real_p

    def read_path(
        self,
        path: str,
        *,
        start_line: int = 1,
        end_line: int = 160,
    ) -> Dict[str, Any]:
        real_p = self._assert_readable(path)
        if not os.path.exists(real_p):
            return {"ok": False, "path": path, "error": f"Path not found: {path}"}

        if os.path.isdir(real_p):
            entries: List[str] = []
            for name in sorted(os.listdir(real_p))[:200]:
                if name in (".vault.key", "vault.aes256gcm", ".env"):
                    continue
                full = os.path.join(real_p, name)
                suffix = "/" if os.path.isdir(full) else ""
                entries.append(name + suffix)
            append_sandbox_audit_log(self.cfg, f"repo_read dir={path} ({len(entries)} entries)")
            return {
                "ok": True,
                "kind": "directory",
                "path": path,
                "entries": entries,
            }

        s_line = max(1, int(start_line))
        e_line = max(s_line, min(s_line + 250, int(end_line)))
        with open(real_p, "r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()
        sliced = all_lines[s_line - 1 : e_line]
        numbered = "".join(f"{idx}: {ln}" for idx, ln in enumerate(sliced, start=s_line))
        append_sandbox_audit_log(self.cfg, f"repo_read file={path} L{s_line}-{e_line}")
        return {
            "ok": True,
            "kind": "file",
            "path": path,
            "total_lines": len(all_lines),
            "start_line": s_line,
            "end_line": min(len(all_lines), e_line),
            "content": _truncate_and_scrub(numbered, self.cfg.sandbox_max_output_chars),
        }


HttpOpenerFn = Callable[[urllib.request.Request, float], Tuple[int, Dict[str, str], bytes]]


def _default_http_opener(req: urllib.request.Request, timeout_sec: float) -> Tuple[int, Dict[str, str], bytes]:
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read(512 * 1024)  # Cap raw download to 512 KiB
        return int(resp.status), headers, body


class SandboxNetworkClient:
    """Provides Gemma with LAN (192.168.*/10.*/100.*/localhost) & Internet HTTP/HTTPS + Web Search."""

    _ALLOWED_SCHEMES = ("http", "https")
    _DEFAULT_UA = "Mozilla/5.0 (X11; Ubuntu; Linux aarch64; rv:128.0) Gecko/20100101 Firefox/128.0 GemmaOS/0.1"

    def __init__(
        self,
        cfg: GemmaOSConfig,
        opener_fn: Optional[HttpOpenerFn] = None,
    ) -> None:
        self.cfg = cfg
        self._opener = opener_fn or _default_http_opener

    def _assert_net_allowed(self, url: str, method: str = "GET") -> urllib.parse.ParseResult:
        if not self.cfg.sandbox_net_enabled:
            raise GateViolationError("Network access is disabled by SANDBOX_NET_ENABLED=false")
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme.lower() not in self._ALLOWED_SCHEMES or not parsed.netloc:
            raise GateViolationError(
                f"SandboxNetworkClient rejected URL '{url}': only http:// and https:// URLs are permitted"
            )
        host = (parsed.hostname or "").strip().lower()
        port = parsed.port
        # Block cloud / link-local instance metadata SSRF endpoints
        if host in ("169.254.169.254", "metadata.google.internal", "100.100.100.200"):
            raise GateViolationError(f"SandboxNetworkClient blocked metadata SSRF host '{host}'")
        # Block mutating or admin SSRF calls against GemmaOS's own local control plane & model servers
        is_local_host = host in ("127.0.0.1", "localhost", "::1", "0.0.0.0") or host.endswith(".ts.net")
        if not is_local_host:
            try:
                ip_obj = ipaddress.ip_address(host)
                is_local_host = ip_obj.is_loopback or ip_obj in ipaddress.ip_network("100.64.0.0/10")
            except ValueError:
                pass
        protected_ports = {
            int(self.cfg.dashboard_port),
            int(self.cfg.executive_port),
            int(self.cfg.steward_port),
        }
        if is_local_host and port in protected_ports:
            verb = (method or "GET").strip().upper()
            low_path = (parsed.path or "").lower()
            if verb != "GET" or any(p in low_path for p in ("/api/vault", "/api/orchestrator", "/lora-adapters")):
                raise GateViolationError(
                    f"SandboxNetworkClient blocked control-plane SSRF request '{verb} {url}'"
                )
        return parsed

    def net_fetch(
        self,
        url: str,
        *,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        body: Optional[str] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        verb = (method or "GET").strip().upper()
        self._assert_net_allowed(url, method=verb)
        if verb not in ("GET", "POST", "HEAD"):
            raise ValueError(f"Unsupported HTTP method '{verb}'; expected GET, POST, or HEAD")

        req_headers = {"User-Agent": self._DEFAULT_UA, "Accept": "text/html,application/json,text/plain,*/*"}
        if headers:
            for k, v in headers.items():
                req_headers[str(k)] = str(v)

        data_bytes = body.encode("utf-8") if (body is not None and verb == "POST") else None
        req = urllib.request.Request(url.strip(), data=data_bytes, headers=req_headers, method=verb)
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.cfg.sandbox_net_timeout_seconds)

        t0 = time.monotonic()
        try:
            status, resp_headers, raw_bytes = self._opener(req, eff_timeout)
        except urllib.error.HTTPError as exc:
            err_body = exc.read(16384).decode("utf-8", errors="replace") if exc.fp else ""
            dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
            append_sandbox_audit_log(self.cfg, f"net_fetch HTTP {exc.code} ({dur_ms}ms) {verb} {url}")
            return {
                "ok": False,
                "url": url,
                "status_code": int(exc.code),
                "duration_ms": dur_ms,
                "error": f"HTTP {exc.code}: {exc.reason}",
                "content": _truncate_and_scrub(html_to_clean_text(err_body), self.cfg.sandbox_max_output_chars // 2),
            }
        except (OSError, urllib.error.URLError) as exc:
            dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
            append_sandbox_audit_log(self.cfg, f"net_fetch ERR ({dur_ms}ms) {verb} {url}: {exc}")
            return {
                "ok": False,
                "url": url,
                "status_code": 0,
                "duration_ms": dur_ms,
                "error": str(exc),
                "content": "",
            }

        dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
        ctype = resp_headers.get("content-type", "text/plain")
        decoded = raw_bytes.decode("utf-8", errors="replace")
        if "html" in ctype.lower() or decoded.lstrip().lower().startswith(("<!doctype html", "<html")):
            rendered = html_to_clean_text(decoded)
        else:
            rendered = decoded.strip()

        append_sandbox_audit_log(self.cfg, f"net_fetch {status} ({dur_ms}ms) {verb} {url}")
        return {
            "ok": 200 <= status < 400,
            "url": url,
            "status_code": status,
            "content_type": ctype,
            "duration_ms": dur_ms,
            "content": _truncate_and_scrub(rendered, self.cfg.sandbox_max_output_chars),
        }

    def web_search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self.cfg.sandbox_net_enabled:
            raise GateViolationError("Web search is disabled by SANDBOX_NET_ENABLED=false")
        q = (query or "").strip()
        if not q:
            raise ValueError("Search 'query' cannot be empty")
        limit = max(1, min(10, int(max_results)))
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.cfg.sandbox_net_timeout_seconds)

        # Primary zero-key engine: DuckDuckGo Lite POST
        results: List[Dict[str, str]] = []
        provider = "duckduckgo_lite"
        try:
            form = urllib.parse.urlencode({"q": q}).encode("utf-8")
            req = urllib.request.Request(
                "https://lite.duckduckgo.com/lite/",
                data=form,
                headers={
                    "User-Agent": self._DEFAULT_UA,
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Origin": "https://lite.duckduckgo.com",
                    "Referer": "https://lite.duckduckgo.com/",
                },
                method="POST",
            )
            status, _, raw_bytes = self._opener(req, eff_timeout)
            if status == 200:
                body = raw_bytes.decode("utf-8", errors="replace")
                links: List[Tuple[str, str]] = []
                for m in _DDG_LINK_RE.finditer(body):
                    href = html_lib.unescape(m.group("href") or m.group("href2") or "").strip()
                    title_raw = m.group("title") or m.group("title2") or ""
                    title = html_lib.unescape(_HTML_TAG_STRIP_RE.sub("", title_raw)).strip()
                    if href and title:
                        links.append((title, href))
                snippets = [
                    _MULTI_WS_RE.sub(" ", html_lib.unescape(_HTML_TAG_STRIP_RE.sub(" ", s))).strip()
                    for s in _DDG_SNIPPET_RE.findall(body)
                ]
                for idx, (title, href) in enumerate(links[:limit]):
                    results.append(
                        {
                            "title": scrub_potential_secrets(title),
                            "url": href,
                            "snippet": scrub_potential_secrets(snippets[idx] if idx < len(snippets) else ""),
                        }
                    )
        except (OSError, urllib.error.URLError):
            results = []

        # Automatic fallback: Wikipedia JSON Search API
        if not results:
            provider = "wikipedia_api"
            try:
                wiki_url = (
                    "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
                    f"&srlimit={limit}&srsearch={urllib.parse.quote(q)}"
                )
                wreq = urllib.request.Request(
                    wiki_url,
                    headers={"User-Agent": "GemmaOS/0.1 (https://github.com/alanchelmickjr/gemma-os)"},
                )
                wstatus, _, wbytes = self._opener(wreq, eff_timeout)
                if wstatus == 200:
                    wobj = json.loads(wbytes.decode("utf-8", errors="replace"))
                    for item in (wobj.get("query", {}).get("search") or [])[:limit]:
                        title = str(item.get("title") or "")
                        snippet = html_lib.unescape(_HTML_TAG_STRIP_RE.sub(" ", str(item.get("snippet") or ""))).strip()
                        results.append(
                            {
                                "title": title,
                                "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                                "snippet": snippet,
                            }
                        )
            except (OSError, urllib.error.URLError, ValueError):
                pass

        append_sandbox_audit_log(self.cfg, f"web_search provider={provider} hits={len(results)} q={q[:120]}")
        return {
            "ok": len(results) > 0,
            "query": q,
            "provider": provider,
            "results": results,
        }


def extract_executive_tool_call(model_output: str) -> Optional[Dict[str, Any]]:
    """Parses <tool_call>{"tool": "...", "args": {...}}</tool_call> or standalone tool JSON."""
    if not model_output:
        return None
    text = model_output.strip()

    for regex in (_TOOL_CALL_TAG_RE, _FENCED_TOOL_RE):
        match = regex.search(text)
        if match:
            try:
                parsed = json.loads(match.group(1))
                if isinstance(parsed, dict) and isinstance(parsed.get("tool"), str):
                    return {
                        "tool": parsed["tool"].strip(),
                        "args": parsed.get("args") if isinstance(parsed.get("args"), dict) else {},
                    }
            except json.JSONDecodeError:
                continue

    if text.startswith("{") and text.endswith("}") and '"tool"' in text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("tool"), str):
                return {
                    "tool": parsed["tool"].strip(),
                    "args": parsed.get("args") if isinstance(parsed.get("args"), dict) else {},
                }
        except json.JSONDecodeError:
            return None
    return None


class HerdrOrchestrationBridge:
    """Safe local Herdr socket-API client & Always-Answering White House Red Phone Hotline."""

    _FORBIDDEN_SUBCOMMANDS = ("stop", "kill", "close", "reset-keys", "update")
    _call_seq_lock = threading.Lock()
    _call_seq = 0

    @staticmethod
    def extract_clean_agent_reply_after_call_id(raw_pane_text: str, call_id: str, clean_msg: str, *, for_review=False) -> str:
        """Extracts only the newly rendered agent response after `[RED PHONE <call_id> FROM ...]`."""
        if not raw_pane_text or not call_id:
            return ""
        # Anchor strictly on the prompt header (`[RED PHONE <call_id> FROM `) so an agent answer
        # that quotes `call_id` inside its text never truncates the extracted reply.
        header_prefix = f"[RED PHONE {call_id} FROM "
        idx = raw_pane_text.rfind(header_prefix)
        if idx == -1:
            idx = raw_pane_text.rfind(f"[RED PHONE {call_id}")
        if idx == -1:
            return ""
        after_anchor = raw_pane_text[idx:]
        header_end = after_anchor.find("]")
        if header_end == -1 or not clean_msg.strip():
            return ""
        payload = after_anchor[header_end + 1:]
        # Terminal wrapping can split a long prompt anywhere, even inside a word.
        # Match the complete echoed request before treating later text as a reply.
        prompt_pattern = r"\s*" + r"\s*".join(re.escape(c) for c in clean_msg if not c.isspace())
        echoed_prompt = re.match(prompt_pattern, payload)
        if echoed_prompt is None:
            return ""
        lines = payload[echoed_prompt.end():].splitlines()

        cleaned_lines: List[str] = []
        chrome_prefixes = (
            "────",
            "════",
            "━━",
            "› Ask Codex",
            "← for agents",
            "⏵⏵ ",
            "⏸ plan mode",
            "✔ Update installed",
            "✻ Cooked for",
            "✻ Cogitated for",
            "✻ Worked for",
            "▸ Worked for",
            "? for shortcuts",
            "○ Thought for ",
            "● Ran ",
            "● Checked ",
            "● Explored ",
            "● Edited ",
            "● Created ",
            "● Read ",
            "● Running ",
            "○ Running ",
            "⣻ Running",
            "Press up to edit queued messages",
        )
        chrome_substrings = (
            "% context left",
            "task(s) · /tasks",
        )
        saw_divider_after_reply = False
        for ln in lines:
            s = ln.rstrip()
            st = s.strip()
            if not st:
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue
            if any(st.startswith(div) for div in ("────", "════", "━━")):
                if cleaned_lines:
                    saw_divider_after_reply = True
                continue
            # Stop at the start of any subsequent user/hotline prompt so later turns never bleed in
            if st.startswith(("> [RED PHONE ", "› [RED PHONE ", "❯ [RED PHONE ")):
                break
            if saw_divider_after_reply and st.startswith(("> ", "› ", "❯ ")):
                break
            if st in ("❯", "›", ">") or any(st.startswith(p) for p in chrome_prefixes):
                continue
            if any(sub in st for sub in chrome_substrings):
                continue
            if st.startswith(("GPT-5", "GPT-6", "Claude Opus", "auto · Gemini ")) and ("·" in st or "•" in st):
                continue
            saw_divider_after_reply = False
            cleaned_lines.append(s)
        cleaned = "\n".join(cleaned_lines).strip()
        return cleaned if for_review else cleaned[:2800]

    def __init__(self, cfg: GemmaOSConfig, host_home_dir: Optional[str] = None) -> None:
        self.cfg = cfg
        self.host_home_dir = os.path.abspath(host_home_dir or os.path.expanduser("~"))
        self.herdr_bin = os.path.join(self.host_home_dir, ".local", "bin", "herdr")
        self.herdr_cfg_dir = os.path.join(self.host_home_dir, ".config", "herdr")
        self._avail_cache_ts = 0.0
        self._avail_cache_val = False
        self._heal_lock = threading.Lock()
        self._allow_regular_file_socket_for_tests = False
        self.journal = DeliveryJournal(cfg)
        self.delivery_allowed = lambda caller, target, wire_msg="": True
        self.shutdown_spool = threading.Event()
        self._spool_lock = threading.Lock()
        self._spool_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._pending_spool_keys: Dict[Tuple[str, str], str] = {}
        self._spool_worker: Optional[threading.Thread] = None

    @property
    def red_phone_log_path(self) -> str:
        return os.path.join(self.cfg.data_dir, "red_phone_hotline.jsonl")

    @classmethod
    def next_call_id(cls) -> str:
        with cls._call_seq_lock:
            cls._call_seq += 1
            seq = cls._call_seq
        return f"RP-{time.time_ns()}-{seq:03d}"

    def record_red_phone_event(
        self,
        *,
        call_id: str,
        direction: str,
        caller: str,
        callee: str,
        message: str,
        reply: str = "",
        status: str = "ANSWERED",
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        gate = StorageBoundaryGate(self.cfg)
        os.makedirs(self.cfg.data_dir, exist_ok=True)
        gate.assert_allowed_storage_path(self.red_phone_log_path, purpose="write red_phone_hotline.jsonl")
        rec = {
            "timestamp_epoch": round(time.time(), 3),
            "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "call_id": call_id,
            "direction": direction,
            "caller": caller,
            "callee": callee,
            "status": status,
            "message": _truncate_and_scrub(message, 2400),
            "reply": _truncate_and_scrub(reply, 3200) if reply else "",
            "meta": meta or {},
        }
        line_bytes = (json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        try:
            fd = os.open(self.red_phone_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line_bytes)
            finally:
                os.close(fd)
        except OSError:
            pass

    def list_red_phone_history(self, limit: int = 15) -> List[Dict[str, Any]]:
        lim = max(1, min(100, int(limit)))
        if not os.path.isfile(self.red_phone_log_path):
            return []
        try:
            with open(self.red_phone_log_path, "r", encoding="utf-8", errors="replace") as fh:
                lines = [ln.strip() for ln in fh.readlines() if ln.strip()]
            out: List[Dict[str, Any]] = []
            for ln in lines[-lim:]:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    continue
            return out
        except OSError:
            return []

    _NESTED_HERDR_ENV_VARS = (
        "HERDR_ENV",
        "HERDR_PANE_ID",
        "HERDR_TERMINAL_ID",
        "HERDR_TAB_ID",
        "HERDR_WORKSPACE_ID",
    )

    def _build_clean_herdr_env(self) -> Dict[str, str]:
        """Builds a clean host environment for Herdr CLI/server without nested HERDR_ENV triggers."""
        env = dict(os.environ)
        for k in self._NESTED_HERDR_ENV_VARS:
            env.pop(k, None)
        env["HOME"] = self.host_home_dir
        cfg_toml = os.path.join(self.herdr_cfg_dir, "config.toml")
        if os.path.isfile(cfg_toml):
            env["HERDR_CONFIG_PATH"] = cfg_toml
        os.makedirs(self.cfg.tmp_dir, exist_ok=True)
        env["TMPDIR"] = self.cfg.tmp_dir
        return env

    @property
    def herdr_socket_path(self) -> str:
        return os.path.join(self.herdr_cfg_dir, "herdr.sock")

    def _probe_herdr_socket_detail(self) -> Tuple[bool, Optional[int], Optional[os.stat_result]]:
        sock_p = self.herdr_socket_path
        try:
            st = os.lstat(sock_p)
        except OSError as err:
            return False, err.errno, None
        if self._allow_regular_file_socket_for_tests and stat.S_ISREG(st.st_mode):
            return True, None, st
        if not stat.S_ISSOCK(st.st_mode):
            return False, errno.ENOTSOCK, st
        for attempt in range(2):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.4)
            try:
                with _short_unix_socket_addr(sock_p) as addr:
                    s.connect(addr)
                return True, None, st
            except OSError as err:
                if err.errno in (errno.EAGAIN, errno.EWOULDBLOCK) and attempt == 0:
                    time.sleep(0.05)
                    continue
                return False, err.errno, st
            finally:
                try:
                    s.close()
                except OSError:
                    pass
        return False, errno.EAGAIN, st

    def _probe_herdr_socket(self) -> bool:
        alive, _, _ = self._probe_herdr_socket_detail()
        return alive

    def is_available(self) -> bool:
        now = time.monotonic()
        if (now - self._avail_cache_ts) < 0.5:
            return self._avail_cache_val
        val = os.path.isfile(self.herdr_bin) and self._probe_herdr_socket()
        self._avail_cache_ts = now
        self._avail_cache_val = val
        return val

    def _run_herdr(self, sub_args: List[str], *, timeout_sec: float = 10.0) -> Tuple[int, str, str]:
        if not os.path.isfile(self.herdr_bin):
            return 127, "", f"Herdr binary not found at {self.herdr_bin}"
        if not sub_args:
            raise ValueError("Refusing bare `herdr` TUI invocation; pass an explicit subcommand")
        lowered = [s.strip().lower() for s in sub_args]
        if len(lowered) >= 2 and lowered[0] == "server" and lowered[1] == "stop":
            raise GateViolationError("HerdrOrchestrationBridge blocked `herdr server stop`")

        env = self._build_clean_herdr_env()
        proc = subprocess.run(
            [self.herdr_bin] + list(sub_args),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            env=env,
            timeout=timeout_sec,
            check=False,
        )
        return (
            int(proc.returncode),
            proc.stdout.decode("utf-8", errors="replace").strip(),
            proc.stderr.decode("utf-8", errors="replace").strip(),
        )

    def heal_server(self, *, timeout_sec: float = 6.0) -> Dict[str, Any]:
        """Host-side Herdr server crash recovery (serialized, outside bwrap, with HERDR_ENV stripped).

        Never stops or unlinks a live or permission-denied socket; unlinks `herdr.sock` ONLY when
        `ECONNREFUSED` is confirmed on a `S_ISSOCK` node and `(st_dev, st_ino)` matches immediately before unlink.
        """
        if not os.path.isfile(self.herdr_bin):
            return {
                "ok": False,
                "healed": False,
                "error": f"Herdr binary not found at {self.herdr_bin}",
            }
        os.makedirs(self.cfg.tmp_dir, exist_ok=True)
        heal_lock_path = os.path.join(self.cfg.tmp_dir, "herdr_heal.lock")
        StorageBoundaryGate(self.cfg).assert_allowed_storage_path(heal_lock_path, purpose="herdr_heal flock")
        with self._heal_lock:
            lock_fd = os.open(heal_lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                return self._heal_server_locked(timeout_sec=timeout_sec)
            finally:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)

    def _heal_server_locked(self, *, timeout_sec: float = 6.0) -> Dict[str, Any]:
        sock_p = self.herdr_socket_path
        self._avail_cache_ts = 0.0
        alive, err_no, st_before = self._probe_herdr_socket_detail()
        if alive:
            rc_chk, _, err_chk = self._run_herdr(["status", "client"], timeout_sec=3.0)
            if rc_chk == 0:
                return {
                    "ok": True,
                    "healed": False,
                    "already_healthy": True,
                    "socket": sock_p,
                    "status": self.get_status(),
                }
            return {
                "ok": False,
                "healed": False,
                "already_healthy": False,
                "socket": sock_p,
                "error": (
                    f"Herdr socket {sock_p} accepted connection but `status client` returned rc={rc_chk} "
                    f"({err_chk[:160]}); refusing to spawn a duplicate `herdr server` over a live listener."
                ),
            }
        if err_no is None:
            # socket.timeout on Python 3.8 has err.errno == None -> server listen queue is busy, NOT dead!
            return {
                "ok": False,
                "healed": False,
                "socket": sock_p,
                "error": f"Timed out connecting to {sock_p}; refusing to spawn a duplicate `herdr server` over a busy listener.",
            }
        if err_no in (errno.EACCES, errno.EPERM):
            return {
                "ok": False,
                "healed": False,
                "socket": sock_p,
                "error": f"Permission error (errno={err_no}) probing {sock_p}; refusing to unlink potentially live socket.",
            }
        if err_no == errno.ENOTSOCK and st_before is not None:
            return {
                "ok": False,
                "healed": False,
                "socket": sock_p,
                "error": f"{sock_p} exists as a non-socket file; refusing automatic deletion.",
            }
        if err_no not in (errno.ENOENT, errno.ECONNREFUSED):
            return {
                "ok": False,
                "healed": False,
                "socket": sock_p,
                "error": f"Unexpected socket state (errno={err_no}) on {sock_p}; refusing unsafe server respawn.",
            }
        if st_before is not None and stat.S_ISSOCK(st_before.st_mode) and err_no == errno.ECONNREFUSED:
            try:
                st_now = os.lstat(sock_p)
                if (
                    stat.S_ISSOCK(st_now.st_mode)
                    and (st_now.st_dev, st_now.st_ino) == (st_before.st_dev, st_before.st_ino)
                ):
                    os.unlink(sock_p)
            except OSError:
                pass

        os.makedirs(self.cfg.log_dir, exist_ok=True)
        heal_log = os.path.join(self.cfg.log_dir, "herdr_heal.log")
        StorageBoundaryGate(self.cfg).assert_allowed_storage_path(heal_log, purpose="write herdr_heal.log")
        env = self._build_clean_herdr_env()
        log_fh = open(heal_log, "ab")
        try:
            proc = subprocess.Popen(
                [self.herdr_bin, "server"],
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                cwd=self.host_home_dir if os.path.isdir(self.host_home_dir) else None,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_fh.close()

        threading.Thread(target=proc.wait, name="herdr-child-reaper", daemon=True).start()
        deadline = time.monotonic() + max(1.0, min(15.0, float(timeout_sec)))
        recovered = False
        while time.monotonic() < deadline:
            self._avail_cache_ts = 0.0
            if self.is_available():
                recovered = True
                break
            if proc.poll() is not None:
                break
            time.sleep(0.15)

        append_sandbox_audit_log(
            self.cfg,
            f"herdr_heal spawned_pid={proc.pid} recovered={recovered} log={heal_log}",
        )
        return {
            "ok": recovered,
            "healed": recovered,
            "already_healthy": False,
            "spawned_pid": proc.pid,
            "socket": sock_p,
            "heal_log": heal_log,
            "status": self.get_status() if recovered else None,
            "error": "" if recovered else f"Herdr server did not bind {sock_p} within {timeout_sec:.1f}s (check {heal_log})",
        }

    @property
    def pulse_control_path(self) -> str:
        return os.path.join(self.cfg.data_dir, "pulse_control.json")

    @property
    def herdr_agents_registry_path(self) -> str:
        return os.path.join(self.cfg.data_dir, "herdr_agents.json")

    @staticmethod
    def normalize_target_permissions(loaded: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        defaults: Dict[str, Any] = {
            "schema_version": 2,
            "armed": False,
            "paused": False,
            "agy_enabled": True,
            "codex_enabled": True,
            "claude_enabled": True,
            "allowed_tab_labels": ["agy", "codex", "claude"],
            "mail_mode": "DRAFT_OUTBOX",
        }
        if not isinstance(loaded, dict):
            return defaults
        raw = dict(loaded)
        if "codex_enabled" not in raw and "app_o_matic_enabled" in raw:
            raw["codex_enabled"] = bool(raw["app_o_matic_enabled"])
        has_explicit_labels = isinstance(raw.get("allowed_tab_labels"), list)
        explicit_labels = (
            [str(x).strip().lower() for x in raw["allowed_tab_labels"] if str(x).strip()]
            if has_explicit_labels
            else None
        )
        try:
            schema_ver = int(float(raw.get("schema_version") or 1))
        except (TypeError, ValueError):
            schema_ver = 1
        # Migrate legacy v1 default ["agent 0", "app-o-matic"] -> ["agy", "codex", "claude"]
        # while preserving narrowed 1-tab lists (e.g. ["agent 0"] -> ["agy"] without adding claude).
        if schema_ver < 2 and explicit_labels is not None:
            legacy_set = set(explicit_labels)
            if legacy_set and legacy_set.issubset({"agent 0", "app-o-matic", "appomatic"}):
                had_both_v1_defaults = ("agent 0" in legacy_set) and bool(legacy_set & {"app-o-matic", "appomatic"})
                migrated: List[str] = []
                if "agent 0" in legacy_set:
                    migrated.append("agy")
                if legacy_set & {"app-o-matic", "appomatic"}:
                    migrated.append("codex")
                if had_both_v1_defaults and bool(raw.get("claude_enabled", True)):
                    migrated.append("claude")
                explicit_labels = migrated
        defaults.update(raw)
        defaults["schema_version"] = 2
        if explicit_labels is not None:
            # Respect explicit empty allowlist `[]` as zero tabs permitted (fail-closed!)
            defaults["allowed_tab_labels"] = explicit_labels
        return defaults

    def load_target_permissions(self) -> Dict[str, Any]:
        loaded: Optional[Dict[str, Any]] = None
        if os.path.isfile(self.pulse_control_path):
            try:
                with open(self.pulse_control_path, "r", encoding="utf-8") as fh:
                    obj = json.load(fh)
                if isinstance(obj, dict):
                    loaded = obj
            except (OSError, ValueError):
                pass
        return self.normalize_target_permissions(loaded)

    @staticmethod
    def _allowed_label_set(perms: Dict[str, Any]) -> set:
        if "allowed_tab_labels" not in perms:
            return {"agy", "codex", "claude"}
        raw_list = perms.get("allowed_tab_labels")
        if isinstance(raw_list, list):
            return {str(x).strip().lower() for x in raw_list if str(x).strip()}
        # Fail-closed if hand-edited to a malformed non-list (e.g. string or null)
        return set()

    @classmethod
    def _is_tab_label_permitted(cls, tab_label: str, allowed_labels: set) -> bool:
        t_lbl = (tab_label or "").strip().lower()
        return bool(t_lbl and t_lbl in allowed_labels)

    def _sync_herdr_agents_registry(
        self,
        agents: List[Dict[str, Any]],
        tabs: List[Dict[str, Any]],
        allowed_labels: set,
    ) -> None:
        """Mirrors live Herdr tabs & agents dynamically into 0600 SSD data/herdr_agents.json."""
        try:
            reg_path = self.herdr_agents_registry_path
            StorageBoundaryGate(self.cfg).assert_allowed_storage_path(
                reg_path, purpose="mirror dynamic Herdr tabs & agents on SSD"
            )
            os.makedirs(os.path.dirname(reg_path), exist_ok=True)
            mirrored = []
            for ag in agents:
                lbl = str(ag.get("tab_label") or "").strip()
                mirrored.append(
                    {
                        "tab_id": str(ag.get("tab_id") or ""),
                        "pane_id": str(ag.get("pane_id") or ""),
                        "label": lbl,
                        "agent": str(ag.get("agent") or ""),
                        "status": str(ag.get("agent_status") or "unknown").lower(),
                        "gemma_permitted": bool(ag.get("permitted_for_gemma")),
                        "notify_operator": True,
                    }
                )
            payload = {
                "schema_version": 1,
                "updated_at_epoch": round(time.time(), 3),
                "herdr_socket": self.herdr_socket_path,
                "allowed_tab_labels": sorted(allowed_labels),
                "tab_count": len(tabs),
                "agents": mirrored,
            }
            tmp_p = f"{reg_path}.{os.getpid()}.tmp"
            fd_r = os.open(tmp_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd_r, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            finally:
                os.close(fd_r)
            os.replace(tmp_p, reg_path)
        except Exception:
            pass

    def get_status(self) -> Dict[str, Any]:
        """Lists live Herdr workspaces, tabs/panes, and recognized coding agents with fail-closed tab isolation."""
        if not self.is_available():
            return {
                "ok": False,
                "available": False,
                "herdr_bin": self.herdr_bin,
                "socket": self.herdr_socket_path,
                "hint": "Call `herdr_heal` to recover the host Herdr server outside bwrap.",
                "error": "Herdr server socket not active",
            }
        rc_v, out_v, _ = self._run_herdr(["status", "client"], timeout_sec=4.0)
        rc_a, out_a, err_a = self._run_herdr(["agent", "list"], timeout_sec=5.0)
        rc_t, out_t, err_t = self._run_herdr(["tab", "list"], timeout_sec=5.0)
        rc_w, out_w, _ = self._run_herdr(["workspace", "list"], timeout_sec=5.0)
        rc_p, out_p, _ = self._run_herdr(["pane", "list"], timeout_sec=5.0)

        agents: List[Dict[str, Any]] = []
        tabs: List[Dict[str, Any]] = []
        workspaces: List[Dict[str, Any]] = []
        panes: List[Dict[str, Any]] = []
        tab_list_parsed = False
        try:
            if rc_a == 0 and out_a:
                agents = list((json.loads(out_a).get("result") or {}).get("agents") or [])
        except ValueError:
            pass
        try:
            if rc_t == 0 and out_t:
                t_obj = json.loads(out_t).get("result") or {}
                if isinstance(t_obj.get("tabs"), list):
                    tabs = list(t_obj["tabs"])
                    tab_list_parsed = True
        except ValueError:
            pass
        try:
            if rc_w == 0 and out_w:
                workspaces = list((json.loads(out_w).get("result") or {}).get("workspaces") or [])
        except ValueError:
            pass
        try:
            if rc_p == 0 and out_p:
                panes = list((json.loads(out_p).get("result") or {}).get("panes") or [])
        except ValueError:
            pass

        tab_labels_by_id = {
            str(tb.get("tab_id")): str(tb.get("label") or "")
            for tb in tabs
            if isinstance(tb, dict) and tb.get("tab_id")
        }
        tab_discovery_ok = bool(tab_list_parsed and tab_labels_by_id)
        perms = self.load_target_permissions()
        allowed_labels = self._allowed_label_set(perms)

        for ag in agents:
            t_lbl = tab_labels_by_id.get(str(ag.get("tab_id") or ""), str(ag.get("tab_label") or ""))
            ag["tab_label"] = t_lbl
            ag["permitted_for_gemma"] = bool(tab_discovery_ok and str(ag.get("tab_id")) in tab_labels_by_id
                                             and self._is_tab_label_permitted(t_lbl, allowed_labels))
        for pn in panes:
            t_lbl = tab_labels_by_id.get(str(pn.get("tab_id") or ""), str(pn.get("tab_label") or ""))
            pn["tab_label"] = t_lbl
            pn["permitted_for_gemma"] = bool(tab_discovery_ok and self._is_tab_label_permitted(t_lbl, allowed_labels))

        if tab_discovery_ok:
            self._sync_herdr_agents_registry(agents, tabs, allowed_labels)

        client_info: Dict[str, str] = {}
        if rc_v == 0 and out_v:
            for ln in out_v.splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    client_info[k.strip()] = v.strip()

        append_sandbox_audit_log(self.cfg, f"herdr_status agents={len(agents)} tabs={len(tabs)} workspaces={len(workspaces)}")
        return {
            "ok": rc_a == 0 and rc_t == 0,
            "available": True,
            "tab_discovery_ok": tab_discovery_ok,
            "client": client_info,
            "agents": agents,
            "tabs": tabs,
            "workspaces": workspaces,
            "panes": panes,
            "allowed_tab_labels": sorted(allowed_labels),
            "error": (err_a or err_t) if (rc_a != 0 or rc_t != 0) else "",
        }

    def _assert_pane_permitted(
        self,
        pane_id: str,
        ag_info: Optional[Dict[str, Any]],
        *,
        tab_discovery_ok: bool,
        perms: Dict[str, Any],
    ) -> None:
        if not tab_discovery_ok:
            raise GateViolationError(
                f"HerdrOrchestrationBridge FAIL-CLOSED on pane '{pane_id}': Herdr tab discovery failed or returned no tabs."
            )
        allowed_labels = self._allowed_label_set(perms)
        t_lbl = str((ag_info or {}).get("tab_label") or "").strip().lower()
        ag_kind = str((ag_info or {}).get("agent") or "").strip().lower()

        if not self._is_tab_label_permitted(t_lbl, allowed_labels):
            raise GateViolationError(
                f"HerdrOrchestrationBridge BLOCKED access to protected pane '{pane_id}' "
                f"(tab='{t_lbl or 'unlisted'}'); only operator-approved tabs {sorted(allowed_labels)} are permitted."
            )
        if (t_lbl in ("agy", "agent 0") or ag_kind == "agy") and not bool(perms.get("agy_enabled", True)):
            raise GateViolationError("Operator disabled 'agy' access in Command Deck Autonomy Switchboard.")
        if (t_lbl in ("codex", "app-o-matic", "appomatic") or ag_kind == "codex") and not bool(
            perms.get("codex_enabled", True)
        ):
            raise GateViolationError("Operator disabled 'codex' access in Command Deck Autonomy Switchboard.")
        if (t_lbl == "claude" or ag_kind == "claude") and not bool(perms.get("claude_enabled", True)):
            raise GateViolationError("Operator disabled 'claude' access in Command Deck Autonomy Switchboard.")

    def resolve_target(self, target: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Resolves any operator-permitted Herdr tab dynamically (fail-closed on private/unlisted tabs)."""
        wanted = (target or "").strip()
        if not wanted:
            raise ValueError("'target' (Herdr tab name or agent alias) is required")
        st = self.get_status()
        if not st.get("available"):
            raise GateViolationError("Herdr server socket is offline; call `herdr_heal` first.")
        tab_discovery_ok = bool(st.get("tab_discovery_ok"))
        if not tab_discovery_ok:
            raise GateViolationError(
                f"HerdrOrchestrationBridge FAIL-CLOSED resolving '{wanted}': tab list unavailable or empty."
            )
        agents = st.get("agents") or []
        panes = st.get("panes") or []
        perms = self.load_target_permissions()
        allowed_labels = self._allowed_label_set(perms)
        wanted_low = wanted.lower()

        if wanted_low.startswith("skill:"):
            chosen = agent_pen.resolve(perms, wanted_low[6:], agents)
            self._assert_pane_permitted(chosen["pane_id"], chosen,
                                        tab_discovery_ok=tab_discovery_ok, perms=perms)
            return chosen["pane_id"], chosen

        # 1. Dynamic exact tab_label match for ANY operator-permitted tab name (zero hardcoded names required!)
        exact_tab_matches = [
            ag
            for ag in agents
            if str(ag.get("tab_label") or "").strip().lower() == wanted_low
            and self._is_tab_label_permitted(wanted_low, allowed_labels)
        ]
        if len(exact_tab_matches) > 1:
            raise GateViolationError("Multiple agents share this label. Give each tab a unique label")
        if exact_tab_matches:
            chosen_exact = exact_tab_matches[0]
            self._assert_pane_permitted(
                str(chosen_exact["pane_id"]), chosen_exact, tab_discovery_ok=tab_discovery_ok, perms=perms
            )
            return str(chosen_exact["pane_id"]), chosen_exact
        for pn in panes:
            if str(pn.get("tab_label") or "").strip().lower() == wanted_low and self._is_tab_label_permitted(
                wanted_low, allowed_labels
            ):
                self._assert_pane_permitted(str(pn["pane_id"]), pn, tab_discovery_ok=tab_discovery_ok, perms=perms)
                return str(pn["pane_id"]), None

        # 2. Agent-runtime aliases ('antigravity'->agy runtime, 'chatgpt'->codex runtime, 'claude-code'->claude runtime)
        if wanted_low in ("agy", "antigravity", "agy@herdr", "agent 0", "agent0", "gemini"):
            if not bool(perms.get("agy_enabled", True)):
                raise GateViolationError("Operator disabled 'agy' access in Command Deck Autonomy Switchboard.")
            by_tab = [
                ag
                for ag in agents
                if self._is_tab_label_permitted(str(ag.get("tab_label") or ""), allowed_labels)
                and (
                    str(ag.get("tab_label") or "").strip().lower() in ("agy", "agent 0")
                    or str(ag.get("agent") or "").strip().lower() == "agy"
                )
            ]
            if by_tab:
                chosen = by_tab[0]
                self._assert_pane_permitted(str(chosen["pane_id"]), chosen, tab_discovery_ok=tab_discovery_ok, perms=perms)
                return str(chosen["pane_id"]), chosen
            raise GateViolationError(
                f"HerdrOrchestrationBridge BLOCKED target '{wanted}': no permitted 'agy' tab found in {sorted(allowed_labels)}."
            )

        if wanted_low in ("codex", "chatgpt", "chatgpt-ops", "mail", "app-o-matic", "appomatic", "app_o_matic"):
            if not bool(perms.get("codex_enabled", True)):
                raise GateViolationError("Operator disabled 'codex' access in Command Deck Autonomy Switchboard.")
            if wanted_low in ("app-o-matic", "appomatic", "app_o_matic") and "app-o-matic" in allowed_labels:
                by_codex_tab = [
                    ag
                    for ag in agents
                    if str(ag.get("tab_label") or "").strip().lower() in ({"app-o-matic", "appomatic"} & allowed_labels)
                ]
            else:
                by_codex_tab = [
                    ag
                    for ag in agents
                    if self._is_tab_label_permitted(str(ag.get("tab_label") or ""), allowed_labels)
                    and (
                        str(ag.get("tab_label") or "").strip().lower() == "codex"
                        or str(ag.get("agent") or "").strip().lower() == "codex"
                    )
                ]
            if by_codex_tab:
                chosen = by_codex_tab[0]
                self._assert_pane_permitted(str(chosen["pane_id"]), chosen, tab_discovery_ok=tab_discovery_ok, perms=perms)
                return str(chosen["pane_id"]), chosen
            raise GateViolationError(
                f"HerdrOrchestrationBridge BLOCKED target '{wanted}': no permitted 'codex' tab found in {sorted(allowed_labels)}."
            )

        if wanted_low in ("claude", "claude-code", "anthropic"):
            if not bool(perms.get("claude_enabled", True)):
                raise GateViolationError("Operator disabled 'claude' access in Command Deck Autonomy Switchboard.")
            by_claude_tab = [
                ag
                for ag in agents
                if self._is_tab_label_permitted(str(ag.get("tab_label") or ""), allowed_labels)
                and (
                    str(ag.get("tab_label") or "").strip().lower() == "claude"
                    or str(ag.get("agent") or "").strip().lower() == "claude"
                )
            ]
            if by_claude_tab:
                chosen_cl = by_claude_tab[0]
                self._assert_pane_permitted(str(chosen_cl["pane_id"]), chosen_cl, tab_discovery_ok=tab_discovery_ok, perms=perms)
                return str(chosen_cl["pane_id"]), chosen_cl
            raise GateViolationError(
                f"HerdrOrchestrationBridge BLOCKED target '{wanted}': no permitted 'claude' tab found in {sorted(allowed_labels)}."
            )

        # Exact pane_id or assigned agent_name match (still strictly fail-closed against allowed_tab_labels!)
        for ag in agents:
            if ag.get("pane_id") == wanted or ag.get("name") == wanted:
                self._assert_pane_permitted(str(ag["pane_id"]), ag, tab_discovery_ok=tab_discovery_ok, perms=perms)
                return str(ag["pane_id"]), ag
        for pn in panes:
            if pn.get("pane_id") == wanted:
                self._assert_pane_permitted(str(pn["pane_id"]), pn, tab_discovery_ok=tab_discovery_ok, perms=perms)
                return str(pn["pane_id"]), pn

        raise GateViolationError(
            f"HerdrOrchestrationBridge BLOCKED unknown or unapproved target '{wanted}'."
        )

    def collect_operator_herdr_preview(self, lines_per_pane: int = 16) -> Dict[str, Any]:
        """Operator-UI-only visible scrollback across ALL live Herdr tabs (Gemma tools remain fail-closed)."""
        hst = self.get_status()
        if not hst.get("available"):
            return {"ok": False, "panes": [], "error": str(hst.get("error") or "Herdr offline")}
        n_lines = max(6, min(40, int(lines_per_pane)))
        out_panes: List[Dict[str, Any]] = []
        for ag in (hst.get("agents") or []):
            pid = str(ag.get("pane_id") or "").strip()
            if not re.match(r"^w\d+:p\d+$", pid):
                continue
            rc, out, _ = self._run_herdr(["agent", "read", pid, "--source", "visible", "--lines", str(n_lines)], timeout_sec=4.0)
            txt = out
            try:
                parsed = json.loads(out)
                res_obj = parsed.get("result") or {}
                if isinstance(res_obj.get("text"), str):
                    txt = res_obj["text"]
                elif isinstance(res_obj.get("content"), str):
                    txt = res_obj["content"]
            except ValueError:
                pass
            out_panes.append(
                {
                    "pane_id": pid,
                    "label": str(ag.get("tab_label") or ag.get("agent") or "agent"),
                    "agent": str(ag.get("agent") or ""),
                    "status": str(ag.get("agent_status") or "idle").lower(),
                    "gemma_permitted": bool(ag.get("permitted_for_gemma")),
                    "output": _truncate_and_scrub(txt, 2400) if rc == 0 else "",
                }
            )
        return {"ok": True, "panes": out_panes}

    def read_output(self, target: str, *, lines: int = 80, source: str = "recent-unwrapped", for_review=False) -> Dict[str, Any]:
        """Reads recent unwrapped terminal output from an agent or pane in Herdr (auto-falls back to visible while working)."""
        pane_id, ag_info = self.resolve_target(target)
        n_lines = max(10, min(1200 if for_review else 300, int(lines)))
        src = source if source in ("visible", "recent", "recent-unwrapped", "detection") else "recent-unwrapped"
        if ag_info is not None:
            rc, out, err = self._run_herdr(
                ["agent", "read", pane_id, "--source", src, "--lines", str(n_lines)],
                timeout_sec=6.0,
            )
            if rc != 0 and src != "visible" and ("agent_not_idle" in (out + err) or "--source visible" in (out + err)):
                rc, out, err = self._run_herdr(
                    ["agent", "read", pane_id, "--source", "visible"],
                    timeout_sec=6.0,
                )
        else:
            pane_src = "recent-unwrapped" if src == "detection" else src
            rc, out, err = self._run_herdr(
                ["pane", "read", pane_id, "--source", pane_src, "--lines", str(n_lines)],
                timeout_sec=6.0,
            )

        text_out = out
        try:
            parsed = json.loads(out)
            res_obj = parsed.get("result") or {}
            if isinstance(res_obj.get("text"), str):
                text_out = res_obj["text"]
            elif isinstance(res_obj.get("content"), str):
                text_out = res_obj["content"]
            elif isinstance(res_obj.get("lines"), list):
                text_out = "\n".join(str(x) for x in res_obj["lines"])
        except ValueError:
            pass

        append_sandbox_audit_log(self.cfg, f"herdr_read target={target}->{pane_id} rc={rc} lines={n_lines}")
        return {
            "ok": rc == 0,
            "target": target,
            "pane_id": pane_id,
            "agent": ag_info.get("agent") if ag_info else None,
            "agent_status": ag_info.get("agent_status") if ag_info else None,
            "output": (scrub_potential_secrets(text_out[-96000:]) if for_review else
                       _truncate_and_scrub(text_out, self.cfg.sandbox_max_output_chars)),
            "error": _truncate_and_scrub(err, 800) if rc != 0 else "",
        }

    def prompt_agent(
        self,
        target: str,
        prompt: str,
        *,
        wait: bool = False,
        timeout_ms: int = 30000,
    ) -> Dict[str, Any]:
        """Sends a prompt directive to a Herdr agent pane when idle/done (refuses safely if blocked)."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("'prompt' cannot be empty for herdr_prompt")
        pane_id, ag_info = self.resolve_target(target)
        status_now = str((ag_info or {}).get("agent_status") or "unknown").lower()
        if status_now == "blocked":
            return {
                "ok": False,
                "pane_id": pane_id,
                "agent_status": status_now,
                "error": f"Agent in pane {pane_id} is currently 'blocked' on an interactive prompt/approval; inspect via herdr_read first.",
            }
        if status_now == "working":
            return {
                "ok": False,
                "pane_id": pane_id,
                "agent_status": status_now,
                "busy_working": True,
                "note": (
                    f"Agent in pane {pane_id} is actively 'working' on an in-flight turn. "
                    "Queue the task via `work_order_assign` (AGY_INBOX.md) or re-check `herdr_status` when it settles to idle/done."
                ),
            }

        cmd = ["agent", "prompt", pane_id, clean_prompt]
        eff_timeout = max(6.0, min(120.0, float(timeout_ms) / 1000.0 + 4.0))
        if wait:
            cmd.extend(["--wait", "--timeout", str(max(1000, min(110000, int(timeout_ms))))])
        rc, out, err = self._run_herdr(cmd, timeout_sec=eff_timeout)
        parsed_out: Any = out
        try:
            parsed_out = json.loads(out)
        except ValueError:
            pass
        append_sandbox_audit_log(
            self.cfg,
            f"herdr_prompt target={target}->{pane_id} rc={rc} wait={wait} prompt={clean_prompt[:90]}",
        )
        return {
            "ok": rc == 0,
            "target": target,
            "pane_id": pane_id,
            "previous_status": status_now,
            "response": parsed_out,
            "error": _truncate_and_scrub(err, 800) if rc != 0 else "",
        }

    def get_spool_summary(self) -> Dict[str, Any]:
        rows = self.journal.pending()
        pending = [r["call_id"] for r in rows if r["state"] == "QUEUED"]
        uncertain = [r["call_id"] for r in rows if r["state"] in ("SENDING", "UNCERTAIN")]
        return {"queued_count": len(pending), "queued_call_ids": pending[:6],
                "uncertain_call_ids": uncertain[:6]}

    def resume_spool(self, on_delivery):
        """Only the daemon restores durable calls. Uncertain sends can only resume watching."""
        for row in self.journal.pending():
            key = (row["caller"] + "->" + row["target"], row["fingerprint"])

            def resume(pane, cid, record=row):
                on_delivery(record, pane, cid)

            if row["state"] == "QUEUED":
                with self._spool_lock:
                    if key in self._pending_spool_keys:
                        continue
                    self._pending_spool_keys[key] = row["call_id"]
                    self._spool_queue.put(dict(row, dedup_key=key, on_delivered_cb=resume if row["watch"] else None))
                self._ensure_spool_worker()
            elif row["watch"] and row["pane"]:
                resume(row["pane"], row["call_id"])

    def _ensure_spool_worker(self) -> None:
        with self._spool_lock:
            if self._spool_worker is not None and self._spool_worker.is_alive():
                return
            self._spool_worker = threading.Thread(
                target=self._red_phone_spool_loop,
                name="gemma-red-phone-autodial",
                daemon=True,
            )
            self._spool_worker.start()

    def _red_phone_spool_loop(self) -> None:
        """Retry queued calls fairly; approval-blocked calls wait until the target is ready."""
        while True:
            try:
                item = self._spool_queue.get(timeout=2.0)
            except queue.Empty:
                # Pair retirement with _ensure_spool_worker so an enqueue during worker
                # exit cannot leave a call stranded behind a still-alive thread.
                with self._spool_lock:
                    if not self._spool_queue.empty():
                        continue
                    self._spool_worker = None
                    return
            try:
                target = str(item.get("target") or "agy")
                wire_msg = str(item.get("wire_message") or "")
                call_id = str(item.get("call_id") or "")
                eff_caller = str(item.get("caller") or "GEMMA-PRIME")
                dedup_key = item.get("dedup_key")
                on_deliv = item.get("on_delivered_cb")
                if self.shutdown_spool.is_set():
                    return
                st_now = "unknown"
                pane_id = ""
                try:
                    try:
                        allowed_now = self.delivery_allowed(eff_caller, target, wire_msg)
                    except TypeError:
                        allowed_now = self.delivery_allowed(eff_caller, target)
                    if allowed_now and self.is_available():
                        pane_id, ag_info = self.resolve_target(target)
                        st_now = str((ag_info or {}).get("agent_status") or "unknown").lower()
                except (GateViolationError, OSError, ValueError) as exc:
                    # Discovery can fail transiently; keep the call and re-check all
                    # operator permissions on the next pass, without injecting input.
                    append_sandbox_audit_log(self.cfg, f"red_phone spool waiting {call_id}: {exc}")
                if pane_id and st_now in ("idle", "done"):
                    if isinstance(dedup_key, tuple):
                        with self._spool_lock:
                            if self._pending_spool_keys.get(dedup_key) == call_id:
                                self._pending_spool_keys.pop(dedup_key, None)
                    if self.shutdown_spool.is_set() or not self.journal.claim(call_id, pane_id):
                        continue
                    # A command error may occur after delivery. Never replay an
                    # uncertain send automatically and risk running a task twice.
                    try:
                        rc, _, err = self._run_herdr(["agent", "prompt", pane_id, wire_msg], timeout_sec=12.0)
                    except (OSError, subprocess.SubprocessError) as exc:
                        rc, err = -1, str(exc)
                    self.journal.finish(call_id, "UNCERTAIN" if rc else
                                        "WAITING" if callable(on_deliv) else "CLOSED")
                    status = "DELIVERED_FROM_SPOOL" if rc == 0 else "SPOOL_DELIVERY_UNCONFIRMED"
                    self.record_red_phone_event(
                        call_id=call_id,
                        direction="GEMMA_TO_HERDR",
                        caller=eff_caller,
                        callee=f"{target} ({pane_id})",
                        message=wire_msg,
                        status=status,
                        meta={"error": _truncate_and_scrub(err, 600)} if rc else None,
                    )
                    append_sandbox_audit_log(self.cfg, f"red_phone spool {status} {call_id} -> {target} ({pane_id})")
                    if rc == 0 and callable(on_deliv):
                        try:
                            on_deliv(pane_id, call_id)
                            if eff_caller == "GEMMA-PULSE":
                                self.journal.finish(call_id, "CLOSED")
                        except Exception as exc:
                            append_sandbox_audit_log(self.cfg, f"Cannot resume {call_id}: {exc}")
                else:
                    # Unknown, busy and approval-blocked agents do not consume a delivery attempt.
                    self._spool_queue.put(item)
                    self.shutdown_spool.wait(1.5)
            finally:
                self._spool_queue.task_done()

    def call_red_phone(
        self,
        message: str,
        *,
        target: str = "agy",
        caller_label: str = "GEMMA-PRIME",
        wait_for_reply: bool = True,
        timeout_sec: float = 90.0,
        on_delivered_cb: Optional[Callable[[str, str], None]] = None,
        on_before_wait_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Dispatch a Red Phone call, or queue it while its target is busy or blocked.

        - If `agy` is `idle` or `done`: rings immediately, optionally waits for completion, and returns
          `agy`'s clean terminal response in a single tool call (no separate `herdr_read` step needed).
        - Working targets get a short settle window before queueing.
        - Blocked targets are queued without answering or bypassing their approval prompt.
        """
        clean_msg = scrub_potential_secrets((message or "").strip())
        if not clean_msg:
            raise ValueError("'message' cannot be empty for red_phone")
        call_id = self.next_call_id()
        eff_target = (target or "agy").strip() or "agy"
        eff_caller = _truncate_and_scrub((caller_label or "GEMMA-PRIME").strip() or "GEMMA-PRIME", 64)
        eff_timeout = max(6.0, min(180.0, float(timeout_sec)))
        wire_msg = f"[RED PHONE {call_id} FROM {eff_caller}] {clean_msg}"

        if not self.is_available():
            is_prod_data = os.path.realpath(self.cfg.data_dir) == os.path.realpath(
                os.path.join(self.cfg.storage_root, "gemma-os", "data")
            )
            if is_prod_data and os.path.isfile(self.herdr_bin):
                self.heal_server(timeout_sec=4.5)
        pane_id, ag_info = self.resolve_target(eff_target) if self.is_available() else ("", None)
        status_now = str((ag_info or {}).get("agent_status") or "unknown").lower()

        # If target is mid-turn ('working'), wait briefly inline for it to settle to idle/done
        if status_now == "working":
            settle_window = min(14.0, max(2.0, eff_timeout * 0.25)) if wait_for_reply else 1.5
            t_poll0 = time.monotonic()
            while (time.monotonic() - t_poll0) < settle_window:
                if should_abort is not None and should_abort():
                    break
                time.sleep(0.5)
                pane_id, ag_info = self.resolve_target(eff_target)
                status_now = str((ag_info or {}).get("agent_status") or "unknown").lower()
                if status_now != "working":
                    break

        # Claude Code v2.1+ collapses bracketed pastes >~360 chars into unsubmitted `[Pasted text #N]`.
        # Spill long/multiline Claude prompts onto a 0600 SSD file BEFORE either spooling or direct send!
        ag_kind_low = str((ag_info or {}).get("agent") or "").strip().lower()
        tab_lbl_low = str((ag_info or {}).get("tab_label") or "").strip().lower()
        echoed_clean_msg = clean_msg
        if (
            (ag_kind_low == "claude" or tab_lbl_low == "claude" or eff_target.lower() == "claude")
            and not self._allow_regular_file_socket_for_tests
            and (len(wire_msg) > 360 or "\n" in wire_msg)
        ):
            os.makedirs(self.cfg.tmp_dir, exist_ok=True)
            cl_prompt_path = os.path.join(self.cfg.tmp_dir, f"claude_hotline_{call_id}.md")
            StorageBoundaryGate(self.cfg).assert_allowed_storage_path(cl_prompt_path, purpose="spill long Claude prompt on SSD")
            fd_cl = os.open(cl_prompt_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd_cl, (wire_msg + "\n").encode("utf-8"))
            finally:
                os.close(fd_cl)
            echoed_clean_msg = f"Use your Read tool on {cl_prompt_path} and answer its request concisely in terminal."
            wire_msg = f"[RED PHONE {call_id} FROM {eff_caller}] {echoed_clean_msg}"

        queued = not pane_id or status_now not in ("idle", "done")
        delivery = "AUTO_QUEUED_WAITING_APPROVAL" if status_now == "blocked" else "AUTO_QUEUED_RINGS_ON_IDLE"
        msg_sha = hashlib.sha256(re.sub(r"\s+", " ", clean_msg).strip().lower().encode()).hexdigest()
        dedup_key = (eff_caller + "->" + eff_target, msg_sha)
        old = self.journal.reserve(call_id, eff_caller, eff_target, msg_sha, wire_msg, pane_id,
                                   queued, callable(on_delivered_cb))
        if old:
            return {"ok": True, "call_id": old["call_id"], "coalesced_into": old["call_id"],
                    "target": eff_target, "pane_id": old["pane"], "agent_status": status_now,
                    "answered": False, "queued": old["state"] == "QUEUED",
                    "delivery": delivery if old["state"] == "QUEUED" else old["state"],
                    "note": f"Existing request {old['call_id']} is {old['state']}. No duplicate sent."}
        if queued:
            # A terminal snapshot is optional; failure must not discard the request or leak a dedup key.
            try:
                snap = self.read_output(pane_id, lines=55) if pane_id else {}
            except Exception:
                snap = {}
            self.record_red_phone_event(
                call_id=call_id,
                direction="GEMMA_TO_HERDR",
                caller=eff_caller,
                callee=f"{eff_target} ({pane_id})",
                message=clean_msg,
                reply=snap.get("output", ""),
                status=delivery,
            )
            with self._spool_lock:
                self._pending_spool_keys[dedup_key] = call_id
                self._spool_queue.put(
                    {
                        "call_id": call_id,
                        "target": eff_target,
                        "caller": eff_caller,
                        "wire_message": wire_msg,
                        "dedup_key": dedup_key,
                        "on_delivered_cb": on_delivered_cb,
                    }
                )
            self._ensure_spool_worker()
            append_sandbox_audit_log(
                self.cfg, f"red_phone {call_id} -> {eff_target} ({pane_id}) status={status_now} ({delivery})"
            )
            return {
                "ok": True,
                "call_id": call_id,
                "target": eff_target,
                "pane_id": pane_id,
                "agent_status": status_now,
                "answered": False,
                "queued": True,
                "delivery": delivery,
                "echoed_clean_msg": echoed_clean_msg,
                "live_pane_tail": snap.get("output", ""),
                "note": (
                    f"{eff_target} ({pane_id}) is currently '{status_now}'; your Red Phone message {call_id} is "
                    "queued on SSD, not yet delivered or answered. "
                    "It will be sent when the agent reaches idle/done; any approval prompt must be resolved first."
                ),
            }

        if callable(on_before_wait_cb):
            try:
                on_before_wait_cb(
                    {
                        "call_id": call_id,
                        "target": eff_target,
                        "pane_id": pane_id,
                        "echoed_clean_msg": echoed_clean_msg,
                    }
                )
            except Exception:
                pass

        bound_run = getattr(self._run_herdr, "__func__", None)
        use_interruptible_wait = (
            wait_for_reply
            and should_abort is not None
            and bound_run is HerdrOrchestrationBridge._run_herdr
            and os.path.isfile(self.herdr_bin)
        )
        reply_tail = ""
        clean_reply = ""
        if use_interruptible_wait:
            # 1) Atomic prompt delivery without --wait (~15 ms), 2) settle + loop `agent wait` until
            # a correlated post-header reply actually exists (preventing pre-working false ANSWERED!).
            rc, out, err = self._run_herdr(["agent", "prompt", pane_id, wire_msg], timeout_sec=12.0)
            if rc == 0:
                wait_deadline = time.monotonic() + eff_timeout
                time.sleep(0.85)
                while True:
                    if (should_abort is not None and should_abort()) or time.monotonic() >= wait_deadline:
                        rc = 124
                        err = "timeout (interrupted in wait; background completion trigger active)"
                        break
                    rem_ms = max(2000, min(12000, int((wait_deadline - time.monotonic()) * 1000)))
                    env = self._build_clean_herdr_env()
                    wait_proc = subprocess.Popen(
                        [
                            self.herdr_bin,
                            "agent",
                            "wait",
                            pane_id,
                            "--until",
                            "idle",
                            "--until",
                            "done",
                            "--timeout",
                            str(rem_ms),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        stdin=subprocess.DEVNULL,
                        env=env,
                    )
                    aborted_slice = False
                    while wait_proc.poll() is None:
                        if (should_abort is not None and should_abort()) or time.monotonic() >= wait_deadline:
                            aborted_slice = True
                            try:
                                wait_proc.terminate()
                                wait_proc.wait(timeout=0.5)
                            except (OSError, subprocess.TimeoutExpired):
                                try:
                                    wait_proc.kill()
                                except OSError:
                                    pass
                            break
                        time.sleep(0.08)
                    wait_proc.communicate()
                    if aborted_slice:
                        rc = 124
                        err = "timeout (interrupted in wait; background completion trigger active)"
                        break
                    if wait_proc.returncode == 0:
                        snap_try = self.read_output(pane_id, lines=120)
                        cand_tail = str(snap_try.get("output") or "").strip()
                        cand_clean = self.extract_clean_agent_reply_after_call_id(
                            cand_tail, call_id, echoed_clean_msg
                        )
                        if cand_clean:
                            reply_tail = cand_tail
                            clean_reply = cand_clean
                            rc = 0
                            break
                        # Idle notification belonged to pre-prompt state; pause briefly & keep waiting!
                        time.sleep(0.6)
            status_tag = "ANSWERED" if (rc == 0 and bool(clean_reply)) else ("DELIVERED_AGENT_WORKING" if rc == 124 else "WAIT_TIMEOUT_STILL_WORKING")
            if rc == 124:
                rc = 0
        else:
            cmd = ["agent", "prompt", pane_id, wire_msg]
            if wait_for_reply:
                wait_ms = max(4000, min(175000, int((eff_timeout - 3.0) * 1000)))
                cmd.extend(["--wait", "--timeout", str(wait_ms)])
            rc, out, err = self._run_herdr(cmd, timeout_sec=eff_timeout + 3.0)
            snap_after = self.read_output(pane_id, lines=110) if rc == 0 and wait_for_reply else {"output": ""}
            reply_tail = str(snap_after.get("output") or "").strip()
            status_tag = "ANSWERED" if (rc == 0 and wait_for_reply) else ("DISPATCHED" if rc == 0 else "WAIT_TIMEOUT_STILL_WORKING")
            if rc != 0 and any(s in (err + out).lower() for s in ("timeout", "timed out")):
                reply_tail = ""
                rc = 0
                status_tag = "DELIVERED_AGENT_WORKING"
            clean_reply = (
                self.extract_clean_agent_reply_after_call_id(reply_tail, call_id, echoed_clean_msg)
                if (rc == 0 and status_tag == "ANSWERED" and reply_tail)
                else ""
            )
            if (
                status_tag == "ANSWERED"
                and not clean_reply
                and not self._allow_regular_file_socket_for_tests
            ):
                status_tag = "DELIVERED_AGENT_WORKING"

        self.journal.finish(call_id, "UNCERTAIN" if rc else
                            "WAITING" if callable(on_delivered_cb) and status_tag != "ANSWERED" else "CLOSED")
        self.record_red_phone_event(
            call_id=call_id,
            direction="GEMMA_TO_HERDR",
            caller=eff_caller,
            callee=f"{eff_target} ({pane_id})",
            message=clean_msg,
            reply=clean_reply or reply_tail,
            status=status_tag,
        )
        append_sandbox_audit_log(
            self.cfg, f"red_phone {call_id} -> {eff_target} ({pane_id}) status={status_tag}"
        )
        if rc == 0 and callable(on_delivered_cb):
            try:
                on_delivered_cb(pane_id, call_id)
                if eff_caller == "GEMMA-PULSE":
                    self.journal.finish(call_id, "CLOSED")
            except Exception as exc:
                append_sandbox_audit_log(self.cfg, f"Cannot resume {call_id}: {exc}")
        return {
            "ok": rc == 0,
            "call_id": call_id,
            "target": eff_target,
            "pane_id": pane_id,
            "answered": rc == 0 and status_tag == "ANSWERED",
            "delivery": status_tag,
            "echoed_clean_msg": echoed_clean_msg,
            "clean_reply": clean_reply,
            "reply_pane_tail": reply_tail,
            "error": _truncate_and_scrub(err, 600) if rc != 0 else "",
        }


class GemmaToolHarness:
    """Unified dispatcher equipping Gemma (26B-A4B) with Bubblewrap, Repo, PM Spine, Herdr, MCP & Web tools."""

    SUPPORTED_TOOLS = (
        "red_phone",
        "red_phone_history",
        "sandbox_exec",
        "repo_read",
        "symbol_outline",
        "code_search",
        "git_inspect",
        "net_fetch",
        "web_search",
        "herdr_status",
        "herdr_heal",
        "herdr_read",
        "herdr_prompt",
        "recurring_loop_list",
        "recurring_loop_upsert",
        "recurring_loop_toggle",
        "recurring_loop_run",
        "project_list",
        "task_list",
        "steward_research",
        "task_create",
        "task_update",
        "work_order_assign",
        "work_order_list",
        "work_order_review",
        "rule_add",
        "loop_close",
        "memory_store",
        "consolidate_day",
        "lora_status",
        "speak_aloud",
        "mcp_list",
        "mcp_call",
    )

    def __init__(
        self,
        cfg: GemmaOSConfig,
        *,
        sandbox: Optional[GemmaBubblewrapSandbox] = None,
        repo_reader: Optional[SafeRepoReader] = None,
        net_client: Optional[SandboxNetworkClient] = None,
        herdr_bridge: Optional[HerdrOrchestrationBridge] = None,
        project_spine: Optional[Any] = None,
        mcp_client: Optional[Any] = None,
        memory_graph: Optional[Any] = None,
        pulse_engine: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.sandbox = sandbox or GemmaBubblewrapSandbox(cfg)
        self.repo_reader = repo_reader or SafeRepoReader(cfg)
        self.net_client = net_client or SandboxNetworkClient(cfg)
        self.herdr_bridge = herdr_bridge or HerdrOrchestrationBridge(
            cfg, host_home_dir=self.sandbox.host_home_dir
        )
        self.project_spine = project_spine
        self.mcp_client = mcp_client
        self.memory_graph = memory_graph
        self.pulse_engine = pulse_engine
        self.async_completion_hook: Optional[Callable[[str, str, str, str, float], None]] = None
        self._active_tool_lock = threading.Lock()
        self._active_tool_state: Optional[Dict[str, Any]] = None

    def get_active_tool_state(self) -> Optional[Dict[str, Any]]:
        with self._active_tool_lock:
            if self._active_tool_state is None:
                return None
            snap = dict(self._active_tool_state)
        snap["elapsed_sec"] = round(max(0.0, time.time() - float(snap.get("started_epoch") or time.time())), 1)
        return snap

    def _set_active_tool_state(self, state: Optional[Dict[str, Any]]) -> None:
        with self._active_tool_lock:
            self._active_tool_state = state

    def _emit_inside_action_card(self, header_line: str, body_line: str, *, channel: str = "GEMMA_TO_AGY") -> None:
        """Streams Gemma-Prime's live inside tool actions & agent reads into #chatLog immediately."""
        if self.memory_graph is None:
            return
        try:
            self.memory_graph.append_dialogue_turn(
                user_text=scrub_potential_secrets(header_line)[:2600],
                reply_text=scrub_potential_secrets(body_line)[:2400],
                channel=channel,
            )
        except Exception:
            pass

    def execute_tool(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        write_lease: Optional[WriteLease] = None,
        should_abort: Optional[Callable[[], bool]] = None,
        emit_to_stream: bool = False,
        operator_text: str = "",
    ) -> Dict[str, Any]:
        import shlex

        name = (tool_name or "").strip()
        a = args or {}
        tgt_hint = str(a.get("target") or a.get("command") or a.get("query") or a.get("url") or a.get("title") or "")[:90]
        self._set_active_tool_state(
            {
                "tool": name,
                "detail": scrub_potential_secrets(tgt_hint),
                "started_epoch": time.time(),
            }
        )
        try:
            if name == "sandbox_exec":
                cmd_str = str(a.get("command") or "")
                sb_res = self.sandbox.exec_command(
                    cmd_str,
                    cwd=a.get("cwd"),
                    timeout_sec=float(a["timeout_sec"]) if "timeout_sec" in a else None,
                    write_lease=write_lease,
                )
                if emit_to_stream and cmd_str.strip():
                    out_snip = str(sb_res.get("stdout") or sb_res.get("stderr") or "").strip()[:500]
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • SANDBOX_EXEC] {cmd_str.strip()[:220]}",
                        f"rc={sb_res.get('return_code', '?')}" + (f"\n{out_snip}" if out_snip else ""),
                    )
                return sb_res
            if name == "repo_read":
                return self.repo_reader.read_path(
                    str(a.get("path") or "/workspace"),
                    start_line=int(a.get("start_line", 1)),
                    end_line=int(a.get("end_line", 160)),
                )
            if name == "symbol_outline":
                from .code_intel import extract_symbol_outline

                target = str(a.get("path") or "/home/robot/gemma-os/src").strip()
                res = extract_symbol_outline(
                    target,
                    assert_readable_fn=self.repo_reader._assert_readable,
                    max_files=int(a.get("max_files", 12)),
                )
                append_sandbox_audit_log(self.cfg, f"symbol_outline path={target} ok={res.get('ok')}")
                return res
            if name == "code_search":
                pattern = str(a.get("pattern") or "").strip()
                if not pattern:
                    raise ValueError("'pattern' is required for code_search")
                search_path = str(a.get("path") or "/home/robot/gemma-os").strip()
                self.repo_reader._assert_readable(search_path)
                cmd = (
                    "grep -rnI --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=node_modules "
                    f"-e {shlex.quote(pattern)} {shlex.quote(search_path)} | head -n 80"
                )
                return self.sandbox.exec_command(cmd, cwd="/workspace", share_net=False)
            if name == "git_inspect":
                repo_path = str(a.get("repo_path") or "/home/robot/gemma-os").strip()
                self.repo_reader._assert_readable(repo_path)
                act = str(a.get("action") or "status").strip().lower()
                git_map = {
                    "status": "status -sb",
                    "log": "log -n 10 --oneline --decorate",
                    "diff": "diff --stat",
                    "branches": "branch -a",
                }
                sub_git = git_map.get(act, "status -sb")
                return self.sandbox.exec_command(
                    f"git -C {shlex.quote(repo_path)} {sub_git}",
                    cwd=repo_path,
                    share_net=False,
                )
            if name == "net_fetch":
                u_str = str(a.get("url") or "")
                nf_res = self.net_client.net_fetch(
                    u_str,
                    method=str(a.get("method", "GET")),
                    headers=a.get("headers") if isinstance(a.get("headers"), dict) else None,
                    body=str(a["body"]) if "body" in a and a["body"] is not None else None,
                )
                if self.project_spine and str(a.get("method", "GET")).upper() == "GET":
                    nf_res["source_ref"] = self.project_spine.steward.record_document(nf_res)
                if emit_to_stream and u_str.strip():
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • NET_FETCH] {u_str.strip()[:220]}",
                        f"HTTP {nf_res.get('status_code', '?')} ({len(str(nf_res.get('text') or ''))} chars)",
                    )
                return nf_res
            if name == "web_search":
                q_str = str(a.get("query") or "")
                ws_res = self.net_client.web_search(
                    q_str,
                    max_results=int(a.get("max_results", 5)),
                )
                if emit_to_stream and q_str.strip():
                    hits = ws_res.get("results") or []
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • WEB_SEARCH] {q_str.strip()[:220]}",
                        f"{len(hits)} result(s)" + (f": {hits[0].get('title', '')[:140]}" if hits else ""),
                    )
                return ws_res
            if name == "red_phone":
                msg = str(a.get("message") or a.get("prompt") or "").strip()
                wait_flag = True if "wait_for_reply" not in a else bool(a.get("wait_for_reply"))
                tgt = ("skill:" + agent_pen.skill_name(a["skill"]) if a.get("skill")
                       else str(a.get("target") or "agy"))
                dispatch_ep = time.time()
                hook = self.async_completion_hook
                ready = threading.Event()
                pre_emitted = {"done": False}

                def _on_before_wait(info: Dict[str, Any]) -> None:
                    cid_now = str(info.get("call_id") or "RED_PHONE")
                    p_now = str(info.get("pane_id") or tgt)
                    self._set_active_tool_state(
                        {
                            "tool": "red_phone",
                            "detail": f"Waiting on {tgt} ({p_now}) • {cid_now}",
                            "started_epoch": dispatch_ep,
                        }
                    )
                    # Emit outbound purple box at 0 ms BEFORE `--wait` blocks so Alan sees inside comm live!
                    if self.memory_graph is not None and msg and not pre_emitted["done"]:
                        pre_emitted["done"] = True
                        self._emit_inside_action_card(
                            f"[{cid_now} -> {tgt}] {msg}",
                            (
                                f"Ringing {tgt} ({p_now}) — awaiting response..."
                                if wait_flag
                                else f"Dispatched {cid_now} to {tgt} ({p_now})."
                            ),
                            channel="GEMMA_TO_AGY",
                        )

                def _on_spool_delivered(deliv_pane: str, deliv_cid: str) -> None:
                    if threading.current_thread() is self.herdr_bridge._spool_worker and ready.wait(10) and callable(hook):
                        hook(deliv_pane, tgt, deliv_cid, watch_msg_box["txt"], time.time())

                watch_msg_box = {"txt": msg}
                rp_res = self.herdr_bridge.call_red_phone(
                    msg,
                    target=tgt,
                    wait_for_reply=wait_flag,
                    timeout_sec=float(a.get("timeout_sec", 90.0)),
                    on_delivered_cb=_on_spool_delivered if callable(hook) else None,
                    on_before_wait_cb=_on_before_wait if (self.memory_graph is not None and wait_flag) else None,
                    should_abort=should_abort,
                )
                watch_msg = str(rp_res.get("echoed_clean_msg") or msg)
                watch_msg_box["txt"] = watch_msg
                ready.set()
                if (
                    callable(hook)
                    and rp_res.get("ok")
                    and not rp_res.get("queued")
                    and not rp_res.get("coalesced_into")
                    and rp_res.get("pane_id")
                    and rp_res.get("delivery") in ("DELIVERED_AGENT_WORKING", "DISPATCHED")
                ):
                    # Event-driven completion trigger: Herdr `agent wait` wakes Gemma-Prime to process & report on idle/done!
                    hook(
                        str(rp_res["pane_id"]),
                        tgt,
                        str(rp_res.get("call_id") or "RED_PHONE"),
                        watch_msg,
                        dispatch_ep,
                    )
                    rp_res["completion_trigger_armed"] = True
                    rp_res["note"] = (
                        f"Delivered {rp_res.get('call_id')} to {tgt} ({rp_res.get('pane_id')}); "
                        "agent is actively working and an event-driven Herdr completion trigger will automatically "
                        "wake Gemma-Prime to process and report the reply the instant it finishes (do NOT re-send)."
                    )
                if self.memory_graph is not None and msg and not rp_res.get("coalesced_into"):
                    clean_ans = str(rp_res.get("clean_reply") or "").strip()
                    if pre_emitted["done"]:
                        if clean_ans:
                            self._emit_inside_action_card(
                                f"[{tgt.upper()}@HERDR REPLY -> {rp_res.get('call_id', 'RED_PHONE')}]\n{clean_ans}",
                                "",
                                channel="AGY_TO_GEMMA",
                            )
                        elif not rp_res.get("ok"):
                            self._emit_inside_action_card(
                                f"[{tgt.upper()}@HERDR DELIVERY FAULT -> {rp_res.get('call_id', 'RED_PHONE')}]",
                                str(rp_res.get("error") or "Herdr prompt failed")[:900],
                                channel="GEMMA_TO_AGY",
                            )
                    else:
                        if clean_ans:
                            ack_txt = clean_ans
                        elif rp_res.get("queued"):
                            ack_txt = str(
                                rp_res.get("note")
                                or f"Queued on {tgt} ({rp_res.get('pane_id')}) — rings automatically on idle ({rp_res.get('call_id')})."
                            ).strip()
                        else:
                            ack_txt = (
                                str(rp_res.get("note") or rp_res.get("error") or "").strip()
                                or f"Delivered ({rp_res.get('delivery', 'DISPATCHED')}) to {tgt} ({rp_res.get('pane_id') or 'herdr'})."
                            )
                        self._emit_inside_action_card(
                            f"[{rp_res.get('call_id', 'RED_PHONE')} -> {tgt}] {msg}",
                            ack_txt[:900],
                            channel="GEMMA_TO_AGY",
                        )
                return rp_res
            if name == "red_phone_history":
                return {
                    "ok": True,
                    "hotline_online": self.herdr_bridge.is_available(),
                    "calls": self.herdr_bridge.list_red_phone_history(limit=int(a.get("limit", 15))),
                }
            if name == "herdr_status":
                st_res = self.herdr_bridge.get_status()
                if emit_to_stream:
                    ag_summ = ", ".join(
                        f"{ag.get('tab_label') or ag.get('agent')}={ag.get('agent_status')}"
                        for ag in (st_res.get("agents") or [])
                    ) or "offline"
                    self._emit_inside_action_card(
                        "[GEMMA ACTION • HERDR_STATUS] Inspected live Herdr agent panes",
                        f"Agents: {ag_summ}",
                    )
                return st_res
            if name == "herdr_heal":
                heal_res = self.herdr_bridge.heal_server(timeout_sec=float(a.get("timeout_sec", 6.0)))
                if self.memory_graph is not None:
                    try:
                        self.memory_graph.append_dialogue_turn(
                            user_text="[HERDR HOST SELF-HEAL] Recovering headless Herdr server outside bwrap",
                            reply_text=(
                                f"Herdr already healthy ({heal_res.get('socket')})"
                                if heal_res.get("already_healthy")
                                else (
                                    f"Recovered host Herdr server (pid={heal_res.get('spawned_pid')})"
                                    if heal_res.get("ok")
                                    else str(heal_res.get("error") or "heal failed")
                                )
                            )[:600],
                            channel="GEMMA_TO_AGY",
                        )
                    except Exception:
                        pass
                return heal_res
            if name in ("recurring_loop_list", "recurring_loop_upsert", "recurring_loop_toggle", "recurring_loop_run"):
                if self.pulse_engine is None:
                    return {"ok": False, "error": "AutonomousPulseEngine not attached"}
                if name == "recurring_loop_list":
                    return {"ok": True, "recurring_loops": self.pulse_engine.list_recurring_loops()}
                if name == "recurring_loop_upsert":
                    lp = self.pulse_engine.upsert_recurring_loop(
                        loop_id=a.get("loop_id"),
                        title=str(a.get("title") or ""),
                        directive=str(a.get("directive") or ""),
                        target_agent=str(a.get("target_agent") or "codex"),
                        kind=str(a.get("kind") or "AGENT_RED_PHONE"),
                        interval_sec=int(a.get("interval_sec", 3600)),
                        enabled=True if "enabled" not in a else bool(a.get("enabled")),
                        created_by="GEMMA-PRIME",
                    )
                    return {"ok": True, "recurring_loop": lp}
                if name == "recurring_loop_toggle":
                    en_arg = None if "enabled" not in a or a["enabled"] is None else bool(a["enabled"])
                    lp = self.pulse_engine.toggle_recurring_loop(
                        str(a.get("loop_id") or "LOOP-MAIL-HOURLY"),
                        enabled=en_arg,
                    )
                    return {"ok": True, "recurring_loop": lp}
                if name == "recurring_loop_run":
                    return self.pulse_engine.fire_recurring_loop(
                        str(a.get("loop_id") or "LOOP-MAIL-HOURLY"),
                        force=True,
                    )
            if name == "herdr_read":
                tgt_rd = str(a.get("target") or "agy")
                rd_res = self.herdr_bridge.read_output(
                    tgt_rd,
                    lines=int(a.get("lines", 80)),
                    source=str(a.get("source") or "recent-unwrapped"),
                )
                if emit_to_stream:
                    tail_lines = [
                        ln.strip()
                        for ln in str(rd_res.get("output") or "").splitlines()
                        if ln.strip() and not ln.strip().startswith(("────", "════", "━━", "› Ask Codex", "? for shortcuts"))
                    ][-10:]
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • HERDR_READ -> {tgt_rd} ({rd_res.get('pane_id') or '?'})]",
                        "\n".join(tail_lines)[:750] or f"Status: {rd_res.get('agent_status') or 'empty'}",
                    )
                return rd_res
            if name == "herdr_prompt":
                tgt_hp = ("skill:" + agent_pen.skill_name(a["skill"]) if a.get("skill")
                          else str(a.get("target") or "agy"))
                p_hp = str(a.get("prompt") or "")
                hp_res = self.herdr_bridge.prompt_agent(
                    tgt_hp,
                    p_hp,
                    wait=bool(a.get("wait", False)),
                    timeout_ms=int(a.get("timeout_ms", 30000)),
                )
                if self.memory_graph is not None and p_hp.strip():
                    try:
                        self.memory_graph.append_dialogue_turn(
                            user_text=f"[HERDR_PROMPT -> {tgt_hp}] {p_hp.strip()}",
                            reply_text=(
                                f"Dispatched to {hp_res.get('pane_id', tgt_hp)}"
                                if hp_res.get("ok")
                                else str(hp_res.get("note") or hp_res.get("error") or "")
                            )[:600],
                            channel="GEMMA_TO_AGY",
                        )
                    except Exception:
                        pass
                return hp_res
            if name == "project_list":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                return {
                    "ok": True,
                    "projects": self.project_spine.list_projects(rescan=bool(a.get("rescan", False))),
                }
            if name == "project_upsert":
                raise GateViolationError("Project registration belongs to the operator or workspace scan")
            if name == "task_list":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                return {
                    "ok": True,
                    "tasks": self.project_spine.list_tasks(
                        project_id=a.get("project_id"),
                        state=a.get("state"),
                        include_done=bool(a.get("include_done", True)),
                    ),
                }
            if name == "steward_research":
                hits = self.project_spine.steward.find(a.get("quote"), a.get("project_id"), a.get("source_ref"))
                return {"ok": True, "status": "MATCH" if hits else "UNVERIFIED", "sources": hits}
            if name == "task_create":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                raw_deps = a.get("depends_on")
                if raw_deps is not None and not isinstance(raw_deps, list):
                    raise ValueError("depends_on must be an array")
                task = self.project_spine.create_task(
                    title=str(a.get("title") or ""),
                    project_id=a.get("project_id"),
                    parent_task_id=a.get("parent_task_id"),
                    depends_on=list(raw_deps) if isinstance(raw_deps, list) else None,
                    description=a.get("description"),
                    state=str(a.get("state") or "READY"),
                    priority=str(a.get("priority") or "P1_HIGH"),
                    assignee=str(a.get("assignee") or "GEMMA_26B"),
                    acceptance_check=a.get("acceptance_check"),
                    last_artifact=a.get("last_artifact") or a.get("artifact_or_commit"),
                    actor="GEMMA_26B",
                    source_ref=a.get("source_ref"),
                    decision_question=a.get("decision_question"),
                )
                append_sandbox_audit_log(self.cfg, f"task_create {task['task_id']} ({task['state']}): {task['title']}")
                if emit_to_stream:
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • SPINE TASK CREATED {task['task_id']}] {task['title']}",
                        f"State={task['state']} • Priority={task['priority']} • Assignee={task['assignee']}",
                    )
                return {"ok": True, "task": task}
            if name == "task_update":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                raw_deps_u = a.get("depends_on")
                if raw_deps_u is not None and not isinstance(raw_deps_u, list):
                    raise ValueError("depends_on must be an array")
                task = self.project_spine.update_task(
                    str(a.get("task_id") or ""),
                    state=a.get("state"),
                    priority=a.get("priority"),
                    assignee=a.get("assignee"),
                    project_id=a.get("project_id"),
                    parent_task_id=a.get("parent_task_id"),
                    depends_on=list(raw_deps_u) if isinstance(raw_deps_u, list) else None,
                    description=a.get("description"),
                    acceptance_check=a.get("acceptance_check"),
                    title=a.get("title"),
                    note=a.get("note"),
                    artifact_or_commit=a.get("artifact_or_commit"),
                    lease_token=a.get("lease_token"),
                    actor="GEMMA_26B",
                    source_ref=a.get("source_ref"),
                    decision_question=a.get("decision_question"),
                )
                append_sandbox_audit_log(self.cfg, f"task_update {task['task_id']} -> {task['state']}")
                if emit_to_stream:
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • SPINE TASK UPDATED {task['task_id']} -> {task['state']}] {task['title']}",
                        str(a.get("note") or f"Assignee={task['assignee']} • Priority={task['priority']}")[:500],
                    )
                return {"ok": True, "task": task}
            if name == "work_order_assign":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                allowed = a.get("allowed_paths")
                res = self.project_spine.assign_work_order(
                    objective=a.get("objective"),
                    task_id=a.get("task_id"),
                    title=a.get("title"),
                    project_id=a.get("project_id"),
                    allowed_paths=list(allowed) if isinstance(allowed, list) else None,
                    git_branch_required=a.get("git_branch_required"),
                    acceptance_check=a.get("acceptance_check"),
                    priority=str(a.get("priority") or "P1_HIGH"),
                    assigned_by="GEMMA-PRIME",
                )
                wo = res["work_order"]
                append_sandbox_audit_log(
                    self.cfg,
                    f"work_order_assign {wo['work_order_id']} ({wo['task_id']}) -> AGY_INBOX.md",
                )
                # Only the armed scheduler sends coding orders. Manual assignment just fills the inbox.
                if self.memory_graph is not None:
                    try:
                        self.memory_graph.append_dialogue_turn(
                            user_text=f"[WORK ORDER {wo['work_order_id']} ({wo['task_id']}) -> AGY@HERDR] {wo['objective'][:420]}",
                            reply_text=(
                                f"Queued in AGY_INBOX.md"
                                + (
                                    f" • Red Phone {res['red_phone_ring'].get('call_id')} ({res['red_phone_ring'].get('delivery')})"
                                    if res.get("red_phone_ring")
                                    else ""
                                )
                            ),
                            channel="GEMMA_TO_AGY",
                        )
                    except Exception:
                        pass
                return res
            if name == "work_order_list":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                return self.project_spine.list_work_orders(
                    status=a.get("status"),
                    include_approved=bool(a.get("include_approved", False)),
                )
            if name == "work_order_review":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                target_id = str(a.get("work_order_id") or a.get("task_id") or "").strip()
                res = self.project_spine.review_work_order(
                    target_id,
                    decision=str(a.get("decision") or "APPROVE"),
                    notes=str(a.get("notes") or ""),
                    reviewer="GEMMA-PRIME",
                    run_acceptance_check=bool(a.get("run_acceptance_check", False)),
                )
                append_sandbox_audit_log(
                    self.cfg,
                    f"work_order_review {target_id} -> approved={res.get('approved')}",
                )
                if self.memory_graph is not None:
                    verdict_str = "APPROVED" if res.get("approved") else "CHANGES_REQUESTED"
                    wo_obj = res.get("work_order") or {}
                    try:
                        self.memory_graph.append_dialogue_turn(
                            user_text=(
                                f"[SUPERVISOR REVIEW {wo_obj.get('work_order_id', target_id)} -> {verdict_str}] "
                                f"{str(wo_obj.get('supervisor_notes') or a.get('notes') or '')[:420]}"
                            ),
                            reply_text="",
                            channel="GEMMA_TO_AGY",
                        )
                    except Exception:
                        pass
                return res
            if name == "rule_add":
                if self.memory_graph is None:
                    return {"ok": False, "error": "SalienceMemoryGraph not attached"}
                raw_rid = str(a.get("rule_id") or "").strip().upper()
                summary = str(a.get("summary") or "").strip()
                if not summary:
                    raise ValueError("'summary' is required for rule_add")
                if not operator_text.lower().startswith("new rule:") or operator_text.split(":", 1)[1].strip() != summary:
                    raise GateViolationError("Only the operator can set a standing rule")
                if not raw_rid:
                    slug = re.sub(r"[^A-Z0-9]+", "-", summary.upper()).strip("-")[:24] or "CUSTOM"
                    raw_rid = f"R-{slug}"
                elif not raw_rid.startswith("R-"):
                    raw_rid = f"R-{raw_rid}"
                nid = self.memory_graph.add_rule(raw_rid, summary)
                append_sandbox_audit_log(self.cfg, f"rule_add {raw_rid} ({nid}): {summary[:80]}")
                if emit_to_stream:
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • RULE LOCKED {raw_rid}]",
                        summary[:600],
                    )
                return {"ok": True, "rule_id": raw_rid, "node_id": nid, "summary": summary}
            if name == "loop_close":
                if self.memory_graph is None:
                    return {"ok": False, "error": "SalienceMemoryGraph not attached"}
                loop_id = str(a.get("loop_id") or "").strip()
                if not loop_id:
                    raise ValueError("'loop_id' is required for loop_close")
                if operator_text.strip() != f"/close {loop_id}":
                    raise GateViolationError("Close commitments via the operator /close command")
                res_sum = operator_text.strip()
                self.memory_graph.close_open_loop(loop_id, resolution_summary=res_sum)
                append_sandbox_audit_log(self.cfg, f"loop_close {loop_id}: {res_sum[:80]}")
                if emit_to_stream:
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • CLOSED LOOP {loop_id}]",
                        res_sum[:600],
                    )
                return {"ok": True, "closed_loop_id": loop_id, "resolution_summary": res_sum}
            if name == "memory_store":
                from .salience import SalienceSignals

                if self.memory_graph is None:
                    return {"ok": False, "error": "SalienceMemoryGraph not attached"}
                summary = str(a.get("summary") or "").strip()
                if not summary:
                    raise ValueError("'summary' is required for memory_store")
                kind = str(a.get("kind") or "CONCEPT").strip().upper()
                if kind not in ("CONCEPT", "DECISION", "EPISODE"):
                    raise GateViolationError("Agent tools cannot record operator corrections, rules or commitments")
                evidence = self.project_spine.steward.research(a.get("source_ref"), a.get("project_id"), summary)
                if not evidence:
                    raise GateViolationError("Quote an actual fetched document, tracked file or operator turn")
                prio = "EPISODIC_STANDARD"
                nid = self.memory_graph.ingest_node(
                    kind=kind, summary=summary, signals=SalienceSignals(consequence=0.5),
                    priority=prio, detail={"evidence": evidence, "origin": "source_quote"})
                if a.get("project_id"):
                    self.project_spine.link_memory_to_project(a["project_id"], nid)
                append_sandbox_audit_log(self.cfg, f"memory_store {nid} ({kind}/{prio}): {summary[:80]}")
                if emit_to_stream:
                    self._emit_inside_action_card(
                        f"[GEMMA ACTION • MEMORY STORED {nid} ({kind}/{prio})]",
                        summary[:600],
                    )
                return {"ok": True, "node_id": nid, "kind": kind, "priority": prio}
            if name == "consolidate_day":
                from .salience import SalienceSignals

                if self.memory_graph is None:
                    return {"ok": False, "error": "SalienceMemoryGraph not attached"}
                date_str = str(a.get("date") or time.strftime("%Y-%m-%d")).strip()
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str):
                    raise ValueError("Expected YYYY-MM-DD")
                summary = scrub_potential_secrets(str(a.get("summary") or "").strip())
                if not summary:
                    raise ValueError("'summary' is required for consolidate_day")
                milestones = [
                    scrub_potential_secrets(str(m).strip())
                    for m in (a.get("milestones") or [])
                    if str(m).strip()
                ]
                chron_dir = os.path.join(self.cfg.data_dir, "chronicles")
                gate = StorageBoundaryGate(self.cfg)
                os.makedirs(chron_dir, exist_ok=True)
                chron_file = os.path.join(chron_dir, f"{date_str}.md")
                gate.assert_allowed_storage_path(chron_file, purpose="write daily chronicle")

                active_rules = [f"- `{r['rule_id']}`: {r['summary']}" for r in self.memory_graph.list_active_rules()]
                open_loops = [f"- `{lp['loop_id']}`: {lp['summary']}" for lp in self.memory_graph.list_open_loops()]
                stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
                md_lines = [
                    f"# Gemma-Prime Daily Chronicle — {date_str}",
                    "",
                    f"- **Consolidated At:** `{stamp}`",
                    "",
                    "## Synthesis Summary",
                    summary,
                    "",
                ]
                if milestones:
                    md_lines.append("## Technical & Mission Milestones")
                    md_lines.extend(f"- {m}" for m in milestones)
                    md_lines.append("")
                if active_rules:
                    md_lines.append("## Active Enforced Standing Rules")
                    md_lines.extend(active_rules)
                    md_lines.append("")
                if open_loops:
                    md_lines.append("## Active Open Loops")
                    md_lines.extend(open_loops)
                    md_lines.append("")

                with open(chron_file, "a", encoding="utf-8") as cfh:
                    cfh.write("\n".join(md_lines) + "\n---\n")

                # Model summaries remain reports, never training data or standing facts.
                node_id = None
                consol = self.memory_graph.run_consolidation_cycle(export_jsonl=True)
                append_sandbox_audit_log(
                    self.cfg,
                    f"consolidate_day {date_str} -> {chron_file} ({node_id}, lora_exported={consol['exported_lora_records']})",
                )
                return {
                    "ok": True,
                    "date": date_str,
                    "chronicle_path": chron_file,
                    "chronicle_node_id": node_id,
                    "consolidation": consol,
                }
            if name == "speak_aloud":
                from .duplex_audio import VoiceDaemonManager

                spoken_txt = str(a.get("text") or "").strip()
                if not spoken_txt:
                    raise ValueError("'text' is required for speak_aloud")
                queued = VoiceDaemonManager(self.cfg).speak_text(spoken_txt)
                append_sandbox_audit_log(self.cfg, f"speak_aloud queued={queued}: {spoken_txt[:80]}")
                return {"ok": queued, "queued": queued, "characters": len(spoken_txt)}
            if name == "lora_status":
                from .lora_hotswap import T3LoraHotSwapManager

                return T3LoraHotSwapManager(self.cfg).get_status()
            if name == "mcp_list":
                if self.mcp_client is None:
                    return {"ok": False, "error": "OutboundMcpClientHub not attached"}
                return self.mcp_client.list_tools(server_name=a.get("server"))
            if name == "mcp_call":
                if self.mcp_client is None:
                    return {"ok": False, "error": "OutboundMcpClientHub not attached"}
                res = self.mcp_client.call_tool(
                    str(a.get("server") or ""),
                    str(a.get("tool") or ""),
                    arguments=a.get("arguments") if isinstance(a.get("arguments"), dict) else {},
                )
                append_sandbox_audit_log(self.cfg, f"mcp_call {a.get('server')}.{a.get('tool')} ok={res.get('ok')}")
                return res
            return {
                "ok": False,
                "error": f"Unknown tool '{name}'. Available tools: {list(self.SUPPORTED_TOOLS)}",
            }
        except Exception as exc:
            append_sandbox_audit_log(self.cfg, f"tool '{name}' error: {exc}")
            return {"ok": False, "tool": name, "error": scrub_potential_secrets(str(exc))}
        finally:
            self._set_active_tool_state(None)
