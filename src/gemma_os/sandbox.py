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

import html as html_lib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import GemmaOSConfig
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
        if os.path.isdir(storage_real):
            argv.extend(["--ro-bind", storage_real, storage_real])
            if os.path.abspath(self.cfg.storage_root) != storage_real and os.path.exists(self.cfg.storage_root):
                argv.extend(["--ro-bind", storage_real, os.path.abspath(self.cfg.storage_root)])

        # Read-only non-dot entries of /home/robot (repos & docs ONLY — zero ~/.ssh, ~/.gnupg, ~/.config, etc.)
        # Start with --tmpfs over host_home_dir so dotfiles remain hidden even if host_home_dir is under storage_root.
        if os.path.isdir(self.host_home_dir):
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
        for secret_dir in sorted(masked_dirs):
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
        path_parts = [p for p in (trainer_bin_dir, "/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin") if p]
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
        try:
            proc = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                env=clean_env,
                timeout=eff_timeout,
                preexec_fn=bg_preexec,
                check=False,
            )
            rc = int(proc.returncode)
            raw_out = proc.stdout.decode("utf-8", errors="replace")
            raw_err = proc.stderr.decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = 124
            raw_out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")
            raw_err = f"Command timed out after {eff_timeout:.1f}s inside Bubblewrap sandbox."

        dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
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

    def _assert_net_allowed(self, url: str) -> urllib.parse.ParseResult:
        if not self.cfg.sandbox_net_enabled:
            raise GateViolationError("Network access is disabled by SANDBOX_NET_ENABLED=false")
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme.lower() not in self._ALLOWED_SCHEMES or not parsed.netloc:
            raise GateViolationError(
                f"SandboxNetworkClient rejected URL '{url}': only http:// and https:// URLs are permitted"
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
        self._assert_net_allowed(url)
        verb = (method or "GET").strip().upper()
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


class GemmaToolHarness:
    """Unified dispatcher equipping Gemma (26B-A4B) with Bubblewrap, Repo, PM Spine, MCP & Web tools."""

    SUPPORTED_TOOLS = (
        "sandbox_exec",
        "repo_read",
        "symbol_outline",
        "code_search",
        "git_inspect",
        "net_fetch",
        "web_search",
        "project_list",
        "task_list",
        "task_create",
        "task_update",
        "work_order_assign",
        "work_order_list",
        "work_order_review",
        "rule_add",
        "loop_close",
        "memory_store",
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
        project_spine: Optional[Any] = None,
        mcp_client: Optional[Any] = None,
        memory_graph: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.sandbox = sandbox or GemmaBubblewrapSandbox(cfg)
        self.repo_reader = repo_reader or SafeRepoReader(cfg)
        self.net_client = net_client or SandboxNetworkClient(cfg)
        self.project_spine = project_spine
        self.mcp_client = mcp_client
        self.memory_graph = memory_graph

    def execute_tool(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        write_lease: Optional[WriteLease] = None,
    ) -> Dict[str, Any]:
        import shlex

        name = (tool_name or "").strip()
        a = args or {}
        try:
            if name == "sandbox_exec":
                return self.sandbox.exec_command(
                    str(a.get("command") or ""),
                    cwd=a.get("cwd"),
                    timeout_sec=float(a["timeout_sec"]) if "timeout_sec" in a else None,
                    write_lease=write_lease,
                )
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
                return self.net_client.net_fetch(
                    str(a.get("url") or ""),
                    method=str(a.get("method", "GET")),
                    headers=a.get("headers") if isinstance(a.get("headers"), dict) else None,
                    body=str(a["body"]) if "body" in a and a["body"] is not None else None,
                )
            if name == "web_search":
                return self.net_client.web_search(
                    str(a.get("query") or ""),
                    max_results=int(a.get("max_results", 5)),
                )
            if name == "project_list":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                return {
                    "ok": True,
                    "projects": self.project_spine.list_projects(rescan=bool(a.get("rescan", False))),
                }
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
            if name == "task_create":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                task = self.project_spine.create_task(
                    title=str(a.get("title") or ""),
                    project_id=a.get("project_id"),
                    parent_task_id=a.get("parent_task_id"),
                    description=a.get("description"),
                    state=str(a.get("state") or "READY"),
                    priority=str(a.get("priority") or "P1_HIGH"),
                    assignee=str(a.get("assignee") or "GEMMA_26B"),
                )
                append_sandbox_audit_log(self.cfg, f"task_create {task['task_id']} ({task['state']}): {task['title']}")
                return {"ok": True, "task": task}
            if name == "task_update":
                if self.project_spine is None:
                    return {"ok": False, "error": "ProjectJobSpine not attached"}
                task = self.project_spine.update_task(
                    str(a.get("task_id") or ""),
                    state=a.get("state"),
                    priority=a.get("priority"),
                    assignee=a.get("assignee"),
                    note=a.get("note"),
                    artifact_or_commit=a.get("artifact_or_commit"),
                )
                append_sandbox_audit_log(self.cfg, f"task_update {task['task_id']} -> {task['state']}")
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
                )
                append_sandbox_audit_log(
                    self.cfg,
                    f"work_order_review {target_id} -> approved={res.get('approved')}",
                )
                return res
            if name == "rule_add":
                if self.memory_graph is None:
                    return {"ok": False, "error": "SalienceMemoryGraph not attached"}
                raw_rid = str(a.get("rule_id") or "").strip().upper()
                summary = str(a.get("summary") or "").strip()
                if not summary:
                    raise ValueError("'summary' is required for rule_add")
                if not raw_rid:
                    slug = re.sub(r"[^A-Z0-9]+", "-", summary.upper()).strip("-")[:24] or "CUSTOM"
                    raw_rid = f"R-{slug}"
                elif not raw_rid.startswith("R-"):
                    raw_rid = f"R-{raw_rid}"
                nid = self.memory_graph.add_rule(raw_rid, summary)
                append_sandbox_audit_log(self.cfg, f"rule_add {raw_rid} ({nid}): {summary[:80]}")
                return {"ok": True, "rule_id": raw_rid, "node_id": nid, "summary": summary}
            if name == "loop_close":
                if self.memory_graph is None:
                    return {"ok": False, "error": "SalienceMemoryGraph not attached"}
                loop_id = str(a.get("loop_id") or "").strip()
                if not loop_id:
                    raise ValueError("'loop_id' is required for loop_close")
                res_sum = str(a.get("resolution_summary") or "Resolved by operator/Gemma-Prime").strip()
                self.memory_graph.close_open_loop(loop_id, resolution_summary=res_sum)
                append_sandbox_audit_log(self.cfg, f"loop_close {loop_id}: {res_sum[:80]}")
                return {"ok": True, "closed_loop_id": loop_id, "resolution_summary": res_sum}
            if name == "memory_store":
                from .salience import SalienceSignals

                if self.memory_graph is None:
                    return {"ok": False, "error": "SalienceMemoryGraph not attached"}
                summary = str(a.get("summary") or "").strip()
                if not summary:
                    raise ValueError("'summary' is required for memory_store")
                kind = str(a.get("kind") or "CONCEPT").strip().upper()
                prio = str(a.get("priority") or "OPERATIONAL_HIGH").strip().upper()
                nid = self.memory_graph.ingest_node(
                    kind=kind,
                    summary=summary,
                    priority=prio,
                    signals=SalienceSignals(
                        prediction_error=0.80,
                        consequence=0.85,
                        user_correction=0.85 if kind == "CORRECTION" else 0.50,
                        commitment_loop=0.95 if kind == "OPEN_LOOP" else 0.60,
                        rule_touch=0.70,
                    ),
                )
                append_sandbox_audit_log(self.cfg, f"memory_store {nid} ({kind}/{prio}): {summary[:80]}")
                return {"ok": True, "node_id": nid, "kind": kind, "priority": prio}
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
