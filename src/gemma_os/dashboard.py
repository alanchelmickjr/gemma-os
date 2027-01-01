"""Space-Edge Steampunk Command Deck & Telemetry HTTP Server for GemmaOS.

Implements docs/STEAMPUNK_DASHBOARD_SPEC.md:
- Live Jetson AGX Xavier hardware telemetry (Volta sm_72 GPU load via /sys/devices/gpu.0/load,
  Carmel 8-core delta CPU %, thermal zones, 64 GB unified LPDDR4x RAM, verified SSD statvfs,
  and Anker PowerConf ALSA/HID presence).
- Live SalienceMemoryGraph, Priority-Tier, Causal-Edge, Retrieval, and Plasticity gauges.
- Zero-leak AES-256-GCM Vault Lockbox metadata & direct credential sealing (/api/vault/seal).
- Stateful ConversationalSession text teletype (/api/chat) with automatic secret scrubbing
  and <5 ms real-time correction plasticity.
"""

import ipaddress
import json
import os
import re
import socket
import stat
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

from .chat_session import ConversationalSession, ReplyFn
from .config import GemmaOSConfig
from .duplex_audio import (
    VoiceDaemonManager,
    discover_alsa_card_by_name,
    discover_powerconf_hidraw,
    discover_powerconf_mute_sysfs,
)
from .gates import StorageBoundaryGate
from .orchestrator import (
    inspect_orchestrator_status,
    launch_detached_orchestrator,
    stop_orchestrator,
)
from .socket_bridge import BridgeClient
from .vault import scrub_potential_secrets


class XavierHardwareTelemetryProbe:
    """Reads live Jetson AGX Xavier GPU, CPU, RAM, Thermal, SSD, and PowerConf telemetry."""

    _GPU_LOAD_PATHS = (
        "/sys/devices/gpu.0/load",
        "/sys/devices/platform/17000000.gv11b/load",
        "/sys/devices/17000000.gv11b/load",
    )

    def __init__(self, cfg: GemmaOSConfig) -> None:
        self.cfg = cfg
        self._cpu_lock = threading.Lock()
        self._prev_cpu_totals: Optional[Tuple[int, int]] = self._read_proc_stat_totals()

    @staticmethod
    def _read_proc_stat_totals() -> Optional[Tuple[int, int]]:
        try:
            with open("/proc/stat", "r", encoding="utf-8") as fh:
                first = fh.readline()
            parts = first.split()
            if not parts or parts[0] != "cpu":
                return None
            vals = [int(v) for v in parts[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return total, idle
        except (OSError, ValueError, IndexError):
            return None

    def _sample_cpu_percent(self) -> float:
        cur = self._read_proc_stat_totals()
        if cur is None:
            return 0.0
        with self._cpu_lock:
            prev = self._prev_cpu_totals
            self._prev_cpu_totals = cur
        if prev is None:
            return 0.0
        d_total = cur[0] - prev[0]
        d_idle = cur[1] - prev[1]
        if d_total <= 0:
            return 0.0
        busy_pct = 100.0 * max(0.0, float(d_total - d_idle)) / float(d_total)
        return round(min(100.0, busy_pct), 1)

    def _sample_gpu_percent(self) -> float:
        for path in self._GPU_LOAD_PATHS:
            if os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        permille = int(fh.read().strip())
                    return round(min(100.0, max(0.0, permille / 10.0)), 1)
                except (OSError, ValueError):
                    continue
        return 0.0

    @staticmethod
    def _sample_thermals_c() -> Dict[str, float]:
        zones_root = "/sys/class/thermal"
        readings: Dict[str, float] = {}
        if not os.path.isdir(zones_root):
            return readings
        for entry in sorted(os.listdir(zones_root)):
            if not entry.startswith("thermal_zone"):
                continue
            t_path = os.path.join(zones_root, entry, "type")
            v_path = os.path.join(zones_root, entry, "temp")
            try:
                with open(t_path, "r", encoding="utf-8") as tfh:
                    ztype = tfh.read().strip()
                with open(v_path, "r", encoding="utf-8") as vfh:
                    milli_c = int(vfh.read().strip())
                if ztype and -40_000 < milli_c < 150_000:
                    readings[ztype] = round(milli_c / 1000.0, 1)
            except (OSError, ValueError):
                continue
        return readings

    @staticmethod
    def _sample_ram() -> Dict[str, Any]:
        total_kib = 0
        avail_kib = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        total_kib = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kib = int(line.split()[1])
        except (OSError, ValueError, IndexError):
            pass
        total_mib = total_kib // 1024
        avail_mib = avail_kib // 1024
        used_mib = max(0, total_mib - avail_mib)
        pct = round((100.0 * used_mib / total_mib), 1) if total_mib > 0 else 0.0
        return {
            "total_mib": total_mib,
            "used_mib": used_mib,
            "avail_mib": avail_mib,
            "total_gib": round(total_mib / 1024.0, 2),
            "used_gib": round(used_mib / 1024.0, 2),
            "avail_gib": round(avail_mib / 1024.0, 2),
            "pct": pct,
        }

    def _sample_ssd(self) -> Dict[str, Any]:
        try:
            st = os.statvfs(self.cfg.storage_root)
            total_b = st.f_blocks * st.f_frsize
            avail_b = st.f_bavail * st.f_frsize
            used_b = max(0, total_b - (st.f_bfree * st.f_frsize))
            gib = float(1024 ** 3)
            pct = round(100.0 * used_b / total_b, 1) if total_b > 0 else 0.0
            return {
                "mount": self.cfg.storage_root,
                "total_gib": round(total_b / gib, 2),
                "used_gib": round(used_b / gib, 2),
                "free_gib": round(avail_b / gib, 2),
                "pct": pct,
            }
        except OSError:
            return {"mount": self.cfg.storage_root, "total_gib": 0.0, "used_gib": 0.0, "free_gib": 0.0, "pct": 0.0}

    def sample(self) -> Dict[str, Any]:
        thermals = self._sample_thermals_c()
        alsa_card = discover_alsa_card_by_name(self.cfg.powerconf_card_name)
        hidraw = discover_powerconf_hidraw(
            vendor_hex=self.cfg.powerconf_usb_vendor_hex,
            product_hex=self.cfg.powerconf_usb_product_hex,
        )
        mute_sysfs = discover_powerconf_mute_sysfs(
            vendor_hex=self.cfg.powerconf_usb_vendor_hex,
            product_hex=self.cfg.powerconf_usb_product_hex,
        )
        return {
            "hostname": socket.gethostname(),
            "platform": "Jetson AGX Xavier (Volta sm_72 / 64GB Unified)",
            "gpu_pct": self._sample_gpu_percent(),
            "cpu_pct": self._sample_cpu_percent(),
            "gpu_temp_c": thermals.get("GPU-therm", 0.0),
            "cpu_temp_c": thermals.get("CPU-therm", 0.0),
            "board_temp_c": thermals.get("Tboard_tegra", thermals.get("AO-therm", 0.0)),
            "thermals_c": thermals,
            "ram": self._sample_ram(),
            "ssd": self._sample_ssd(),
            "powerconf": {
                "alsa_present": alsa_card is not None,
                "alsa_id": alsa_card[1] if alsa_card else None,
                "hidraw_path": hidraw,
                "mute_sysfs_path": mute_sysfs,
                "hid_writable": bool(hidraw and os.access(hidraw, os.R_OK | os.W_OK)),
            },
        }


class DashboardStateController:
    """Coordinates telemetry snapshots, vault sealing, recall probes, and chat sessions."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        client: Optional[BridgeClient] = None,
        reply_fn: Optional[ReplyFn] = None,
    ) -> None:
        self.cfg = cfg
        self.client = client or BridgeClient(cfg)
        self.hw_probe = XavierHardwareTelemetryProbe(cfg)
        self.voice_mgr = VoiceDaemonManager(cfg)
        self.session = ConversationalSession(
            cfg,
            client=self.client,
            reply_fn=reply_fn,
            enable_thinking=False,
        )
        self._chat_lock = threading.Lock()
        self._storage_gate = StorageBoundaryGate(cfg)
        os.makedirs(cfg.log_dir, exist_ok=True)
        self._orch_log_path = os.path.join(cfg.log_dir, "master_orchestrator.log")
        self._storage_gate.assert_allowed_storage_path(self._orch_log_path, purpose="dashboard event log")

    def _append_dash_log(self, msg: str) -> None:
        safe = scrub_potential_secrets(msg)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(self._orch_log_path, "a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] [DASH] {safe}\n")
        except OSError:
            pass

    @staticmethod
    def _tail_lines(file_path: str, max_lines: int) -> List[str]:
        if not os.path.isfile(file_path):
            return []
        try:
            with open(file_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                read_len = min(size, 32768)
                fh.seek(max(0, size - read_len), os.SEEK_SET)
                chunk = fh.read(read_len).decode("utf-8", errors="replace")
            lines = [scrub_potential_secrets(ln.rstrip()) for ln in chunk.splitlines() if ln.strip()]
            return lines[-max_lines:]
        except OSError:
            return []

    def collect_logs(self, source: str = "all", max_lines: int = 60) -> Dict[str, Any]:
        src = (source or "all").strip().lower()
        limit = max(5, min(int(max_lines), 200))
        if src == "herdr":
            # Operator live terminal feed across ALL active Herdr panes (dynamic tabs, including private reviewers).
            lines_h: List[str] = []
            try:
                prev = self.client.call("operator_herdr_preview", {"lines": 16})
                for ag in (prev.get("panes") or []):
                    lbl = str(ag.get("label") or ag.get("agent") or "agent").upper()
                    pid = str(ag.get("pane_id") or "")
                    st_a = str(ag.get("status") or "unknown").upper()
                    scope_tag = "GEMMA-ALLOWED" if ag.get("gemma_permitted") else "PRIVATE"
                    lines_h.append(f"[HERDR] === {lbl} ({pid}) • STATUS={st_a} • {scope_tag} ===")
                    for rln in str(ag.get("output") or "").splitlines():
                        s_ln = rln.rstrip()
                        if s_ln.strip() and not s_ln.strip().startswith(("────", "════", "━━")):
                            lines_h.append(f"[HERDR:{lbl}] {scrub_potential_secrets(s_ln)}")
            except Exception as exc:
                lines_h.append(f"[HERDR] Offline or unreachable: {scrub_potential_secrets(str(exc))}")
            return {"source": "herdr", "log_dir": self.cfg.log_dir, "lines": lines_h[-limit:]}

        mapping = {
            "orchestrator": ("ORCH", os.path.join(self.cfg.log_dir, "master_orchestrator.log")),
            "pulse": ("PULSE", os.path.join(self.cfg.log_dir, "gemma_pulse.log")),
            "spine": ("SPINE", os.path.join(self.cfg.log_dir, "work_orders.log")),
            "voice": ("VOICE", os.path.join(self.cfg.log_dir, "voice_duplex.log")),
            "sandbox": ("SANDBOX", os.path.join(self.cfg.log_dir, "sandbox.log")),
            "steward": ("STEWARD", os.path.join(self.cfg.log_dir, "steward_server.log")),
            "executive": ("EXEC", os.path.join(self.cfg.log_dir, "executive_server.log")),
        }
        if src in mapping:
            tag, fpath = mapping[src]
            raw = self._tail_lines(fpath, limit)
            lines = [ln if f"[{tag}]" in ln else f"[{tag}] {ln}" for ln in raw]
            return {"source": src, "log_dir": self.cfg.log_dir, "lines": lines}

        per_file = max(8, limit // 7)
        combined: List[str] = []
        for key in ("orchestrator", "pulse", "spine", "voice", "sandbox", "steward", "executive"):
            tag, fpath = mapping[key]
            for ln in self._tail_lines(fpath, per_file):
                combined.append(ln if f"[{tag}]" in ln or "[DASH]" in ln else f"[{tag}] {ln}")
        return {"source": "all", "log_dir": self.cfg.log_dir, "lines": combined[-limit:]}

    def _inspect_vault_envelope(self) -> Dict[str, Any]:
        vault_path = os.path.join(self.cfg.data_dir, "vault.aes256gcm")
        key_path = os.path.join(self.cfg.data_dir, ".vault.key")
        vault_exists = os.path.isfile(vault_path)
        key_exists = os.path.isfile(key_path)
        vault_mode = oct(stat.S_IMODE(os.stat(vault_path).st_mode)) if vault_exists else "none"
        key_mode = oct(stat.S_IMODE(os.stat(key_path).st_mode)) if key_exists else "none"
        v_list = self.client.call("vault_list").get("vault_keys", [])
        return {
            "sealed": vault_exists and key_exists,
            "cipher": "AES-256-GCM (OpenSSL EVP)",
            "vault_mode": vault_mode,
            "key_mode": key_mode,
            "key_count": len(v_list),
            "vault_keys": v_list,
        }

    def collect_telemetry(self) -> Dict[str, Any]:
        graph_tel = self.client.call("graph_telemetry")
        orch = inspect_orchestrator_status(self.cfg)
        try:
            pulse_tel = self.client.call("pulse_status")
        except Exception:
            pulse_tel = {"controls": {"armed": False, "agy_enabled": True, "codex_enabled": True, "claude_enabled": True}, "counts": {}}
        return {
            "timestamp_epoch": time.time(),
            "poll_interval_ms": self.cfg.dashboard_poll_interval_ms,
            "enable_thinking": self.session.enable_thinking,
            "enable_sandbox_tools": self.session.enable_sandbox_tools,
            "pulse": pulse_tel,
            "sandbox": {
                "bwrap_available": os.path.isfile(self.cfg.bwrap_bin),
                "tools_enabled": self.session.enable_sandbox_tools,
                "net_enabled": self.cfg.sandbox_net_enabled,
                "workspace": self.cfg.sandbox_home_dir,
            },
            "hardware": self.hw_probe.sample(),
            "voice": self.voice_mgr.get_status(),
            "memory": {
                "active_total": graph_tel["active_total"],
                "locked_immortal_nodes": graph_tel["locked_immortal_nodes"],
                "mean_retained_salience": graph_tel["mean_retained_salience"],
                "max_retained_salience": graph_tel["max_retained_salience"],
                "status_counts": graph_tel["status_counts"],
                "kind_counts": graph_tel["kind_counts"],
                "priority_counts": graph_tel["priority_counts"],
                "edge_counts": graph_tel["edge_counts"],
                "total_edges": graph_tel["total_edges"],
                "db_size_kib": graph_tel["db_size_kib"],
                "lora_candidates_total": graph_tel["lora_candidates_total"],
                "dialogue_turns_total": graph_tel.get("dialogue_turns_total", 0),
                "pinned_high_value_turns": graph_tel.get("pinned_high_value_turns", 0),
                "total_completion_tokens": graph_tel.get("total_completion_tokens", 0),
                "top_memories": graph_tel["top_memories"],
                "active_rules": graph_tel["active_rules"],
                "open_loops": graph_tel["open_loops"],
            },
            "ram_context": graph_tel.get("ram_context", {}),
            "job_spine": graph_tel.get("job_spine", {}),
            "activity": graph_tel.get("activity", {}),
            "retrievals": {
                "total_recall_hits": graph_tel["total_recall_hits"],
                "recalled_unique_nodes": graph_tel["recalled_unique_nodes"],
                "frames_published": graph_tel["frames_published"],
                "latest_frame": graph_tel["latest_frame"],
                "plasticity": graph_tel["plasticity"],
            },
            "vault": self._inspect_vault_envelope(),
            "engines": {
                "orchestrator_running": orch["running"],
                "orchestrator_pid": orch["pid"],
                "socket_exists": orch["socket_exists"],
                "steward_healthy": orch["steward_healthy"],
                "steward_endpoint": f"{self.cfg.steward_host}:{self.cfg.steward_port}",
                "executive_healthy": orch["executive_healthy"],
                "executive_endpoint": f"{self.cfg.executive_host}:{self.cfg.executive_port}",
                "state": orch.get("state", {}),
            },
        }

    def collect_chat_history(self, limit: int = 100) -> Dict[str, Any]:
        lim = max(1, min(300, int(limit)))
        res = self.client.call("chat_history", {"limit": lim})
        turns = list(res.get("turns") or [])
        # Keep in-memory session tail warm across browser reloads
        self.session.history = [
            (str(t.get("user_text", "")), str(t.get("reply_text", "")))
            for t in turns[-self.cfg.chat_history_max_turns :]
        ]
        return res

    def handle_chat(
        self,
        message: str,
        enable_thinking: Optional[bool] = None,
        enable_sandbox_tools: Optional[bool] = None,
    ) -> Dict[str, Any]:
        text = (message or "").strip()
        if not text:
            raise ValueError("Chat message cannot be empty")
        # Signal Lane-P0 operator activity immediately so Rust gemma-pulse yields CUDA0 in <25 ms!
        try:
            self.client.call("pulse_touch_operator", {"hold_seconds": 12.0})
        except Exception:
            pass
        with self._chat_lock:
            if enable_thinking is not None:
                self.session.enable_thinking = bool(enable_thinking)
            if enable_sandbox_tools is not None:
                self.session.enable_sandbox_tools = bool(enable_sandbox_tools)
            if text.startswith("/"):
                cmd_parts = text.split(maxsplit=1)
                cmd_token = cmd_parts[0].lower()
                _BUILTIN_SLASH = {
                    "/quit", "/exit", "/q", "/status", "/train", "/vault", "/consolidate",
                    "/rules", "/loops", "/think", "/sandbox", "/exec", "/web", "/rule",
                    "/loop", "/close", "/frame", "/inbox", "/spine", "/help",
                }
                if (
                    cmd_token not in _BUILTIN_SLASH
                    and re.match(r"^/[a-z0-9][a-z0-9_-]{0,31}$", cmd_token)
                    and len(cmd_parts) == 2
                    and cmd_parts[1].strip()
                ):
                    tgt = cmd_token.lstrip("/")
                    rel = self.session.relay_to_herdr_agent(tgt, cmd_parts[1])
                    self._append_dash_log(
                        f"Operator relayed /{tgt} via Gemma-Prime -> {rel.get('pane_id')} ({rel.get('call_id')})"
                    )
                    rel["is_command"] = True
                    rel["is_agent_relay"] = True
                    rel["enable_thinking"] = self.session.enable_thinking
                    rel["enable_sandbox_tools"] = self.session.enable_sandbox_tools
                    rel["trained_realtime"] = False
                    rel["secret_redacted"] = False
                    rel["tool_calls"] = []
                    return rel
                self._append_dash_log(f"Slash command executed: {cmd_token}")
                _, out = self.session.handle_slash_command(text)
                return {
                    "is_command": True,
                    "reply": out,
                    "enable_thinking": self.session.enable_thinking,
                    "enable_sandbox_tools": self.session.enable_sandbox_tools,
                    "trained_realtime": False,
                    "secret_redacted": False,
                    "tool_calls": [],
                }
            turn = self.session.process_turn(text)
            turn["is_command"] = False
            turn["enable_thinking"] = self.session.enable_thinking
            turn["enable_sandbox_tools"] = self.session.enable_sandbox_tools
            t_cnt = len(turn.get("tool_calls") or [])
            low_txt = text.lower()
            already_spoke_via_tool = any(
                tc.get("tool") == "speak_aloud" and tc.get("ok")
                for tc in (turn.get("tool_calls") or [])
            )
            if (
                turn.get("reply")
                and not already_spoke_via_tool
                and any(
                    kw in low_txt
                    for kw in (
                        "verbally",
                        "verbal",
                        "aloud",
                        "out loud",
                        "read me",
                        "read it",
                        "read the",
                        "read this",
                        "speak to me",
                    )
                )
            ):
                if self.voice_mgr.speak_text(str(turn["reply"]), turn_id=int(turn.get("turn_id") or 0)):
                    turn["spoken_aloud"] = True
                    self._append_dash_log("Routed text reply to Anker PowerConf Kokoro TTS (verbal request)")
            self._append_dash_log(
                f"Chat turn frame={turn.get('frame_id')} recalls={turn.get('recalled_count', 0)} "
                f"tools={t_cnt} plasticity={turn.get('trained_realtime')}"
            )
            return turn

    def handle_recall(self, query: str, max_slots: int = 6) -> Dict[str, Any]:
        q = (query or "").strip()
        if not q:
            raise ValueError("Recall query cannot be empty")
        res = self.client.call("recall", {"query": q, "max_slots": max(1, min(int(max_slots), 16))})
        self._append_dash_log(f"Chrono-Scope recall probe ('{q[:48]}') -> {len(res.get('recalls', []))} hit(s)")
        return res

    def handle_vault_seal(self, key_name: str, secret_value: str, description: str = "") -> Dict[str, Any]:
        k = (key_name or "").strip()
        s = (secret_value or "").strip()
        if not k or not s:
            raise ValueError("Both key_name and secret_value are required to seal a vault entry")
        res = self.client.call(
            "vault_set",
            {
                "key_name": k,
                "secret_value": s,
                "description": (description or "").strip(),
            },
        )
        self._append_dash_log(f"Sealed credential capability pointer VAULT_REF:{k} into 0600 SSD vault")
        return res

    def handle_voice_action(self, action: str) -> Dict[str, Any]:
        act = (action or "").strip().lower()
        self._append_dash_log(f"Voice control triggered: {act}")
        if act == "start":
            return self.voice_mgr.start()
        if act == "stop":
            return self.voice_mgr.stop()
        if act == "toggle":
            return self.voice_mgr.stop() if self.voice_mgr.get_status()["running"] else self.voice_mgr.start()
        if act == "mute":
            return self.voice_mgr.set_mute(True)
        if act == "unmute":
            return self.voice_mgr.set_mute(False)
        if act == "toggle_mute":
            cur = self.voice_mgr.get_status()["muted"]
            return self.voice_mgr.set_mute(not cur)
        if act == "wake_on":
            return self.voice_mgr.set_wakeword(True)
        if act == "wake_off":
            return self.voice_mgr.set_wakeword(False)
        if act == "toggle_wake":
            cur_w = bool(self.voice_mgr.get_status().get("wakeword_enabled", self.cfg.voice_wakeword_enabled))
            return self.voice_mgr.set_wakeword(not cur_w)
        if act == "shush":
            return self.voice_mgr.shush()
        if act == "sleep":
            return self.voice_mgr.sleep()
        raise ValueError(f"Unknown voice action '{action}'")

    def handle_orchestrator_action(self, action: str) -> Dict[str, Any]:
        act = (action or "").strip().lower()
        self._append_dash_log(f"Bridge control triggered: {act}")
        if act == "up":
            return launch_detached_orchestrator(self.cfg, no_models=False)
        if act == "up_no_models":
            return launch_detached_orchestrator(self.cfg, no_models=True)
        if act == "down":
            return stop_orchestrator(self.cfg)
        if act == "consolidate":
            return self.client.call("consolidate", {"export_jsonl": True})
        if act == "cuda_replay":
            return self.client.call("train_cuda_replay", {"epochs": 12})
        raise ValueError(f"Unknown orchestrator action '{action}'")

    def collect_spine_board(self, project_id: Optional[str] = None, rescan: bool = False) -> Dict[str, Any]:
        return self.client.call(
            "spine_board",
            {"project_id": project_id, "rescan": bool(rescan)},
        )

    def handle_spine_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        act = str(payload.get("action") or "").strip().lower()
        if act == "scan":
            self._append_dash_log("Rescanned workspace git repositories into Project Spine")
            return self.client.call("spine_board", {"rescan": True})
        if act == "create_task":
            title = str(payload.get("title") or "").strip()
            if not title:
                raise ValueError("Task title is required")
            args = dict(payload, title=title, assignee=payload.get("assignee") or "OPERATOR")
            res = self.client.call("dashboard_task_create", args)
            if not res.get("ok"):
                raise ValueError(res.get("error") or "Task rejected")
            task = res.get("task") or res
            self._append_dash_log(f"Created Job Spine task {task.get('task_id')}: {title[:60]}")
            return self.client.call("spine_board", {"project_id": payload.get("filter_project_id")})
        if act == "update_task":
            tid = str(payload.get("task_id") or "").strip()
            if not tid:
                raise ValueError("task_id is required")
            res = self.client.call("dashboard_task_update", dict(payload, task_id=tid))
            if not res.get("ok"):
                raise ValueError(res.get("error") or "Task update rejected")
            self._append_dash_log(f"Updated Job Spine task {tid} -> {payload.get('state')}")
            return self.client.call("spine_board", {"project_id": payload.get("filter_project_id")})
        if act == "assign_agy":
            tid = str(payload.get("task_id") or "").strip()
            res = self.client.call(
                "work_order_assign",
                {
                    "task_id": tid or None,
                    "title": payload.get("title"),
                    "objective": payload.get("objective"),
                    "project_id": payload.get("project_id"),
                },
            )
            if not res.get("ok"):
                raise ValueError(res.get("error") or "Assignment rejected")
            wo = res.get("work_order") or {}
            self._append_dash_log(
                f"Queued {wo.get('work_order_id')} ({wo.get('task_id')}) -> AGY@HERDR manual-read inbox"
            )
            return self.client.call("spine_board", {"project_id": payload.get("filter_project_id")})
        if act in ("manual_brief", "cancel_order", "retry_call", "verify_task"):
            res = self.client.call("dashboard_reconcile", payload)
            if not res.get("ok"):
                raise ValueError(res.get("error") or "Reconciliation failed")
            if act == "verify_task":
                self._append_dash_log(f"Verified Job Spine task {payload.get('task_id')} on HEAD ({str(res.get('commit_sha') or '')[:8]})")
            board = self.client.call("spine_board", {"project_id": payload.get("filter_project_id")})
            if res.get("prompt"):
                board["manual_prompt"] = res["prompt"]
            return board
        if act == "approve_wo":
            wo_id = str(payload.get("work_order_id") or payload.get("task_id") or "").strip()
            res = self.client.call(
                "work_order_review",
                {
                    "work_order_id": wo_id,
                    "decision": "APPROVE",
                    "notes": payload.get("notes") or "Approved from Command Deck",
                },
            )
            if not res.get("approved"):
                raise ValueError(res.get("error") or "Verification failed. Check the attempt log")
            self._append_dash_log(f"Approved Work Order {wo_id}")
            return self.client.call("spine_board", {"project_id": payload.get("filter_project_id")})
        raise ValueError(f"Unknown spine action '{act}'")

    def collect_pulse_status(self) -> Dict[str, Any]:
        return self.client.call("pulse_status")

    def handle_pulse_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        act = str(payload.get("action") or "").strip().lower()
        cur = self.client.call("pulse_status").get("controls") or {}
        if act == "arm":
            self._append_dash_log("Operator ARMED Rust gemma-pulse autonomous core")
            return self.client.call("pulse_set_controls", {"armed": True, "paused": False})
        if act == "disarm":
            self._append_dash_log("Operator DISARMED Rust gemma-pulse autonomous core")
            return self.client.call("pulse_set_controls", {"armed": False})
        if act == "assign_skill":
            binding = {"skill": payload.get("skill"), "label": payload.get("tab_label")}
            return self.client.call("pulse_set_controls", {"skill_assignment": binding})
        if act == "toggle_arm":
            want = not bool(cur.get("armed"))
            self._append_dash_log(f"Operator toggled gemma-pulse -> {'ARMED' if want else 'DISARMED'}")
            return self.client.call("pulse_set_controls", {"armed": want, "paused": False})
        if act == "toggle_agy":
            want = not bool(cur.get("agy_enabled", True))
            self._append_dash_log(f"Operator toggled 'agy' Herdr tab access -> {want}")
            return self.client.call("pulse_set_controls", {"agy_enabled": want})
        if act in ("toggle_codex", "toggle_app_o_matic"):
            want = not bool(cur.get("codex_enabled", cur.get("app_o_matic_enabled", True)))
            self._append_dash_log(f"Operator toggled 'codex' Herdr tab access -> {want}")
            return self.client.call("pulse_set_controls", {"codex_enabled": want})
        if act == "toggle_claude":
            want = not bool(cur.get("claude_enabled", True))
            self._append_dash_log(f"Operator toggled 'claude' Herdr tab access -> {want}")
            return self.client.call("pulse_set_controls", {"claude_enabled": want})
        if act == "toggle_intake":
            want = not bool(cur.get("intake_enabled", False))
            self._append_dash_log(f"Operator toggled background file intake sieve -> {want}")
            return self.client.call("pulse_set_controls", {"intake_enabled": want})
        if act == "toggle_tab_permission":
            lbl = str(payload.get("tab_label") or "").strip().lower()
            if not lbl:
                raise ValueError("tab_label is required")
            cur_list = [str(x).strip().lower() for x in (cur.get("allowed_tab_labels") or []) if str(x).strip()]
            if lbl in cur_list:
                new_list = [x for x in cur_list if x != lbl]
            else:
                new_list = cur_list + [lbl]
            self._append_dash_log(f"Operator updated Herdr tab '{lbl}' Gemma access -> {lbl in new_list}")
            return self.client.call("pulse_set_controls", {"allowed_tab_labels": new_list})
        if act == "set_controls":
            self._append_dash_log("Operator updated gemma-pulse switchboard settings")
            return self.client.call("pulse_set_controls", payload)
        if act == "poll_mail":
            self._append_dash_log("Triggered recurring LOOP-MAIL-HOURLY Gmail sync via codex")
            return self.client.call("pulse_recurring_loops", {"action": "run", "loop_id": "LOOP-MAIL-HOURLY"})
        if act == "toggle_loop":
            lid = str(payload.get("loop_id") or "LOOP-MAIL-HOURLY")
            self._append_dash_log(f"Operator toggled recurring loop {lid}")
            return self.client.call("pulse_recurring_loops", {"action": "toggle", "loop_id": lid})
        if act == "run_loop":
            lid = str(payload.get("loop_id") or "LOOP-MAIL-HOURLY")
            self._append_dash_log(f"Operator fired recurring loop {lid}")
            return self.client.call("pulse_recurring_loops", {"action": "run", "loop_id": lid})
        if act == "submit_intake":
            raw_text = str(payload.get("raw_text") or "").strip()
            if not raw_text:
                raise ValueError("raw_text is required for submit_intake")
            self._append_dash_log("Operator queued manual resume/email packet into gemma-pulse intake")
            return self.client.call(
                "pulse_submit_intake",
                {
                    "raw_text": raw_text,
                    "source_kind": payload.get("source_kind") or "RESUME",
                    "candidate_name": payload.get("candidate_name") or "",
                    "sender": payload.get("sender") or "",
                    "subject": payload.get("subject") or "Manual Intake Packet",
                },
            )
        if act == "review_draft":
            return self.client.call(
                "pulse_review_draft",
                {
                    "draft_id": str(payload.get("draft_id") or ""),
                    "decision": str(payload.get("decision") or "APPROVE"),
                    "notes": str(payload.get("notes") or ""),
                },
            )
        raise ValueError(f"Unknown pulse action '{act}'")


_TAILSCALE_IPV4_NET = ipaddress.ip_network("100.64.0.0/10")
_TAILSCALE_IPV6_NET = ipaddress.ip_network("fd7a:115c:a1e0::/48")
_MAX_DASHBOARD_POST_BYTES = 262_144
_DASHBOARD_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)


def is_trusted_dashboard_host(raw_host_header: Optional[str]) -> bool:
    """Validates Host / Origin host against DNS-rebinding attacks over public/coffee-shop Wi-Fi."""
    if not raw_host_header:
        return True
    raw = raw_host_header.strip().lower()
    if not raw:
        return True
    # Strip port from IPv6 [addr]:port or IPv4/hostname:port
    if raw.startswith("["):
        end_br = raw.find("]")
        if end_br == -1:
            return False
        host_only = raw[1:end_br]
    elif raw.count(":") == 1:
        host_only = raw.split(":", 1)[0]
    else:
        host_only = raw

    local_hostname = socket.gethostname().strip().lower()
    if host_only in ("127.0.0.1", "localhost", "::1", "0.0.0.0", local_hostname, f"{local_hostname}.local"):
        return True
    if host_only.endswith(".ts.net"):
        return True
    try:
        ip_obj = ipaddress.ip_address(host_only)
        if ip_obj.is_loopback or ip_obj in _TAILSCALE_IPV4_NET or ip_obj in _TAILSCALE_IPV6_NET:
            return True
    except ValueError:
        pass
    return False


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class GemmaOSDashboardServer:
    """Serves the Space-Edge Steampunk Command Deck & JSON Telemetry API."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        *,
        host: Optional[str] = None,
        port: Optional[int] = None,
        controller: Optional[DashboardStateController] = None,
    ) -> None:
        self.cfg = cfg
        self.host = host or cfg.dashboard_host
        self.requested_port = cfg.dashboard_port if port is None else int(port)
        self.controller = controller or DashboardStateController(cfg)
        self._ui_html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "dashboard.html")
        self._httpd = _ReusableThreadingHTTPServer((self.host, self.requested_port), self._build_handler())
        self._thread: Optional[threading.Thread] = None

    @property
    def server_port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.server_port}"

    def _load_dashboard_html(self) -> bytes:
        with open(self._ui_html_path, "rb") as fh:
            return fh.read()

    def _build_handler(self) -> Callable[..., BaseHTTPRequestHandler]:
        outer = self

        class _DashboardHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_security_headers(self, *, is_html: bool = False) -> None:
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                if is_html:
                    self.send_header("Content-Security-Policy", _DASHBOARD_CSP)

            def _assert_trusted_host(self) -> bool:
                host_hdr = self.headers.get("Host")
                if not is_trusted_dashboard_host(host_hdr):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": "Blocked untrusted Host header (DNS-rebinding protection)"},
                    )
                    return False
                return True

            def _assert_csrf_safe_post(self) -> bool:
                if not self._assert_trusted_host():
                    return False
                sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if sec_site and sec_site not in ("same-origin", "none"):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": f"Blocked cross-origin request (Sec-Fetch-Site={sec_site})"},
                    )
                    return False
                origin = (self.headers.get("Origin") or "").strip()
                if origin:
                    if origin.lower() == "null":
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {"ok": False, "error": "Blocked sandboxed null Origin POST (CSRF protection)"},
                        )
                        return False
                    parsed_orig = urllib.parse.urlparse(origin)
                    if not parsed_orig.netloc or not is_trusted_dashboard_host(parsed_orig.netloc):
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {"ok": False, "error": "Blocked untrusted Origin header (CSRF protection)"},
                        )
                        return False
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype != "application/json":
                    self._send_json(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {"ok": False, "error": "POST /api/* requires Content-Type: application/json"},
                    )
                    return False
                return True

            def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
                body = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self._send_security_headers(is_html=False)
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _read_json_body(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                if length > _MAX_DASHBOARD_POST_BYTES:
                    raise OverflowError(f"Request body exceeds {_MAX_DASHBOARD_POST_BYTES} byte limit")
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))

            def do_GET(self) -> None:  # noqa: N802
                if not self._assert_trusted_host():
                    return
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                if path in ("/", "/index.html"):
                    try:
                        html_bytes = outer._load_dashboard_html()
                    except OSError as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
                        return
                    try:
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(html_bytes)))
                        self.send_header("Cache-Control", "no-store")
                        self._send_security_headers(is_html=True)
                        self.end_headers()
                        self.wfile.write(html_bytes)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                if path == "/api/telemetry":
                    try:
                        self._send_json(HTTPStatus.OK, {"ok": True, "telemetry": outer.controller.collect_telemetry()})
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": scrub_potential_secrets(str(exc))})
                    return

                if path == "/api/chat/history":
                    try:
                        qs = urllib.parse.parse_qs(parsed.query)
                        limit = int((qs.get("limit") or ["100"])[0])
                        self._send_json(
                            HTTPStatus.OK,
                            {"ok": True, "history": outer.controller.collect_chat_history(limit=limit)},
                        )
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": scrub_potential_secrets(str(exc))})
                    return

                if path == "/api/spine":
                    try:
                        qs = urllib.parse.parse_qs(parsed.query)
                        proj_id = (qs.get("project_id") or [None])[0]
                        rescan = ((qs.get("rescan") or ["0"])[0]).lower() in ("1", "true", "yes")
                        self._send_json(
                            HTTPStatus.OK,
                            {"ok": True, "spine": outer.controller.collect_spine_board(project_id=proj_id, rescan=rescan)},
                        )
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": scrub_potential_secrets(str(exc))})
                    return

                if path == "/api/logs":
                    try:
                        qs = urllib.parse.parse_qs(parsed.query)
                        source = (qs.get("source") or ["all"])[0]
                        lines = int((qs.get("lines") or ["60"])[0])
                        self._send_json(
                            HTTPStatus.OK,
                            {"ok": True, "logs": outer.controller.collect_logs(source=source, max_lines=lines)},
                        )
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": scrub_potential_secrets(str(exc))})
                    return

                if path == "/api/pulse":
                    try:
                        self._send_json(HTTPStatus.OK, {"ok": True, "pulse": outer.controller.collect_pulse_status()})
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": scrub_potential_secrets(str(exc))})
                    return

                if path == "/health":
                    self._send_json(HTTPStatus.OK, {"ok": True, "service": "gemma-os-steampunk-dashboard"})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown endpoint {path}"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._assert_csrf_safe_post():
                    return
                path = self.path.split("?", 1)[0]
                try:
                    payload = self._read_json_body()
                except OverflowError as exc:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
                    return

                try:
                    if path == "/api/chat":
                        res = outer.controller.handle_chat(
                            message=str(payload.get("message", "")),
                            enable_thinking=payload.get("enable_thinking"),
                            enable_sandbox_tools=payload.get("enable_sandbox_tools"),
                        )
                        self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                        return

                    if path == "/api/recall":
                        res = outer.controller.handle_recall(
                            query=str(payload.get("query", "")),
                            max_slots=int(payload.get("max_slots", 6)),
                        )
                        self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                        return

                    if path == "/api/vault/seal":
                        res = outer.controller.handle_vault_seal(
                            key_name=str(payload.get("key_name", "")),
                            secret_value=str(payload.get("secret_value", "")),
                            description=str(payload.get("description", "")),
                        )
                        self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                        return

                    if path == "/api/orchestrator":
                        res = outer.controller.handle_orchestrator_action(str(payload.get("action", "")))
                        self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                        return

                    if path == "/api/voice":
                        res = outer.controller.handle_voice_action(str(payload.get("action", "")))
                        self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                        return

                    if path == "/api/spine":
                        res = outer.controller.handle_spine_action(payload)
                        self._send_json(HTTPStatus.OK, {"ok": True, "spine": res})
                        return

                    if path == "/api/pulse":
                        res = outer.controller.handle_pulse_action(payload)
                        self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                        return

                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown endpoint {path}"})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": scrub_potential_secrets(str(exc))})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": scrub_potential_secrets(str(exc))})

        return _DashboardHandler

    def start_in_background(self) -> threading.Thread:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self._thread

    def serve_forever(self) -> None:
        try:
            self._httpd.serve_forever()
        finally:
            self._httpd.server_close()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def run_dashboard_cli(cfg: GemmaOSConfig, *, host: Optional[str] = None, port: Optional[int] = None) -> int:
    srv = GemmaOSDashboardServer(cfg, host=host, port=port)
    sys.stdout.write(
        f"GemmaOS Space-Edge Steampunk Command Deck active at {srv.url}\n"
        "Press Ctrl+C to shut down.\n"
    )
    sys.stdout.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        sys.stdout.write("\nShutting down GemmaOS Steampunk Dashboard.\n")
    return 0
