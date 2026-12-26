"""Outbound Frontier Subagent Harness (Desktop Gemma -> Antigravity agy / Gemini CLI).

Implements Section 4 of docs/BIDIRECTIONAL_BRIDGE_MCP.md and Invariant II:
- Never forwards raw unbounded chat to a frontier model.
- Enforces --mode plan / --approval-mode plan when WriteLease.granted is False.
- Pins subprocess TMPDIR and logs strictly to the verified SSD.
- Audits git branch & changed files before/after execution via SubagentWorkOrderGate.
- Records verified episode outcomes back into SalienceMemoryGraph.
"""

import json
import os
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .config import DesktopGemmaConfig
from .gates import (
    GateViolationError,
    StorageBoundaryGate,
    SubagentWorkOrder,
    SubagentWorkOrderGate,
)
from .memory_graph import SalienceMemoryGraph
from .salience import SalienceSignals

ExecResult = Tuple[int, str, str]
ExecFn = Callable[[List[str], str, Dict[str, str], float], ExecResult]


def _default_exec(
    cmd: List[str],
    cwd: str,
    env: Dict[str, str],
    timeout_sec: float,
) -> ExecResult:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_sec,
        check=False,
    )
    return (
        int(proc.returncode),
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def _git_dirty_set_and_branch(repo_root: str, timeout_sec: float = 3.0) -> Tuple[Optional[str], Set[str]]:
    if not os.path.isdir(os.path.join(repo_root, ".git")) and not os.path.isfile(os.path.join(repo_root, ".git")):
        return None, set()
    branch_proc = subprocess.run(
        ["git", "-C", repo_root, "symbolic-ref", "--short", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout_sec,
        check=False,
    )
    branch = branch_proc.stdout.decode("utf-8", errors="replace").strip() or None
    st_proc = subprocess.run(
        ["git", "-C", repo_root, "status", "--porcelain"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout_sec,
        check=False,
    )
    files: Set[str] = set()
    for line in st_proc.stdout.decode("utf-8", errors="replace").splitlines():
        if len(line) > 3:
            path_part = line[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip()
            files.add(path_part)
    return branch, files


class FrontierSubagentRunner:
    """Dispatches bounded SubagentWorkOrders from Desktop Gemma to agy or gemini CLI."""

    def __init__(
        self,
        cfg: DesktopGemmaConfig,
        graph: SalienceMemoryGraph,
        exec_fn: Optional[ExecFn] = None,
    ) -> None:
        self.cfg = cfg
        self.graph = graph
        self.storage_gate = StorageBoundaryGate(cfg)
        self.wo_gate = SubagentWorkOrderGate(cfg)
        self.exec_fn: ExecFn = exec_fn or _default_exec

    def format_work_order_prompt(self, order: SubagentWorkOrder) -> str:
        mode_str = (
            "WRITE_LEASE_GRANTED (Strictly scoped to allowed_paths)"
            if order.write_lease.granted
            else "READ_ONLY_PLAN_HARNESS (Do NOT modify any files)"
        )
        envelope = {
            "work_order_id": order.work_order_id,
            "issued_by_frame_id": order.issued_by_frame_id,
            "execution_mode": mode_str,
            "git_branch_required": order.git_branch_required,
            "objective": order.objective,
            "allowed_paths": order.write_lease.allowed_paths,
            "forbidden_paths": order.write_lease.forbidden_paths,
            "enforced_rules": order.enforced_rules,
            "required_commands": order.required_commands,
        }
        return (
            "DESKTOP_GEMMA_SUBAGENT_WORK_ORDER:\n"
            "Execute ONLY the objective below within the declared boundaries. "
            "Do not touch files outside allowed_paths or offer unsolicited refactors.\n\n"
            + json.dumps(envelope, indent=2)
        )

    def build_cli_command(
        self,
        order: SubagentWorkOrder,
        provider: Optional[str] = None,
    ) -> List[str]:
        self.wo_gate.validate_outbound_order(order)
        prov = (provider or self.cfg.frontier_default_provider).strip().lower()
        prompt = self.format_work_order_prompt(order)

        os.makedirs(self.cfg.log_dir, exist_ok=True)
        log_file = os.path.join(self.cfg.log_dir, f"subagent_{order.work_order_id}.log")
        self.storage_gate.assert_allowed_storage_path(log_file, purpose="subagent log file")

        if prov == "agy":
            agy_mode = "accept-edits" if order.write_lease.granted else "plan"
            return [
                self.cfg.agy_cli_bin,
                "--print",
                "--mode",
                agy_mode,
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--log-file",
                log_file,
                prompt,
            ]
        if prov == "gemini":
            gem_mode = "auto_edit" if order.write_lease.granted else "plan"
            return [
                self.cfg.gemini_cli_bin,
                "--approval-mode",
                gem_mode,
                "-p",
                prompt,
            ]
        raise ValueError(f"Unsupported frontier provider '{prov}'; expected 'agy' or 'gemini'.")

    def dispatch(
        self,
        order: SubagentWorkOrder,
        *,
        provider: Optional[str] = None,
        extra_changed_paths: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Executes a bounded SubagentWorkOrder, verifies git diff scope, and records memory."""
        cmd = self.build_cli_command(order, provider=provider)
        os.makedirs(self.cfg.tmp_dir, exist_ok=True)
        self.storage_gate.assert_allowed_storage_path(self.cfg.tmp_dir, purpose="subagent TMPDIR")

        cwd = order.repo_root if os.path.isdir(order.repo_root) else self.cfg.storage_root
        pre_branch, pre_dirty = _git_dirty_set_and_branch(cwd)

        env = dict(os.environ)
        env["TMPDIR"] = self.cfg.tmp_dir
        env["DESKTOP_GEMMA_SUBAGENT_ACTIVE"] = "1"

        rc, stdout, stderr = self.exec_fn(cmd, cwd, env, self.cfg.subagent_timeout_seconds)
        post_branch, post_dirty = _git_dirty_set_and_branch(cwd)

        delta_paths = sorted((post_dirty - pre_dirty) | set(extra_changed_paths or ()))

        # Deterministic Return Gate: verify branch + changed file scope BEFORE accepting!
        gate_passed = True
        gate_error: Optional[str] = None
        try:
            self.wo_gate.verify_returned_changes(
                order,
                changed_paths=delta_paths,
                active_branch=post_branch if post_branch is not None else pre_branch,
            )
        except GateViolationError as exc:
            gate_passed = False
            gate_error = str(exc)

        signals = SalienceSignals(
            prediction_error=0.5,
            consequence=0.9 if (rc != 0 or not gate_passed) else 0.7,
            commitment_loop=0.7,
            rule_touch=0.8 if not gate_passed else 0.4,
        )
        status_tag = "ACCEPTED" if (rc == 0 and gate_passed) else "REJECTED"
        summary = (
            f"Subagent {provider or self.cfg.frontier_default_provider} [{order.work_order_id}] "
            f"{status_tag}: {order.objective[:110]}"
        )
        mem_node_id = self.graph.ingest_node(
            kind="DECISION" if status_tag == "ACCEPTED" else "CORRECTION",
            summary=summary,
            signals=signals,
            detail={
                "work_order_id": order.work_order_id,
                "return_code": rc,
                "changed_paths": delta_paths,
                "gate_passed": gate_passed,
                "gate_error": gate_error,
            },
        )

        if not gate_passed:
            raise GateViolationError(gate_error or "Subagent return gate rejected changes")

        return {
            "work_order_id": order.work_order_id,
            "provider": provider or self.cfg.frontier_default_provider,
            "command": cmd[:6],
            "return_code": rc,
            "changed_paths": delta_paths,
            "memory_node_id": mem_node_id,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
        }
