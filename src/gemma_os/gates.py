"""Deterministic boundary enforcement gates for GemmaOS.

Philosophy: 'Documents don't fix models; enforcement does. Enforce at the gate,
don't ask at the door.'
"""

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config import GemmaOSConfig


class GateViolationError(PermissionError):
    """Raised when an operation violates a deterministic GemmaOS boundary gate."""


def _normalize_real(path: str) -> str:
    return os.path.realpath(os.path.abspath(path))


def _is_within(child_real: str, parent_real: str) -> bool:
    parent_clean = parent_real.rstrip(os.sep)
    if not parent_clean:
        return True
    return child_real == parent_clean or child_real.startswith(parent_clean + os.sep)


class StorageBoundaryGate:
    """Blocks scratch, database, cache, and output writes outside the verified SSD."""

    _FORBIDDEN_PREFIXES = ("/tmp", "/var/tmp")

    def __init__(self, cfg: GemmaOSConfig) -> None:
        self.cfg = cfg
        self.storage_root_real = _normalize_real(cfg.storage_root)

    def assert_allowed_storage_path(self, target_path: str, purpose: str = "write") -> str:
        raw_abs = os.path.abspath(target_path)
        if not self.cfg.enforce_storage_boundary:
            return raw_abs

        for prefix in self._FORBIDDEN_PREFIXES:
            if raw_abs == prefix or raw_abs.startswith(prefix + os.sep):
                raise GateViolationError(
                    f"StorageBoundaryGate blocked {purpose} to forbidden system path '{raw_abs}'"
                )

        real_target = _normalize_real(target_path)
        if not _is_within(real_target, self.storage_root_real):
            raise GateViolationError(
                f"StorageBoundaryGate blocked {purpose} to '{target_path}' "
                f"(resolves to '{real_target}', outside verified storage root '{self.storage_root_real}')"
            )
        return real_target


@dataclass(frozen=True)
class WriteLease:
    """Explicit, bounded authorization required to mutate repository source files."""

    lease_id: str
    repo_root: str
    allowed_paths: List[str]
    forbidden_paths: List[str] = field(default_factory=list)
    granted: bool = True


class ArchitectReadOnlyGate:
    """Enforces Architect-By-Default read-only behavior unless a WriteLease is active."""

    def __init__(self, cfg: GemmaOSConfig) -> None:
        self.cfg = cfg

    def assert_mutation_allowed(
        self,
        target_path: str,
        lease: Optional[WriteLease] = None,
    ) -> None:
        if not self.cfg.architect_read_only_default and lease is None:
            return
        if lease is None or not lease.granted:
            raise GateViolationError(
                f"ArchitectReadOnlyGate blocked mutation of '{target_path}': "
                "GemmaOS runs in read-only architect mode by default without an active WriteLease."
            )

        repo_real = _normalize_real(lease.repo_root)
        repo_abs = os.path.abspath(lease.repo_root)
        target_real = (
            _normalize_real(target_path)
            if os.path.isabs(target_path)
            else _normalize_real(os.path.join(repo_real, target_path))
        )
        target_abs = (
            os.path.abspath(target_path)
            if os.path.isabs(target_path)
            else os.path.abspath(os.path.join(repo_abs, target_path))
        )

        for forbidden in lease.forbidden_paths:
            forb_real = (
                _normalize_real(forbidden)
                if os.path.isabs(forbidden)
                else _normalize_real(os.path.join(repo_real, forbidden))
            )
            forb_abs = (
                os.path.abspath(forbidden)
                if os.path.isabs(forbidden)
                else os.path.abspath(os.path.join(repo_abs, forbidden))
            )
            if _is_within(target_real, forb_real) or _is_within(target_abs, forb_abs):
                raise GateViolationError(
                    f"WriteLease '{lease.lease_id}' explicitly forbids mutating '{target_path}'"
                )

        allowed_ok = False
        for allowed in lease.allowed_paths:
            allow_real = (
                _normalize_real(allowed)
                if os.path.isabs(allowed)
                else _normalize_real(os.path.join(repo_real, allowed))
            )
            if _is_within(target_real, allow_real):
                allowed_ok = True
                break

        if not allowed_ok:
            raise GateViolationError(
                f"WriteLease '{lease.lease_id}' does not permit mutating '{target_path}'; "
                f"allowed scope: {lease.allowed_paths}"
            )


@dataclass
class SubagentWorkOrder:
    """Invariant II: Bounded work-order contract sent to stateless frontier subagents."""

    work_order_id: str
    issued_by_frame_id: str
    objective: str
    git_branch_required: str
    repo_root: str
    write_lease: WriteLease
    enforced_rules: List[str] = field(default_factory=list)
    required_commands: List[str] = field(default_factory=list)
    reject_unsolicited_files: bool = True
    local_review_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SubagentWorkOrderGate:
    """Validates outbound frontier subagent work orders and gates returned diffs."""

    _PROTECTED_BRANCHES = ("main", "master")

    def __init__(self, cfg: GemmaOSConfig) -> None:
        self.cfg = cfg
        self.read_only_gate = ArchitectReadOnlyGate(cfg)

    def validate_outbound_order(self, order: Optional[SubagentWorkOrder]) -> None:
        if not self.cfg.subagent_require_work_order_contract and order is None:
            return
        if order is None:
            raise GateViolationError(
                "SubagentWorkOrderGate rejected raw unbounded delegation: a SubagentWorkOrder is required."
            )
        if not order.work_order_id.strip() or not order.issued_by_frame_id.strip():
            raise GateViolationError("SubagentWorkOrder must link work_order_id and issued_by_frame_id.")
        if not order.objective.strip():
            raise GateViolationError("SubagentWorkOrder objective cannot be empty.")
        if self.cfg.block_main_branch_push and not order.local_review_only and order.git_branch_required.strip() in self._PROTECTED_BRANCHES:
            raise GateViolationError(
                f"SubagentWorkOrderGate blocked protected target branch '{order.git_branch_required}'. "
                "Subagents must work on a bounded feature branch."
            )
        if order.write_lease.granted and not order.write_lease.allowed_paths:
            raise GateViolationError(
                "SubagentWorkOrder with granted WriteLease must specify non-empty allowed_paths."
            )

    def verify_returned_changes(
        self,
        order: SubagentWorkOrder,
        changed_paths: Sequence[str],
        active_branch: Optional[str] = None,
    ) -> None:
        self.validate_outbound_order(order)
        if not self.cfg.subagent_verify_diff_at_gate:
            return

        if active_branch is not None and active_branch != order.git_branch_required:
            raise GateViolationError(
                f"Subagent returned changes on branch '{active_branch}', "
                f"expected '{order.git_branch_required}'"
            )

        if not changed_paths:
            return

        for path in changed_paths:
            self.read_only_gate.assert_mutation_allowed(path, lease=order.write_lease)
