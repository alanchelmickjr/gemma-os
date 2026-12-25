"""Proprioceptive episodic state capture & state-matching similarity.

Anchors every memory episode to actual machine, git/workspace, ML, and
extensible embodiment (vision/audio/kinematic) telemetry.
"""

import glob
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _read_available_ram_mib() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kib = int(line.split()[1])
                    return kib // 1024
    except OSError:
        pass
    return 0


def _read_fs_avail_mib(path: str) -> int:
    try:
        target = path if os.path.exists(path) else os.path.dirname(path) or "/"
        st = os.statvfs(target)
        return int((st.f_bavail * st.f_frsize) // (1024 * 1024))
    except OSError:
        return 0


def _read_max_thermal_c() -> Optional[float]:
    temps: List[float] = []
    for tpath in glob.glob("/sys/devices/virtual/thermal/thermal_zone*/temp"):
        try:
            with open(tpath, "r", encoding="utf-8") as fh:
                raw = float(fh.read().strip())
                val_c = raw / 1000.0 if raw > 200.0 else raw
                if 0.0 < val_c < 130.0:
                    temps.append(round(val_c, 1))
        except (OSError, ValueError):
            continue
    return max(temps) if temps else None


def _probe_git_state(repo_root: Optional[str], cmd_timeout_sec: float = 2.0) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "repo_root": repo_root,
        "git_branch": None,
        "head_sha": None,
        "dirty_file_count": 0,
        "dirty_files": [],
    }
    if not repo_root or not os.path.isdir(repo_root):
        return info
    try:
        branch = subprocess.run(
            ["git", "-C", repo_root, "symbolic-ref", "--short", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=cmd_timeout_sec,
            check=False,
        ).stdout.decode("utf-8", errors="replace").strip()
        if branch:
            info["git_branch"] = branch

        sha = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "--short", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=cmd_timeout_sec,
            check=False,
        ).stdout.decode("utf-8", errors="replace").strip()
        if sha:
            info["head_sha"] = sha

        status_out = subprocess.run(
            ["git", "-C", repo_root, "status", "--porcelain"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=cmd_timeout_sec,
            check=False,
        ).stdout.decode("utf-8", errors="replace").splitlines()
        dirty = [ln[3:].strip() for ln in status_out if len(ln) > 3]
        info["dirty_file_count"] = len(dirty)
        info["dirty_files"] = dirty[:25]
    except (OSError, subprocess.SubprocessError):
        pass
    return info


@dataclass
class ProprioceptiveSnapshot:
    created_at_epoch: float
    repo_root: Optional[str] = None
    git_branch: Optional[str] = None
    head_sha: Optional[str] = None
    dirty_file_count: int = 0
    dirty_files: List[str] = field(default_factory=list)
    active_symbols: List[str] = field(default_factory=list)
    ram_avail_mib: int = 0
    ssd_avail_mib: int = 0
    emmc_avail_mib: int = 0
    max_thermal_c: Optional[float] = None
    last_exit_code: int = 0
    active_experiment_metrics: Dict[str, float] = field(default_factory=dict)
    visual_scene_digest: Optional[str] = None
    audio_scene_digest: Optional[str] = None
    kinematic_state_digest: Optional[str] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "ProprioceptiveSnapshot":
        data = json.loads(payload)
        return cls(**data)


class ProprioceptiveSensor:
    """Captures embodied hardware, filesystem, git, and ML state snapshots."""

    def __init__(self, storage_root: str, default_repo_root: Optional[str] = None) -> None:
        self.storage_root = storage_root
        self.default_repo_root = default_repo_root

    def capture(
        self,
        repo_root: Optional[str] = None,
        last_exit_code: int = 0,
        active_symbols: Optional[List[str]] = None,
        active_experiment_metrics: Optional[Dict[str, float]] = None,
        visual_scene_digest: Optional[str] = None,
        audio_scene_digest: Optional[str] = None,
        kinematic_state_digest: Optional[str] = None,
        now_epoch: Optional[float] = None,
    ) -> ProprioceptiveSnapshot:
        target_repo = repo_root if repo_root is not None else self.default_repo_root
        git_info = _probe_git_state(target_repo)
        return ProprioceptiveSnapshot(
            created_at_epoch=now_epoch if now_epoch is not None else time.time(),
            repo_root=git_info["repo_root"],
            git_branch=git_info["git_branch"],
            head_sha=git_info["head_sha"],
            dirty_file_count=git_info["dirty_file_count"],
            dirty_files=git_info["dirty_files"],
            active_symbols=list(active_symbols or []),
            ram_avail_mib=_read_available_ram_mib(),
            ssd_avail_mib=_read_fs_avail_mib(self.storage_root),
            emmc_avail_mib=_read_fs_avail_mib("/"),
            max_thermal_c=_read_max_thermal_c(),
            last_exit_code=int(last_exit_code),
            active_experiment_metrics=dict(active_experiment_metrics or {}),
            visual_scene_digest=visual_scene_digest,
            audio_scene_digest=audio_scene_digest,
            kinematic_state_digest=kinematic_state_digest,
        )


def proprioceptive_similarity(
    past: Optional[ProprioceptiveSnapshot],
    current: Optional[ProprioceptiveSnapshot],
) -> float:
    """Computes state congruence in [0.0, 1.0] between two proprioceptive snapshots.

    Rewards matching repository, active branch, overlapping active symbols/files,
    and matching error/fault regime (both failing vs. both healthy).
    """
    if past is None or current is None:
        return 0.5

    score = 0.0
    weight_total = 0.0

    # 1. Repository & branch alignment (0.40)
    weight_total += 0.40
    if past.repo_root and current.repo_root and past.repo_root == current.repo_root:
        score += 0.20
        if past.git_branch and current.git_branch and past.git_branch == current.git_branch:
            score += 0.20
    elif past.repo_root is None and current.repo_root is None:
        score += 0.20

    # 2. Active symbol / dirty file overlap (0.30)
    weight_total += 0.30
    past_items = set(past.active_symbols) | set(past.dirty_files)
    curr_items = set(current.active_symbols) | set(current.dirty_files)
    if past_items and curr_items:
        overlap = len(past_items & curr_items) / float(len(past_items | curr_items))
        score += 0.30 * overlap
    elif not past_items and not curr_items:
        score += 0.15

    # 3. Execution health / exit-code regime alignment (0.20)
    weight_total += 0.20
    past_failed = past.last_exit_code != 0
    curr_failed = current.last_exit_code != 0
    if past_failed == curr_failed:
        score += 0.20 if (past.last_exit_code == current.last_exit_code) else 0.14

    # 4. Embodiment digest alignment when sensors are active (0.10)
    weight_total += 0.10
    emb_matches = 0
    emb_active = 0
    for attr in ("visual_scene_digest", "audio_scene_digest", "kinematic_state_digest"):
        pv = getattr(past, attr)
        cv = getattr(current, attr)
        if pv is not None or cv is not None:
            emb_active += 1
            if pv == cv:
                emb_matches += 1
    if emb_active > 0:
        score += 0.10 * (emb_matches / float(emb_active))
    else:
        score += 0.05

    return max(0.0, min(1.0, score / weight_total))
