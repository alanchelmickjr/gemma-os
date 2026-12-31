"""Build public Pulse cards from observed tabs, operator routes and local hook metadata."""
import hashlib
import json
from pathlib import Path
import shlex

from .agent_pen import normalize_label

# Digests of the hook sources inspected here. Never import or execute agent hooks.
# A registration or matching file does not attest to a particular execution.
_CLAUDE_HOOKS = {
    "PreToolUse": ("drift-judge.py", "5fec49b32b8a2340582ccd7debcdd3806e423bce2ba49d2357950165c2569c7a"),
    "Stop": ("ten-words.py", "7eeb6f88c250db5c6546963a97a6f766984940e3f0c9a7c0b5b0ae282ddace73"),
    "SessionStart": ("herdr-agent-state.sh", "4deaaa7b12399358d9506db6e6ee3fe9b6ef06abde94922f919056854511d9ba"),
}


def _registered(settings, event, path):
    if settings.get("disableAllHooks"):
        return False
    for group in settings["hooks"].get(event, []):
        for hook in group["hooks"]:
            if hook.get("type") != "command":
                continue
            cmd = shlex.split(hook["command"])
            if len(cmd) >= 2 and cmd[1] == str(path):
                return True
    return False


def inspect_claude_hooks(home):
    root = Path(home) / ".claude"
    try:
        config = json.loads((root / "settings.json").read_text())
    except (OSError, ValueError):
        config = None
    checks = []
    for event, (name, expected) in _CLAUDE_HOOKS.items():
        path = root / "hooks" / name
        state = "unknown"
        if config is not None:
            try:
                if not _registered(config, event, path):
                    state = "unregistered"
                elif path.is_file() and not path.is_symlink() and path.stat().st_size <= 262144:
                    actual = hashlib.sha256(path.read_bytes()).hexdigest()
                    state = "reviewed" if actual == expected else "changed"
                else:
                    state = "unavailable"
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                state = "unknown"
        checks.append({"event": event, "name": name, "source_status": state})
    return checks


def cards(ctrl, tabs, roster, hooks):
    """One card per live agent. Skills, eligibility and type capabilities are distinct."""
    result = []
    for tab in tabs:
        kind = tab["agent"]
        label = normalize_label(tab["label"])
        assigned = [r["skill"] for r in roster if r["label"] and normalize_label(r["label"]) == label]
        ready = [r["skill"] for r in roster if r.get("pane_id") == tab["pane_id"]]
        card = {
            "schema_version": 1, "type": kind, "label": tab["label"],
            "pane_id": tab["pane_id"], "tab_id": tab["tab_id"], "status": tab["status"],
            "permitted": tab["gemma_permitted"], "enabled": ctrl.get(kind + "_enabled") is True,
            "assigned_skills": assigned, "routable_skills": ready,
            "capabilities": [], "hooks": [],
        }
        if kind == "claude":
            card["hooks"] = hooks
            # Type-level information reported by the local Claude session.
            card["capabilities"] = [{"name": "code-review", "source": "agent_reported"}]
        elif kind == "agy":
            card["capabilities"] = [{"name": s, "source": "operator"} for s in ("code_planning", "implementation")]
        elif kind == "codex":
            card["capabilities"] = [{"name": s, "source": "operator"} for s in
                                    ("communication", "scheduling", "decision", "verification")]
        result.append(card)
    return result
