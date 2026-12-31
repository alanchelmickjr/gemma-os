"""Operator-owned skill assignments. A tab label identifies a role, a pane identifies a delivery."""
import re

from .gates import GateViolationError

# Existing work orders require an AGY claim and distinct Codex and Claude verdicts.
# Keep those identities separate from the operator's changeable Herdr tab labels.
PM_SKILLS = {"DECIDE": "decision", "BUILD": "implementation",
             "CODEX": "verification", "CLAUDE": "code_review", "DRIFT": "drift_review"}
REQUIRED_AGENT = {"implementation": "agy", "code_planning": "agy", "decision": "codex",
                  "verification": "codex", "code_review": "claude", "drift_review": "claude"}
BUILTINS = ("code_planning", "implementation", "decision", "verification",
            "code_review", "communication", "scheduling", "drift_review")
AGENTS = ("agy", "codex", "claude")
REVIEW_STAGES = ("CODEX", "CLAUDE", "DRIFT")
DEFAULT_LABELS = {"code_review": "claude_code_reviewer", "communication": "communication_scheduling",
                  "scheduling": "communication_scheduling"}


def normalize_label(value):
    return str(value or "").strip().lower()


def skill_name(value):
    name = re.sub(r"[ -]+", "_", normalize_label(value))
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name):
        raise ValueError("Use a skill name of 1 to 40 letters, digits or underscores")
    return name


def assignments(ctrl):
    if "skill_routes" not in ctrl:
        # A missing or private specialist must never fall back to the general tab.
        return {s: {"label": DEFAULT_LABELS.get(s, REQUIRED_AGENT.get(s)), "agent": REQUIRED_AGENT.get(s, "codex")}
                for s in BUILTINS}
    raw = ctrl["skill_routes"]
    return dict(raw) if isinstance(raw, dict) else {}


def route(ctrl, skill):
    name = skill_name(skill)
    entry = assignments(ctrl).get(name)
    if not isinstance(entry, dict) or not normalize_label(entry.get("label")):
        raise GateViolationError(f"{name} is unassigned in Pulse")
    label, agent = normalize_label(entry["label"]), entry.get("agent")
    if agent not in AGENTS or agent != REQUIRED_AGENT.get(name, agent):
        raise GateViolationError(f"{name} has an incompatible agent")
    allowed = ctrl.get("allowed_tab_labels")
    if not isinstance(allowed, list) or label not in {normalize_label(v) for v in allowed}:
        raise GateViolationError(f"{label} is private")
    if ctrl.get(agent + "_enabled") is not True:
        raise GateViolationError(f"{agent} is disabled")
    return label, agent


def resolve(ctrl, skill, agents):
    label, agent = route(ctrl, skill)
    matches = [a for a in agents if normalize_label(a.get("tab_label")) == label]
    if not matches:
        raise GateViolationError(f"{label} is offline")
    if len(matches) != 1:
        raise GateViolationError(f"{label} matches multiple agents")
    match = matches[0]
    if match.get("agent") != agent or not match.get("pane_id"):
        raise GateViolationError(f"{label} needs a live {agent} agent")
    if not match.get("permitted_for_gemma"):
        raise GateViolationError(f"{label} is unavailable or private")
    return match


def reassign(ctrl, skill, label, agents):
    """Only the operator can bind a skill to a currently permitted, unambiguous tab."""
    name = skill_name(skill)
    label = normalize_label(label)
    routes = assignments(ctrl)
    if not label:
        routes.pop(name, None)
        return routes
    if len(routes) >= 64 and name not in routes:
        raise ValueError("Remove an unused skill before adding another")
    target = next((a for a in agents if normalize_label(a.get("tab_label")) == label), {})
    routes[name] = {"label": label, "agent": target.get("agent")}
    resolve(dict(ctrl, skill_routes=routes), name, agents)
    if name in ("code_review", "drift_review"):
        other = "drift_review" if name == "code_review" else "code_review"
        if routes.get(other, {}).get("label") == label:
            raise GateViolationError("Use separate tabs for code review and drift review")
    return routes


def roster(ctrl, agents):
    routes = assignments(ctrl)
    rows = []
    for name in dict.fromkeys((*BUILTINS, *sorted(routes))):
        entry = routes.get(name)
        label = entry.get("label") if isinstance(entry, dict) else ""
        row = {"skill": name, "label": label, "required_agent": REQUIRED_AGENT.get(name)}
        try:
            match = resolve(ctrl, name, agents)
            row.update(pane_id=match["pane_id"], status=match.get("agent_status") or "unknown")
        except (ValueError, GateViolationError) as exc:
            row.update(status="unavailable", reason=str(exc))
        rows.append(row)
    return rows
