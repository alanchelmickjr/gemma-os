"""Source checks and immutable Git evidence shared by the steward and PM."""
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import PurePosixPath

from .gates import GateViolationError, StorageBoundaryGate
from .vault import scrub_potential_secrets


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git(repo, *args, timeout=8):
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", repo, *args],
            stderr=subprocess.PIPE, timeout=timeout,
        ).decode("utf-8", "strict").rstrip("\n")
    except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None)
        reason = detail.decode(errors="replace")[:300] if detail else str(exc)
        raise GateViolationError(f"Cannot verify Git {args[0]} in {repo}: {reason}") from exc


def repository_head(repo):
    if os.path.realpath(git(repo, "rev-parse", "--show-toplevel")) != os.path.realpath(repo):
        raise GateViolationError("Project must identify the Git repository root")
    if git(repo, "symbolic-ref", "--short", "HEAD") != "main":
        raise GateViolationError("Coding work orders require local main")
    return git(repo, "rev-parse", "--verify", "HEAD^{commit}")


def submitted_diff(repo, base, supplied):
    sha = repository_head(repo)
    if not re.fullmatch("[0-9a-f]{7,64}", supplied or "") or not sha.startswith(supplied):
        raise GateViolationError("Submit the commit SHA currently checked out on main")
    if not base or base == sha:
        raise GateViolationError("The work order requires a new commit after its recorded base")
    git(repo, "merge-base", "--is-ancestor", base, sha)
    if git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise GateViolationError("Commit or set aside pending changes before submitting")
    changed = git(repo, "diff", "--no-renames", "--name-only", "-z", base, sha, "--")
    paths = [p for p in changed.split("\0") if p]
    if not paths:
        raise GateViolationError("Empty work order diff")
    return sha, paths


def run_check(cfg, repo, sha, command):
    """Test a private clean checkout of the reviewed commit, never the mutable worker tree."""
    from .sandbox import GemmaBubblewrapSandbox

    if not command or not command.strip():
        raise GateViolationError("Missing acceptance command")
    StorageBoundaryGate(cfg).assert_allowed_storage_path(cfg.tmp_dir, "create verification checkout")
    os.makedirs(cfg.tmp_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cfg.tmp_dir, prefix="pm-check-") as root:
        checkout = os.path.join(root, "source")
        git(root, "clone", "--quiet", "--no-local", "--single-branch", "--branch", "main",
            "--no-checkout", "--", repo, checkout, timeout=60)
        git(checkout, "-c", "core.hooksPath=/dev/null", "checkout", "--quiet", "--detach", sha)
        if git(checkout, "rev-parse", "HEAD") != sha:
            raise GateViolationError("Acceptance checkout changed")
        isolated = dataclasses.replace(cfg, sandbox_home_dir=os.path.join(root, "workspace"),
                                       sandbox_tmp_dir=os.path.join(root, "scratch"))
        result = GemmaBubblewrapSandbox(isolated).exec_command(
            "ulimit -c 0\n" + command, cwd=checkout, timeout_sec=180, write_lease=None,
            share_net=False, expose_herdr=False, acceptance=True,
        )
        output = "\n".join(filter(None, (result["stdout"], result["stderr"])))
        code = result["return_code"]
        return (code if result["ok"] or code else -1), scrub_potential_secrets(output[-1600:])


class EvidenceSteward:
    """Extractive research. A verified quote attests only to what its source says."""

    def __init__(self, graph):
        self.graph = graph
        self.db = graph._conn

    def record_document(self, fetched):
        # Only actual successful fetches can issue a source ID. Search snippets are not evidence.
        url = fetched.get("url", "")
        content = scrub_potential_secrets(fetched.get("content", ""))
        if (not fetched.get("ok") or not url.startswith("https://") or
                not 200 <= fetched.get("status_code", 0) < 300 or not content.strip()):
            return None
        ref = "doc:" + digest(url + "\n" + content)
        with self.graph._lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO pm_documents VALUES(?,?,?,?)",
                            (ref, scrub_potential_secrets(url), content, time.time()))
        return ref

    def find(self, quote, project_id=None, ref=None):
        """Bounded lookup in a named source or tracked project documentation."""
        quote = str(quote or "").strip()
        if not quote or len(quote) > 2000:
            raise ValueError("Supply a nonempty excerpt of at most 2000 characters")
        if ref:
            hit = self.research(ref, project_id, quote)
            return [hit] if hit else []
        with self.graph._lock:
            project = self.db.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
        if not project or len(quote) < 8:
            raise ValueError("Choose a project and at least eight characters to search documentation")
        paths = git(project["repo_path"], "ls-tree", "--name-only", "-rz", "HEAD", "--",
                    "README.md", "docs/").split("\0")
        hits = []
        for path in [p for p in paths if p.endswith((".md", ".txt", ".rst"))
                     and not any(t.startswith(".") for t in p.split("/"))][:32]:
            hit = self.research("repo:" + path, project_id, quote)
            if hit:
                hits.append(hit)
            if len(hits) == 3:
                break
        return hits

    def research(self, ref, project_id, *quotes, command=None):
        """Re-read a tracked spec, operator statement, or retrieved document and bind exact excerpts."""
        ref = str(ref or "").strip()
        if not ref or not all(str(q or "").strip() for q in quotes):
            return None
        with self.graph._lock:
            project = self.db.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
            origin = ref
            if ref.startswith("repo:") and project:
                path = ref[5:]
                if not path or PurePosixPath(path).is_absolute() or any(
                    part.startswith(".") or not part for part in path.split("/")
                ):
                    raise GateViolationError("Use a non-hidden tracked file relative to the project")
                repo = project["repo_path"]
                spec = f"HEAD:{path}"
                if git(repo, "cat-file", "-t", spec) != "blob" or int(git(repo, "cat-file", "-s", spec)) > 524288:
                    raise GateViolationError("Evidence must be a text file of at most 512 KiB")
                text = scrub_potential_secrets(git(repo, "cat-file", "blob", spec))
                origin = f"{project_id}/{path}"
            elif ref.startswith("turn:") and ref[5:].isdigit():
                row = self.db.execute(
                    "SELECT user_text FROM temporal_dialogue_stream WHERE turn_id=? AND channel IN ('TEXT','VOICE')",
                    (ref[5:],),
                ).fetchone()
                if not row:
                    return None
                text = row[0]
            elif ref.startswith("doc:"):
                row = self.db.execute("SELECT url,body FROM pm_documents WHERE ref=?", (ref,)).fetchone()
                if not row:
                    return None
                origin, text = row
            else:
                return None
        excerpts = [str(q).strip() for q in quotes]
        if command and not any(line.strip().strip(chr(96)) == command for line in text.splitlines()):
            return None
        if not all(q in text for q in excerpts):
            return None
        return {"ref": ref, "origin": origin, "sha256": digest(text),
                "quote": excerpts[-1][:600], "checked_at": time.time()}

    def task_evidence(self, project_id, title, description, check, ref, *, confirmed=False):
        if not all(str(v or "").strip() for v in (project_id, title, description, check)):
            return None
        with self.graph._lock:
            project = self.db.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
        if not project:
            return None
        # Never derive executable instructions from a web document.
        if confirmed:
            evidence = {"ref": "dashboard", "origin": "Operator-confirmed task",
                        "quote": description[:600], "checked_at": time.time()}
        else:
            if str(ref).startswith("doc:"):
                return None
            # A missing citation may be resolved from tracked documentation, never a guessed command.
            refs = [ref] if ref else [r["ref"] for r in self.find(description, project_id)] if len(description) >= 8 else []
            evidence = None
            for candidate in refs:
                evidence = self.research(candidate, project_id, title, description,
                                         command=check if check != project["test_command"] else None)
                if evidence:
                    break
        if evidence:
            evidence["brief_sha256"] = digest(json.dumps(
                [project_id, project["repo_path"], title, description, check], ensure_ascii=False))
        return evidence

    def current(self, task):
        stored = json.loads(task["evidence_json"] or "null")
        if not stored:
            return False
        current = self.task_evidence(task["project_id"], task["title"], task["description"],
                                     task["acceptance_check"], stored["ref"],
                                     confirmed=stored["ref"] == "dashboard")
        return bool(current and current["brief_sha256"] == stored.get("brief_sha256")
                    and current.get("sha256") == stored.get("sha256"))
