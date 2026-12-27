"""Multi-Language Structural Code-Intelligence Outline Analyzer (`symbol_outline`).

Implements `TSK-011` under `R-ELEGANCE-SIMPLICITY`:
Gives Gemma-Prime compact (~150-token), line-accurate architectural comprehension
across **Python** (`.py`, `.pyi`), **TypeScript / JavaScript** (`.ts`, `.tsx`,
`.js`, `.jsx`, `.mjs`, `package.json`), and **Rust** (`.rs`, `Cargo.toml`)
without burning thousands of context tokens reading raw source files.
"""

import ast
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional

from .vault import scrub_potential_secrets

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "target",
    "dist",
    "build",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}

_SKIP_FILES = {".env", ".vault.key", "vault.aes256gcm", "gos.sock"}

_EXT_TO_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".rs": "rust",
}

# TypeScript / JavaScript structural patterns
_TS_IMPORT_RE = re.compile(r"^\s*import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]")
_TS_DECL_RE = re.compile(
    r"^(?P<indent>\s*)(?P<export>export\s+(?:default\s+)?)?"
    r"(?:(?P<async>async)\s+)?"
    r"(?P<kind>interface|type|enum|class|abstract\s+class|function)\s+"
    r"(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)(?P<rest>[^{;]*)"
)
_TS_ARROW_RE = re.compile(
    r"^\s*(?P<export>export\s+)?const\s+(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)"
    r"\s*(?::\s*[^=]+)?=\s*(?P<async>async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::\s*[^=]+)?=>"
)
_TS_METHOD_RE = re.compile(
    r"^\s{2,6}(?:(?:public|private|protected|static|readonly|override|async|get|set)\s+)*"
    r"(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]+>)?\((?P<params>[^)]*)\)\s*(?::\s*(?P<ret>[^{;]+))?\{"
)
_TS_CONTROL_WORDS = {"if", "for", "while", "switch", "catch", "return"}

# Rust structural patterns
_RS_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+([^;]+);")
_RS_MOD_RE = re.compile(r"^\s*(?P<vis>pub(?:\([^)]+\))?\s+)?mod\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*[;{]")
_RS_DERIVE_RE = re.compile(r"^\s*#\[derive\(([^)]+)\)\]")
_RS_TYPE_ITEM_RE = re.compile(
    r"^\s*(?P<vis>pub(?:\([^)]+\))?\s+)?(?P<kind>struct|enum|trait|type)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?P<generics><[^{;(=]+>)?"
)
_RS_IMPL_RE = re.compile(r"^\s*(?:unsafe\s+)?impl(?P<head>[^{]+)\{")
_RS_FN_RE = re.compile(
    r"^(?P<indent>\s*)(?P<vis>pub(?:\([^)]+\))?\s+)?(?P<qual>(?:const\s+|async\s+|unsafe\s+)*)"
    r"fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?P<sig>[^{;]*)"
)
_RS_MACRO_RE = re.compile(r"^\s*macro_rules!\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)")


def _compact_ws(text: str) -> str:
    return " ".join(text.strip().split())


def _unparse_py_expr(node: ast.AST, source: str = "") -> str:
    if hasattr(ast, "unparse"):
        return str(getattr(ast, "unparse")(node))
    if source and hasattr(ast, "get_source_segment"):
        seg = ast.get_source_segment(source, node)
        if seg:
            return _compact_ws(seg)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_unparse_py_expr(node.value, source)}.{node.attr}"
    return "..."


def _format_py_args(args: ast.arguments, source: str = "") -> str:
    parts: List[str] = []
    pos_args = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(pos_args) - len(args.defaults)
    for idx, a in enumerate(pos_args):
        piece = a.arg
        if a.annotation is not None:
            piece += f": {_unparse_py_expr(a.annotation, source)}"
        if idx >= defaults_offset:
            piece += "=..."
        parts.append(piece)
    if args.vararg is not None:
        va = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            va += f": {_unparse_py_expr(args.vararg.annotation, source)}"
        parts.append(va)
    elif args.kwonlyargs:
        parts.append("*")
    for ka, kd in zip(args.kwonlyargs, args.kw_defaults):
        piece = ka.arg
        if ka.annotation is not None:
            piece += f": {_unparse_py_expr(ka.annotation, source)}"
        if kd is not None:
            piece += "=..."
        parts.append(piece)
    if args.kwarg is not None:
        kw = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            kw += f": {_unparse_py_expr(args.kwarg.annotation, source)}"
        parts.append(kw)
    joined = ", ".join(parts)
    return joined if len(joined) <= 110 else joined[:107] + "..."


def _format_py_func(node: ast.AST, source: str = "") -> Dict[str, Any]:
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {_unparse_py_expr(node.returns, source)}" if node.returns is not None else ""
    sig = f"{prefix} {node.name}({_format_py_args(node.args, source)}){ret}"
    decs = [f"@{_unparse_py_expr(d, source)}" for d in node.decorator_list[:3]]
    return {
        "kind": "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
        "name": node.name,
        "line": int(node.lineno),
        "end_line": int(getattr(node, "end_lineno", node.lineno) or node.lineno),
        "signature": sig,
        "decorators": decs,
    }


def analyze_python_source(source: str, path: str) -> Dict[str, Any]:
    total_lines = len(source.splitlines())
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return {
            "ok": False,
            "language": "python",
            "path": path,
            "total_lines": total_lines,
            "error": f"Python SyntaxError at line {exc.lineno}: {exc.msg}",
        }

    imports: List[str] = []
    symbols: List[Dict[str, Any]] = []
    idioms: set = set()
    typed_funcs = 0
    total_funcs = 0

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            imports.append(mod)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            total_funcs += 1
            if node.returns is not None or any(a.annotation is not None for a in node.args.args):
                typed_funcs += 1
            if isinstance(node, ast.AsyncFunctionDef):
                idioms.add("async/await")
            f_item = _format_py_func(node, source)
            for d in f_item["decorators"]:
                if "contextmanager" in d:
                    idioms.add("contextmanager")
            symbols.append(f_item)
        elif isinstance(node, ast.ClassDef):
            bases = [_unparse_py_expr(b, source) for b in node.bases]
            decs = [f"@{_unparse_py_expr(d, source)}" for d in node.decorator_list[:3]]
            if any("dataclass" in d for d in decs):
                idioms.add("dataclass")
            if any(b in ("Protocol", "ABC") or b.endswith((".Protocol", ".ABC")) for b in bases):
                idioms.add("interface_protocol")
            methods: List[Dict[str, Any]] = []
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    total_funcs += 1
                    if child.returns is not None or any(a.annotation is not None for a in child.args.args[1:]):
                        typed_funcs += 1
                    if isinstance(child, ast.AsyncFunctionDef):
                        idioms.add("async/await")
                    m_info = _format_py_func(child, source)
                    methods.append(
                        {
                            "name": m_info["name"],
                            "line": m_info["line"],
                            "signature": m_info["signature"],
                        }
                    )
            base_str = f"({', '.join(bases)})" if bases else ""
            symbols.append(
                {
                    "kind": "class",
                    "name": node.name,
                    "line": int(node.lineno),
                    "end_line": int(getattr(node, "end_lineno", node.lineno) or node.lineno),
                    "signature": f"class {node.name}{base_str}",
                    "decorators": decs,
                    "methods": methods,
                }
            )

    if total_funcs > 0 and typed_funcs == total_funcs:
        idioms.add("strict_type_annotations")
    elif typed_funcs > 0:
        idioms.add("type_annotations")

    return {
        "ok": True,
        "language": "python",
        "path": path,
        "total_lines": total_lines,
        "imports": sorted(set(imports))[:25],
        "idioms": sorted(idioms),
        "symbols": symbols,
    }


def analyze_ts_js_source(source: str, path: str, language: str) -> Dict[str, Any]:
    lines = source.splitlines()
    imports: List[str] = []
    symbols: List[Dict[str, Any]] = []
    idioms: set = set()
    in_block_comment = False

    for lineno, raw_line in enumerate(lines, start=1):
        line = raw_line
        if in_block_comment:
            if "*/" in line:
                line = line.split("*/", 1)[1]
                in_block_comment = False
            else:
                continue
        if "/*" in line:
            before, after = line.split("/*", 1)
            if "*/" in after:
                line = before + " " + after.split("*/", 1)[1]
            else:
                line = before
                in_block_comment = True
        line = line.split("//", 1)[0].rstrip()
        if not line.strip():
            continue

        m_imp = _TS_IMPORT_RE.match(line)
        if m_imp:
            imports.append(m_imp.group(1))
            idioms.add("es_modules")
            continue

        m_decl = _TS_DECL_RE.match(line)
        if m_decl:
            exported = bool(m_decl.group("export"))
            is_async = bool(m_decl.group("async"))
            kind_raw = _compact_ws(m_decl.group("kind"))
            name = m_decl.group("name")
            rest = _compact_ws(m_decl.group("rest")).rstrip("{").strip()
            if kind_raw in ("interface", "type", "enum"):
                idioms.add("typescript_type_system")
            if is_async:
                idioms.add("async/await")
            if exported:
                idioms.add("named_exports")
            sig_prefix = ("export " if exported else "") + ("async " if is_async else "")
            symbols.append(
                {
                    "kind": kind_raw.replace(" ", "_"),
                    "name": name,
                    "line": lineno,
                    "exported": exported,
                    "signature": _compact_ws(f"{sig_prefix}{kind_raw} {name} {rest}")[:130],
                }
            )
            continue

        m_arrow = _TS_ARROW_RE.match(line)
        if m_arrow:
            exported = bool(m_arrow.group("export"))
            is_async = bool(m_arrow.group("async"))
            name = m_arrow.group("name")
            if is_async:
                idioms.add("async/await")
            if path.endswith((".tsx", ".jsx")) and name[:1].isupper():
                idioms.add("jsx_component")
            symbols.append(
                {
                    "kind": "arrow_function",
                    "name": name,
                    "line": lineno,
                    "exported": exported,
                    "signature": _compact_ws(line.rstrip("{"))[:130],
                }
            )
            continue

        m_meth = _TS_METHOD_RE.match(line)
        if m_meth and m_meth.group("name") not in _TS_CONTROL_WORDS:
            symbols.append(
                {
                    "kind": "method",
                    "name": m_meth.group("name"),
                    "line": lineno,
                    "signature": _compact_ws(line.rstrip("{"))[:120],
                }
            )

    return {
        "ok": True,
        "language": language,
        "path": path,
        "total_lines": len(lines),
        "imports": sorted(set(imports))[:25],
        "idioms": sorted(idioms),
        "symbols": symbols,
    }


def analyze_rust_source(source: str, path: str) -> Dict[str, Any]:
    lines = source.splitlines()
    uses: List[str] = []
    symbols: List[Dict[str, Any]] = []
    idioms: set = set()
    pending_derives: List[str] = []
    in_block_comment = False

    if "Result<" in source or "-> Result" in source or "anyhow::Result" in source:
        idioms.add("result_error_propagation")
    if "Send" in source and "Sync" in source:
        idioms.add("send_sync_concurrency")
    if "#[tokio::" in source or "tokio::" in source:
        idioms.add("tokio_async_runtime")

    for lineno, raw_line in enumerate(lines, start=1):
        line = raw_line
        if in_block_comment:
            if "*/" in line:
                line = line.split("*/", 1)[1]
                in_block_comment = False
            else:
                continue
        if "/*" in line:
            before, after = line.split("/*", 1)
            if "*/" in after:
                line = before + " " + after.split("*/", 1)[1]
            else:
                line = before
                in_block_comment = True
        line = line.split("//", 1)[0].rstrip()
        if not line.strip():
            continue

        m_der = _RS_DERIVE_RE.match(line)
        if m_der:
            pending_derives = [d.strip() for d in m_der.group(1).split(",") if d.strip()]
            idioms.add("derive_macros")
            continue

        m_use = _RS_USE_RE.match(line)
        if m_use:
            uses.append(_compact_ws(m_use.group(1)))
            continue

        m_mod = _RS_MOD_RE.match(line)
        if m_mod:
            symbols.append(
                {
                    "kind": "mod",
                    "name": m_mod.group("name"),
                    "line": lineno,
                    "public": bool(m_mod.group("vis")),
                    "signature": _compact_ws(line.rstrip("{;")),
                }
            )
            pending_derives = []
            continue

        m_type = _RS_TYPE_ITEM_RE.match(line)
        if m_type:
            kind = m_type.group("kind")
            if kind == "trait":
                idioms.add("trait_polymorphism")
            item: Dict[str, Any] = {
                "kind": kind,
                "name": m_type.group("name"),
                "line": lineno,
                "public": bool(m_type.group("vis")),
                "signature": _compact_ws(line.rstrip("{;"))[:130],
            }
            if pending_derives:
                item["derives"] = list(pending_derives)
                pending_derives = []
            symbols.append(item)
            continue

        m_impl = _RS_IMPL_RE.match(line)
        if m_impl:
            head = _compact_ws(m_impl.group("head"))
            if " for " in head:
                idioms.add("trait_polymorphism")
            symbols.append(
                {
                    "kind": "impl",
                    "name": head,
                    "line": lineno,
                    "signature": f"impl {head}"[:130],
                }
            )
            pending_derives = []
            continue

        m_fn = _RS_FN_RE.match(line)
        if m_fn:
            qual = _compact_ws(m_fn.group("qual") or "")
            if "async" in qual:
                idioms.add("async/await")
            if "unsafe" in qual:
                idioms.add("unsafe_ffi_or_ptr")
            is_method = len(m_fn.group("indent") or "") >= 4
            symbols.append(
                {
                    "kind": "method" if is_method else "fn",
                    "name": m_fn.group("name"),
                    "line": lineno,
                    "public": bool(m_fn.group("vis")),
                    "signature": _compact_ws(line.rstrip("{;"))[:130],
                }
            )
            pending_derives = []
            continue

        m_mac = _RS_MACRO_RE.match(line)
        if m_mac:
            idioms.add("declarative_macros")
            symbols.append(
                {
                    "kind": "macro",
                    "name": m_mac.group("name"),
                    "line": lineno,
                    "signature": f"macro_rules! {m_mac.group('name')}",
                }
            )
            pending_derives = []
            continue

        if not line.lstrip().startswith("#["):
            pending_derives = []

    return {
        "ok": True,
        "language": "rust",
        "path": path,
        "total_lines": len(lines),
        "imports": uses[:25],
        "idioms": sorted(idioms),
        "symbols": symbols,
    }


def analyze_manifest_file(source: str, path: str) -> Dict[str, Any]:
    base = os.path.basename(path)
    if base == "package.json":
        try:
            pkg = json.loads(source)
        except json.JSONDecodeError as exc:
            return {"ok": False, "kind": "manifest", "path": path, "error": str(exc)}
        return {
            "ok": True,
            "kind": "manifest",
            "ecosystem": "node_ts_js",
            "path": path,
            "name": pkg.get("name"),
            "module_type": pkg.get("type", "commonjs"),
            "scripts": sorted((pkg.get("scripts") or {}).keys()),
            "dependencies": sorted((pkg.get("dependencies") or {}).keys())[:40],
            "dev_dependencies": sorted((pkg.get("devDependencies") or {}).keys())[:40],
        }

    # Cargo.toml or pyproject.toml lightweight section parser
    section = ""
    meta: Dict[str, Any] = {}
    deps: List[str] = []
    dev_deps: List[str] = []
    members: List[str] = []
    for raw_ln in source.splitlines():
        ln = raw_ln.split("#", 1)[0].strip()
        if not ln:
            continue
        if ln.startswith("[") and ln.endswith("]"):
            section = ln[1:-1].strip()
            continue
        if "=" in ln:
            k, v = [x.strip() for x in ln.split("=", 1)]
            clean_v = v.strip("\"'")
            if section in ("package", "project") and k in ("name", "version", "edition", "rust-version", "requires-python"):
                meta[k] = clean_v
            elif section == "workspace" and k == "members":
                members = re.findall(r"['\"]([^'\"]+)['\"]", v)
            elif section in ("dependencies", "project.dependencies"):
                deps.append(k)
            elif section in ("dev-dependencies", "build-dependencies"):
                dev_deps.append(k)

    return {
        "ok": True,
        "kind": "manifest",
        "ecosystem": "rust_cargo" if base == "Cargo.toml" else "python_pyproject",
        "path": path,
        "metadata": meta,
        "workspace_members": members,
        "dependencies": sorted(set(deps))[:40],
        "dev_dependencies": sorted(set(dev_deps))[:40],
    }


def extract_symbol_outline(
    path: str,
    *,
    assert_readable_fn: Optional[Callable[[str], str]] = None,
    max_files: int = 12,
) -> Dict[str, Any]:
    """Extracts a compact structural & idiomatic outline for a file or project directory."""
    real_path = assert_readable_fn(path) if assert_readable_fn is not None else os.path.realpath(path)
    if not os.path.exists(real_path):
        return {"ok": False, "path": path, "error": f"Path not found: {path}"}

    if os.path.isfile(real_path):
        base = os.path.basename(real_path)
        with open(real_path, "r", encoding="utf-8", errors="replace") as fh:
            raw = scrub_potential_secrets(fh.read(512 * 1024))
        if base in ("Cargo.toml", "package.json", "pyproject.toml"):
            return analyze_manifest_file(raw, path)
        _, ext = os.path.splitext(base.lower())
        lang = _EXT_TO_LANG.get(ext)
        if lang == "python":
            return analyze_python_source(raw, path)
        if lang in ("typescript", "javascript"):
            return analyze_ts_js_source(raw, path, lang)
        if lang == "rust":
            return analyze_rust_source(raw, path)
        return {
            "ok": False,
            "path": path,
            "error": f"Unsupported file extension '{ext or base}' for symbol_outline (supported: .py, .ts/.tsx/.js, .rs, Cargo.toml, package.json, pyproject.toml)",
        }

    # Directory architectural overview
    limit = max(1, min(30, int(max_files)))
    lang_counts: Dict[str, int] = {}
    manifests: List[Dict[str, Any]] = []
    file_outlines: List[Dict[str, Any]] = []

    for root, dirs, files in os.walk(real_path):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if fname in _SKIP_FILES or fname.startswith("."):
                continue
            full = os.path.join(root, fname)
            rel = os.path.relpath(full, real_path)
            if assert_readable_fn is not None:
                try:
                    assert_readable_fn(full)
                except Exception:
                    continue
            if fname in ("Cargo.toml", "package.json", "pyproject.toml") and len(manifests) < 6:
                with open(full, "r", encoding="utf-8", errors="replace") as mfh:
                    manifests.append(analyze_manifest_file(scrub_potential_secrets(mfh.read(128 * 1024)), rel))
                continue
            _, ext = os.path.splitext(fname.lower())
            lang = _EXT_TO_LANG.get(ext)
            if not lang:
                continue
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            if len(file_outlines) < limit:
                single = extract_symbol_outline(full, assert_readable_fn=assert_readable_fn)
                if single.get("ok"):
                    file_outlines.append(
                        {
                            "file": rel,
                            "language": single["language"],
                            "lines": single["total_lines"],
                            "idioms": single.get("idioms", []),
                            "top_symbols": [
                                f"{s['kind']} {s['name']} (L{s['line']})"
                                for s in (single.get("symbols") or [])[:12]
                            ],
                        }
                    )

    return {
        "ok": True,
        "kind": "directory_outline",
        "path": path,
        "language_file_counts": lang_counts,
        "manifests": manifests,
        "files_outlined": len(file_outlines),
        "outlines": file_outlines,
    }
