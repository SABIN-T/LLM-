#!/usr/bin/env python3
"""Compact repo map for token-lean agents (Aider repo-map / Repomix style).

Prints one line per file with its key symbols (Python defs/classes, JS classes/
functions/methods, C functions, notebook cell count) so an agent can locate code
without reading whole files. Typical cost: a few hundred tokens for the repo.

  python tools/repo_map.py                 # whole repo, default budget
  python tools/repo_map.py --path web      # one folder
  python tools/repo_map.py --grep generate # only symbols matching a pattern
  python tools/repo_map.py --budget 3000   # cap output characters
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", "node_modules", "build", "__pycache__", "checkpoints", "data", ".venv", "managed_components"}
EXTS = {".py", ".js", ".mjs", ".html", ".c", ".h", ".ipynb"}
JS_RE = re.compile(r"^\s*(?:class\s+([A-Za-z_]\w*)|(?:async\s+)?function\s+([A-Za-z_]\w*)|(?:static\s+)?(?:async\s+)?([A-Za-z_]\w*)\s*\([^)]*\)\s*\{)", re.M)
C_RE = re.compile(r"^(?:static\s+)?(?:inline\s+)?[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{", re.M)
JS_SKIP = {"if", "for", "while", "switch", "catch", "return", "function", "else", "do"}


def py_syms(text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(n.name)
        elif isinstance(n, ast.ClassDef):
            meth = [m.name for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("__")]
            out.append(f"{n.name}[{','.join(meth[:8])}{'..' if len(meth) > 8 else ''}]")
    return out


def js_syms(text: str) -> list[str]:
    out = []
    for m in JS_RE.finditer(text):
        name = m.group(1) or m.group(2) or m.group(3)
        if name and name not in JS_SKIP:
            line = text.count("\n", 0, m.start()) + 1
            out.append(f"{'C:' if m.group(1) else ''}{name}@{line}")
    return out


def symbols(p: Path) -> list[str]:
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    if p.suffix == ".py":
        return py_syms(text)
    if p.suffix in {".js", ".mjs", ".html"}:
        return js_syms(text)
    if p.suffix in {".c", ".h"}:
        return [m.group(1) for m in C_RE.finditer(text) if m.group(1) not in JS_SKIP]
    if p.suffix == ".ipynb":
        try:
            nb = json.loads(text)
            return [f"{len(nb.get('cells', []))}cells"]
        except Exception:
            return []
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=".")
    ap.add_argument("--grep", default=None)
    ap.add_argument("--budget", type=int, default=6000)
    a = ap.parse_args()
    base = (ROOT / a.path).resolve()
    pat = re.compile(a.grep, re.I) if a.grep else None
    lines = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix not in EXTS or any(s in p.parts for s in SKIP):
            continue
        syms = symbols(p)
        if pat:
            syms = [s for s in syms if pat.search(s)]
            if not syms:
                continue
        kb = p.stat().st_size // 1024
        lines.append(f"{p.relative_to(ROOT).as_posix()} ({kb}K): {' '.join(syms[:24])}{' ..' if len(syms) > 24 else ''}")
    out = "\n".join(lines)
    if len(out) > a.budget:
        out = out[: a.budget].rsplit("\n", 1)[0] + f"\n.. truncated ({len(lines)} files; narrow with --path/--grep)"
    print(out)


if __name__ == "__main__":
    main()
