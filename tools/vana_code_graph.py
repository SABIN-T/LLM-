#!/usr/bin/env python3
"""Local SpannerCG-style Code Graph for Antigravity, Gemini, Claude & Vana agents.

Inspired by Google Cloud's `cloudspannerecosystem/spannercg` (Spanner Code Graph):
replaces blind multi-file greps & full-file reads with 1-call structured graph
queries (symbols, definitions, `calls`, `imports`, and blast-radius `callers`)
— cutting agent input tokens by 40%-60% with zero cloud or Docker required!

Usage:
  python tools/vana_code_graph.py --index              # build build/code_graph.json
  python tools/vana_code_graph.py --explore generate   # definition + callers + callees + snippet
  python tools/vana_code_graph.py --callers sample     # blast-radius dependents
  python tools/vana_code_graph.py --stats              # graph node/edge summary
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = ROOT / "build" / "code_graph.json"
SKIP_DIRS = {".git", "node_modules", "build", "__pycache__", "checkpoints", "data", ".venv", "managed_components"}
EXTS = {".py", ".js", ".mjs", ".html", ".c", ".h"}

JS_DEF_RE = re.compile(
    r"^\s*(?:class\s+([A-Za-z_]\w*)|(?:async\s+)?function\s+([A-Za-z_]\w*)|(?:static\s+)?(?:async\s+)?([A-Za-z_]\w*)\s*\([^)]*\)\s*\{)",
    re.M,
)
C_DEF_RE = re.compile(r"^(?:static\s+)?(?:inline\s+)?[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{", re.M)
CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
JS_SKIP = {"if", "for", "while", "switch", "catch", "return", "function", "else", "do", "new", "typeof", "sizeof"}


def index_python(rel: str, text: str) -> tuple[list[dict], list[dict]]:
    nodes: list[dict] = []
    edges: list[dict] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return nodes, edges

    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                edges.append({"type": "imports", "src": rel, "dst": a.name})
        elif isinstance(n, ast.ImportFrom) and n.module:
            edges.append({"type": "imports", "src": rel, "dst": n.module})
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kind = "class" if isinstance(n, ast.ClassDef) else "function"
            sym_id = f"{rel}::{n.name}"
            nodes.append({
                "id": sym_id, "name": n.name, "kind": kind, "file": rel,
                "line": n.lineno, "end_line": getattr(n, "end_lineno", n.lineno + 10),
            })
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                called = set()
                for sub in ast.walk(n):
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        cname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                        if cname and cname != n.name and cname not in called:
                            called.add(cname)
                            edges.append({"type": "calls", "src": sym_id, "dst": cname})
    return nodes, edges


def index_regex(rel: str, text: str, def_re: re.Pattern) -> tuple[list[dict], list[dict]]:
    nodes: list[dict] = []
    edges: list[dict] = []
    matches = list(def_re.finditer(text))
    for i, m in enumerate(matches):
        name = next((g for g in m.groups() if g), None)
        if not name or name in JS_SKIP:
            continue
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        line = text.count("\n", 0, start) + 1
        end_line = text.count("\n", 0, end) + 1
        sym_id = f"{rel}::{name}"
        nodes.append({"id": sym_id, "name": name, "kind": "symbol", "file": rel, "line": line, "end_line": min(end_line, line + 80)})
        body = text[m.end() : min(end, m.end() + 4000)]
        seen = set()
        for cm in CALL_RE.finditer(body):
            cname = cm.group(1)
            if cname != name and cname not in JS_SKIP and cname not in seen:
                seen.add(cname)
                edges.append({"type": "calls", "src": sym_id, "dst": cname})
    return nodes, edges


def build_graph() -> dict:
    nodes: list[dict] = []
    edges: list[dict] = []
    files_indexed = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.suffix not in EXTS or any(s in p.parts for s in SKIP_DIRS):
            continue
        rel = p.relative_to(ROOT).as_posix()
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        files_indexed += 1
        if p.suffix == ".py":
            n, e = index_python(rel, text)
        elif p.suffix in {".js", ".mjs", ".html"}:
            n, e = index_regex(rel, text, JS_DEF_RE)
        else:
            n, e = index_regex(rel, text, C_DEF_RE)
        nodes.extend(n)
        edges.extend(e)

    graph = {"files": files_indexed, "nodes": nodes, "edges": edges}
    GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_PATH.write_text(json.dumps(graph), encoding="utf-8")
    return graph


def load_graph() -> dict:
    if not GRAPH_PATH.exists():
        return build_graph()
    return json.loads(GRAPH_PATH.read_text(encoding="utf-8"))


def snippet(rel: str, line: int, max_lines: int = 12) -> str:
    p = ROOT / rel
    if not p.exists():
        return ""
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    chunk = lines[max(0, line - 1) : min(len(lines), line - 1 + max_lines)]
    return "\n".join(f"  {line + i:>5}: {ln}" for i, ln in enumerate(chunk))


def explore(symbol: str, show_snippet: bool = True) -> None:
    g = load_graph()
    sym_low = symbol.lower()
    defs = [n for n in g["nodes"] if n["name"].lower() == sym_low]
    if not defs:
        defs = [n for n in g["nodes"] if sym_low in n["name"].lower()][:10]
    callers = [e["src"] for e in g["edges"] if e["type"] == "calls" and e["dst"].lower() == sym_low]
    print(f"=== SPANNERCG LOCAL EXPLORE: '{symbol}' ===")
    print(f"Definitions ({len(defs)}):")
    for d in defs[:8]:
        callees = [e["dst"] for e in g["edges"] if e["type"] == "calls" and e["src"] == d["id"]][:12]
        print(f"  - {d['id']} (line {d['line']}) | calls: {', '.join(callees) or '(none)'}")
        if show_snippet:
            print(snippet(d["file"], d["line"], max_lines=8))
    print(f"Callers / Blast Radius ({len(callers)}):")
    for c in callers[:20]:
        print(f"  <- {c}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Local SpannerCG-style Code Graph for AI Agents")
    ap.add_argument("--index", action="store_true", help="Rebuild local code graph")
    ap.add_argument("--explore", type=str, default=None, help="Explore symbol: definition, callees, callers & snippet")
    ap.add_argument("--callers", type=str, default=None, help="Show blast-radius callers of a symbol")
    ap.add_argument("--stats", action="store_true", help="Print graph node/edge statistics")
    args = ap.parse_args()

    if args.index:
        g = build_graph()
        print(f"[SpannerCG Local] Indexed {g['files']} files -> {len(g['nodes']):,} symbols, {len(g['edges']):,} edges ({GRAPH_PATH.relative_to(ROOT).as_posix()})")
        return 0
    if args.explore:
        explore(args.explore, show_snippet=True)
        return 0
    if args.callers:
        explore(args.callers, show_snippet=False)
        return 0
    g = load_graph()
    by_type = defaultdict(int)
    for e in g["edges"]:
        by_type[e["type"]] += 1
    print(f"[SpannerCG Local] files={g['files']} | symbols={len(g['nodes']):,} | edges={len(g['edges']):,} ({dict(by_type)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
