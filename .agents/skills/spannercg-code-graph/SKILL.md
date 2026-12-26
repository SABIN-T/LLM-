---
name: spannercg-code-graph
description: SpannerCG-powered Code Graph navigation & blast-radius analysis skill for Antigravity, Gemini, Claude, and all Vana AI agents (based on Google Cloud's `cloudspannerecosystem/spannercg`). Replaces blind multi-file greps and full-file reads with 1-call graph queries (definitions, callers, callees, imports, exact snippets), cutting agent input tokens by 40%-60%. Use before tracing bugs, refactoring functions, or inspecting cross-file dependencies across Python, JS/HTML, and C/C++.
---

# SpannerCG Code Graph Skill (Antigravity / Gemini / Claude / Vana)

Based on Google Cloud's open-source **`cloudspannerecosystem/spannercg`** (Spanner Code Graph). Instead of grepping and reading 10 files to trace a function or check blast radius, query the structured code graph in **1 call** (~150 tokens).

## Local Offline Code Graph (Zero Cloud / Zero Docker — Ready Now)
```powershell
# Index or refresh the repository code graph (Python, JS/HTML, C/H)
python tools/vana_code_graph.py --index

# Explore any symbol: exact definition, line snippet, callees, and blast-radius callers
python tools/vana_code_graph.py --explore generate

# Check blast-radius dependents before editing a function
python tools/vana_code_graph.py --callers apply_repetition_penalty

# Graph summary
python tools/vana_code_graph.py --stats
```

## Official Google Cloud SpannerCG MCP Server (Optional Enterprise / Multi-Repo Upgrade)
For multi-repo cloud indexing or compiler-verified SCIP graphs over MCP (`spannercg_explore`):
```powershell
npm install -g @google-cloud/spannercg
```
- Official Repo: `https://github.com/cloudspannerecosystem/spannercg`
- Native agent harnesses supported: **Google Antigravity**, **Claude Code**, **OpenAI Codex**, and MCP-compatible IDEs.

## Agent Operating Rule
1. Run `python tools/vana_code_graph.py --explore <symbol>` **before** reading large files like `web/index.html` or `tiny_llm_runtime.c`.
2. Before modifying any shared helper (`sample`, `encode`, `forwardToken`, `apply_repetition_penalty`, `ste_ternary_weight`), run `--callers <symbol>` to check blast radius across all callers.
3. Re-run `--index` after major refactors so the graph stays fresh.
