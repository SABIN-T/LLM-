---
name: lean-agent
description: Token-lean operating mode for Antigravity agents on Gemini and Claude models (Caveman-style terse output + Aider/Repomix-style repo map + RTK-style log compression). Use on every task in this repo to cut input and output tokens without losing accuracy, especially for long sessions, large files like web/index.html, training logs, and multi-step edits.
---

# Lean Agent (Gemini + Claude)

Goal: same correctness, far fewer tokens. Input tokens (reads, logs) cost the most; output padding is pure waste.

## Input control
1. Locate before reading: `python tools/repo_map.py --grep <name>` (symbol@line) or `Select-String -Pattern`. Never read a whole large file; read only the line range you need.
2. Compress noisy output before it enters context: pipe logs to `python tools/token_optimizer.py --mode cli --file <log>`; convert JSON arrays with `--mode toon`.
3. Cap command output: `| Select-Object -First 40` or `-Last 40`; prefer counts and summaries over raw dumps.
4. Batch independent reads/searches/edits in one turn; never re-read a file you just edited unless an edit failed.
5. Re-read a skill only when about to use it.

## Output control (Caveman rules)
- No preamble, no restating the request, no closing summary of things already shown.
- Keep code, paths, numbers, errors byte-exact; compress only prose.
- Short sentences, plain words, bullets over paragraphs, one table max.
- Report: what changed, evidence it works, what the user must do. Nothing else.

## Model notes
- Claude: stable prefixes help prompt caching, so keep skill/rule files short and unchanged between turns.
- Gemini: large context is not free; still map then read ranges.
- Vana (on-device): prompt + answer must stay under 256 tokens, 1 fact max (`compressFactForCtx`, `pinSystemPrompt`).

## Optional external installs
- Caveman skill: `npx skills add JuliusBrussee/caveman -g`
- Repomix full snapshot: `npx repomix --compress`
