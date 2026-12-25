---
name: token-optimizer
description: Token-reduction & context-compression skill for Claude, Gemini, Antigravity, and Vana (inspired by rtk-ai/rtk, microsoft/LLMLingua-2, TOON, and NVIDIA/kvpress). Use to compress noisy CLI logs, serialize structured JSON into compact TOON tables, or trim long prompts/RAG chunks before LLM calls.
---

# Token Optimizer Skill (Claude, Gemini, Antigravity & Vana)

Use this skill whenever compressing bulky terminal logs, structured JSON payloads, or long RAG/document context to save **30%–85% tokens** with zero loss of critical information.

## Reference Open-Source Ecosystem
- **Claude / CLI Agents:** `rtk-ai/rtk` (60–90% CLI log compression), `headroomlabs-ai/headroom` (prompt-cache-preserving context compression)
- **Gemini / RAG & Structured Data:** `microsoft/LLMLingua` (LLMLingua-2 2×–5× prompt pruning), **TOON** (Token-Oriented Object Notation, 20–50% smaller than JSON)
- **Vana (`43m_vana_v4`, `ctx=512`):** `NVIDIA/kvpress` KV-pruning concepts + Vana's built-in `pinSystemPrompt` KV prefix cache + `compressFactForCtx()` fact compactor + MFlashKV INT4 KV pool.

## Commands
```powershell
# Self-test compressor
python tools/token_optimizer.py --self-test

# Compress verbose CLI / build / test logs (RTK-style)
python tools/token_optimizer.py --mode cli --file build.log

# Convert verbose JSON array to compact TOON table
python tools/token_optimizer.py --mode toon --file records.json

# Trim long article/doc context to character budget
python tools/token_optimizer.py --mode text --file doc.txt --budget 1200
```
