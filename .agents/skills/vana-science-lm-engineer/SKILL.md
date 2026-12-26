---
name: vana-science-lm-engineer
description: Senior scientific language-model data engineer for Vana. Audits and safely repairs the existing Physics/Maths SFT dataset (train.jsonl, val.jsonl, vana_self_learn.jsonl) for equation integrity (sympy), LaTeX residue (pylatexenc), mojibake (ftfy), near-duplicates (datasketch MinHash), variable-definition coverage, SI units, Greek symbols, robotic boilerplate and opener diversity. Use before any Colab/Kaggle training or Tier 2 Polish, after harvesting new data, or when Vana's answers sound robotic, garbled or mathematically wrong.
---

# Vana Science LM Engineer

Works on Vana's existing data and model. Never builds a new model, never invents rows, never rewrites equation meaning.

## Workflow (plan -> audit -> fix -> verify)
1. Audit (read-only, writes `build/science_lm_report.json`):
   ```powershell
   python tools/vana_science_lm.py --audit
   ```
2. Read the warnings and act:
   | Warning | Action |
   | :--- | :--- |
   | mojibake or raw LaTeX in spoken answers | `python tools/vana_science_lm.py --fix` (encoding + LaTeX to spoken text only) |
   | robotic boilerplate > 2% | `python tools/llm_train/preprocess_scientific_dataset.py` |
   | garbled rows / persona drift | `python tools/vana_controller.py --fix` |
   | low variable-definition coverage | harvest richer explanations with `vana-data-harvester` ("where v is velocity in meters per second") |
   | missing topic | add rows with a `tools/llm_train/build_*.py` pack, then re-audit |
3. Convert any formula to spoken teacher English for data or TTS:
   ```powershell
   python tools/vana_science_lm.py --speak "E = \frac{1}{2} m v^2"
   ```
4. Gate before push or training: `python tools/vana_step_verifier.py` must report `7/7 GO`.

## Data rules Vana is trained on
- Prompt: `You are Vana, ... Level: X.\n<|facts|>\n- fact\n<|q|>question\n<|a|>`; answer starts with `<think>...</think>` then natural spoken English.
- Spoken answers: talk like a human teacher. Say "F equals m a", not symbols, commas-as-markup or LaTeX.
- Every equation should name its variables and SI units at least once.
- Keep prompt + answer under 256 tokens (trained RoPE window); keep at most 1 injected fact.
- Libraries: `sympy`, `pylatexenc`, `ftfy`, `datasketch` (`pip install sympy pylatexenc ftfy datasketch`). Each check skips cleanly if its library is missing.
