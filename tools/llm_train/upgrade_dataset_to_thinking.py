"""
Upgrade existing grounded Physics train/val JSONL datasets to structured
`<think>...</think>` reasoning format (ChatGPT / Gemini Thinking / Qwen3 style).

Preserves 100% of our 5-folder Drive Physics corpus, 0 demo data, 0 emojis,
and ~19.5% honest abstention (with explicit refusal verification inside `<think>`),
and merges optional AI-synthesized gold `<think>` exemplars (4x upweighted in train).

Usage:
  python upgrade_dataset_to_thinking.py --data_dir data --exemplars path/to/think_exemplars.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import Dict, List

_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F02F\U00002300-\U000023FF]+")

_LEVEL_THINK_HINT = {
    "student": "Explain simply with intuition and clear everyday meaning.",
    "degree": "State the B.Sc. law/definition, key equation, and units cleanly.",
    "phd": "Verify constraints, symmetry/dimensions, and CSIR-NET/GATE rigor.",
    "professor": "Connect to unifying physical principles, limits, and precision.",
}


def build_grounded_think_trace(row: dict) -> str:
    lvl = str(row.get("level", "degree")).lower()
    subj = str(row.get("subject", "Physics")).strip() or "Physics"
    grounded = bool(row.get("grounded", True))
    prompt = str(row.get("prompt", ""))
    answer = str(row.get("answer", ""))

    if "<think>" in answer and "</think>" in answer:
        return answer

    hint = _LEVEL_THINK_HINT.get(lvl, _LEVEL_THINK_HINT["degree"])
    # Extract question text for crisp grounding check
    q_part = ""
    if "<|q|>" in prompt:
        q_part = prompt.split("<|q|>", 1)[1].split("\n<|a|>", 1)[0]
        q_part = re.sub(r"^\[Level:\s*[^\]]+\]\s*", "", q_part).strip()[:80]

    if not grounded:
        think = (
            f"1. Query: {q_part or 'student question'} ({subj}).\n"
            f"2. Scan saved facts carefully: no supporting fact matches this question.\n"
            f"3. Refuse honestly without guessing."
        )
    else:
        has_eq = "=" in answer or "^" in answer or "hbar" in answer.lower()
        eq_note = "Verify equation/units from retrieved note." if has_eq else "Match core concept directly to retrieved note."
        think = (
            f"1. Identify topic ({subj}, level={lvl}) and isolate relevant fact from distractors.\n"
            f"2. {eq_note}\n"
            f"3. {hint}"
        )
    clean_ans = _EMOJI_RE.sub("", answer).strip()
    return f"<think>\n{think}\n</think>\n{clean_ans}"


def upgrade_file(in_path: Path, out_path: Path, extra_rows: List[dict], shuffle_seed: int = 42) -> dict:
    rows: List[dict] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # Strip any accidental emojis & purge demo terms
            blob = (r.get("prompt", "") + " " + r.get("answer", "")).lower()
            if any(bad in blob for bad in ("bluetiger42", "golden retriever", "dentist appointment")):
                continue
            r["prompt"] = _EMOJI_RE.sub("", r["prompt"])
            r["answer"] = build_grounded_think_trace(r)
            rows.append(r)

    rows.extend(extra_rows)
    rng = random.Random(shuffle_seed)
    rng.shuffle(rows)

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "rows": len(rows),
        "think_tagged": sum(1 for r in rows if "<think>" in r["answer"] and "</think>" in r["answer"]),
        "abstention_rate": round(sum(1 for r in rows if not r.get("grounded", True)) / max(1, len(rows)), 3),
        "levels": dict(Counter(r.get("level", "unknown") for r in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Physics JSONL datasets to <think>...</think> format.")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--exemplars", type=Path, default=None)
    parser.add_argument("--exemplar_weight", type=int, default=4)
    args = parser.parse_args()

    ex_train: List[dict] = []
    ex_val: List[dict] = []
    if args.exemplars is not None and args.exemplars.exists():
        payload = json.loads(args.exemplars.read_text(encoding="utf-8"))
        ex_rows = payload.get("rows", [])
        clean_ex = []
        for r in ex_rows:
            r["prompt"] = _EMOJI_RE.sub("", str(r["prompt"]))
            r["answer"] = _EMOJI_RE.sub("", str(r["answer"]))
            if "<think>" in r["answer"] and "</think>" in r["answer"]:
                clean_ex.append(r)
        rng = random.Random(101)
        rng.shuffle(clean_ex)
        n_v = max(1, int(len(clean_ex) * 0.10))
        ex_val = clean_ex[:n_v]
        ex_train = clean_ex[n_v:] * max(1, args.exemplar_weight)

    train_p = args.data_dir / "train.jsonl"
    val_p = args.data_dir / "val.jsonl"
    tr_tmp = args.data_dir / "train.think.tmp.jsonl"
    vl_tmp = args.data_dir / "val.think.tmp.jsonl"

    tr_stats = upgrade_file(train_p, tr_tmp, ex_train, shuffle_seed=42)
    vl_stats = upgrade_file(val_p, vl_tmp, ex_val, shuffle_seed=99)
    tr_tmp.replace(train_p)
    vl_tmp.replace(val_p)

    # Update corpus manifest
    man_p = args.data_dir / "corpus_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
    man["thinking_traces_enabled"] = True
    man["train_examples"] = tr_stats["rows"]
    man["val_examples"] = vl_stats["rows"]
    man["train_think_tagged"] = tr_stats["think_tagged"]
    man["val_think_tagged"] = vl_stats["think_tagged"]
    man["gold_think_exemplars_train"] = len(ex_train)
    man["gold_think_exemplars_val"] = len(ex_val)
    man["abstention_rate_actual"] = tr_stats["abstention_rate"]
    man["levels"] = tr_stats["levels"]
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")

    print(json.dumps({"train": tr_stats, "val": vl_stats}, indent=2))


if __name__ == "__main__":
    main()
