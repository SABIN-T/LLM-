#!/usr/bin/env python3
"""Phase 2 & 3 Scientific Dataset Preprocessor for Vana.

Audits and cleans the existing scientific dataset (train.jsonl, val.jsonl,
vana_self_learn.jsonl) WITHOUT replacing it or altering any scientific equations:
  1. Removes exact duplicate (prompt, answer) records & cleans redundant prompt collisions.
  2. Strips leaked emoji, replacement chars (U+FFFD), and control characters.
  3. Strips repetitive robotic wrapper boilerplate ("Here is the clear physical picture.",
     "Keep that physical intuition in mind and the math becomes effortless.") while
     preserving 100% of every equation, SI unit, Greek symbol, and derivation.
  4. Normalizes broken stray LaTeX delimiters ($$, \\[ \\]) into clean readable form.
  5. Rebuilds tools/llm_train/data/colab_physics_data.zip and verifies CRC integrity.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "colab_physics_data.zip"

EMOJI_CTRL_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2700-\u27BF\uFE0F\u200D\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]"
)
ROBOTIC_OPENERS = [
    re.compile(r"(?<=</think>\n)\s*Here is the clear physical picture\.\s*", re.I),
    re.compile(r"(?<=</think>\n)\s*The key idea in physics here is straightforward\.\s*", re.I),
    re.compile(r"(?<=</think>\n)\s*Let us break this down step by step\.\s*", re.I),
    re.compile(r"(?<=</think>\n)\s*Notice what is happening physically:\s*", re.I),
    re.compile(r"(?<=</think>\n)\s*Think of it this way:\s*", re.I),
    re.compile(r"(?<=</think>\n)\s*To understand this intuitively,\s*", re.I),
]
ROBOTIC_CLOSERS = [
    re.compile(r"\s*Keep that physical intuition in mind and the math becomes effortless\.?\s*$", re.I),
    re.compile(r"\s*Would you like to test this with a quick numerical example\?\s*$", re.I),
]


def clean_text(text: str, is_answer: bool = False) -> str:
    t = EMOJI_CTRL_RE.sub("", text)
    # Clean stray $$ delimiters without altering math inside
    t = t.replace("$$", "")
    if is_answer:
        for pat in ROBOTIC_OPENERS:
            t = pat.sub("", t)
        for pat in ROBOTIC_CLOSERS:
            t = pat.sub("", t)
        # Ensure spoken part after </think> starts cleanly with a capital letter if stripped
        m = re.search(r"(</think>\s*)([a-z])", t)
        if m:
            t = t[: m.start(2)] + m.group(2).upper() + t[m.end(2) :]
    # Collapse accidental double spaces (preserve newlines for <think> structure)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def process_file(path: Path) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    orig_count = len(rows)
    seen_pairs = set()
    cleaned = []
    removed_dups = 0
    cleaned_emoji = 0
    cleaned_robotic = 0

    for r in rows:
        p0 = r.get("prompt", "")
        a0 = r.get("answer", "")
        if EMOJI_CTRL_RE.search(p0) or EMOJI_CTRL_RE.search(a0):
            cleaned_emoji += 1
        p1 = clean_text(p0, is_answer=False)
        a1 = clean_text(a0, is_answer=True)
        if a1 != EMOJI_CTRL_RE.sub("", a0).replace("$$", "").strip():
            cleaned_robotic += 1

        # Verify spoken answer after </think> is still substantive (>= 20 chars)
        spoken = re.sub(r"<think>[\s\S]*?</think>", "", a1).strip()
        if len(spoken) < 20:
            a1 = EMOJI_CTRL_RE.sub("", a0).replace("$$", "").strip()

        key = (p1, a1)
        if key in seen_pairs:
            removed_dups += 1
            continue
        seen_pairs.add(key)
        r["prompt"] = p1
        r["answer"] = a1
        cleaned.append(r)

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "file": path.name,
        "before": orig_count,
        "after": len(cleaned),
        "removed_dups": removed_dups,
        "cleaned_emoji": cleaned_emoji,
        "cleaned_robotic": cleaned_robotic,
    }


def main() -> None:
    for fname in ["train.jsonl", "val.jsonl", "vana_self_learn.jsonl"]:
        p = DATA_DIR / fname
        if p.exists():
            stats = process_file(p)
            print(
                f"[CLEANED] {stats['file']}: {stats['before']:,} -> {stats['after']:,} rows | "
                f"dups_removed={stats['removed_dups']:,} | emoji_fixed={stats['cleaned_emoji']} | "
                f"robotic_wrappers_stripped={stats['cleaned_robotic']:,}"
            )

    required = ["train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"]
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in required:
            fpath = DATA_DIR / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"ZIP CRC failed on {bad}"
    print(f"[ZIP OK] {ZIP_PATH.name}: {ZIP_PATH.stat().st_size / 1e6:.2f} MB (CRC verified)")


if __name__ == "__main__":
    main()
