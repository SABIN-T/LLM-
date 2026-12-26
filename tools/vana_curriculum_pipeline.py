#!/usr/bin/env python3
"""Vana Curriculum Architect — Enforces the exact 6-stage scientific data order
every time new data is added to Vana:

  Stage 1: Merge core packs (+ optional --harvest-web for live SciQ/Wiki/arXiv)
  Stage 2: Preprocess & strip robotic wrappers / emojis / stray LaTeX
  Stage 3: Scientific LM repair (ftfy + pylatexenc spoken equations)
  Stage 4: DataTrove + NeMo Curator quality filter (0.00% flags) + exact dedup
  Stage 5: 4-Tier Fast-Learning Curriculum + Length-Bucket ordering
           (T1 Foundations/Symbols -> T2 School/NCERT/SciQ ->
            T3 JEE/BSc/India+Global -> T4 MSc/MIT/arXiv)
  Stage 6: Rebuild colab_physics_data.zip (CRC verified) + 7-Phase GO Gate
           (+ optional --sync-drive to update Google Drive)

Usage:
  python tools/vana_curriculum_pipeline.py --check         # verify current order & quality
  python tools/vana_curriculum_pipeline.py --run           # run full 6-stage pipeline
  python tools/vana_curriculum_pipeline.py --run --harvest-web --sync-drive
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLM_DIR = ROOT / "tools" / "llm_train"
DATA_DIR = LLM_DIR / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
SELF_LEARN_PATH = DATA_DIR / "vana_self_learn.jsonl"
ZIP_PATH = DATA_DIR / "colab_physics_data.zip"

DRIVE_ZIP_ID = "1qFd2nuYz5YNjxcDiTr7XMbiFla9UxuDR"
DRIVE_SL_ID = "1xprncpVYVN3KVqeS1aHuXbGQY258WGRv"

sys.path.insert(0, str(ROOT / "tools"))
from vana_curator_filters import full_datatrove_nemo_filter


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n[Curriculum Pipeline] {label}...", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def score_tier(row: dict) -> int:
    if "tier" in row and row["tier"] in (1, 2, 3, 4):
        return int(row["tier"])
    src = str(row.get("source", "")).lower()
    lvl = str(row.get("level", "")).lower()
    if any(k in src for k in ("symbols_foundations", "1000_foundations", "stem_logic")):
        return 1
    if "sciq" in src or "scert" in src or "ncert" in src or lvl == "student":
        return 2
    if "phd" in lvl or "msc" in src or "csir" in src or "arxiv" in src or "mit" in src:
        return 4
    return 3


def filter_dedup_and_arrange(path: Path) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    seen = set()
    buckets: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: []}
    dropped_dup = dropped_qual = 0
    for r in rows:
        p = r.get("prompt", "").strip()
        a = r.get("answer", "").strip()
        if not p or not a:
            dropped_qual += 1
            continue
        q_part = p.split("<|q|>")[-1].split("<|a|>")[0].strip().lower()
        q_norm = re.sub(r"[^a-z0-9]+", " ", q_part).strip()
        key = hashlib.sha1(q_norm.encode("utf-8")).hexdigest()
        if key in seen:
            dropped_dup += 1
            continue
        spoken = re.sub(r"<think>[\s\S]*?</think>", "", a).strip()
        ok, _ = full_datatrove_nemo_filter(spoken)
        if not ok:
            dropped_qual += 1
            continue
        seen.add(key)
        t = score_tier(r)
        r["tier"] = t
        buckets[t].append(r)

    arranged: list[dict] = []
    for t in (1, 2, 3, 4):
        buckets[t].sort(key=lambda x: len(x.get("prompt", "")) + len(x.get("answer", "")))
        arranged.extend(buckets[t])

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in arranged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "total": len(arranged),
        "dropped_dup": dropped_dup,
        "dropped_qual": dropped_qual,
        "tiers": {t: len(buckets[t]) for t in (1, 2, 3, 4)},
    }


def rebuild_zip() -> float:
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ("train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"):
            fp = DATA_DIR / fn
            if fp.exists():
                zf.write(fp, arcname=fn)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        assert zf.testzip() is None, "ZIP CRC check failed!"
    return ZIP_PATH.stat().st_size / 1e6


def check_current() -> int:
    rows = [json.loads(l) for l in open(TRAIN_PATH, encoding="utf-8") if l.strip()]
    tiers = [score_tier(r) for r in rows]
    counts = {t: tiers.count(t) for t in (1, 2, 3, 4)}
    # Check non-decreasing curriculum tier order
    inversions = sum(1 for i in range(len(tiers) - 1) if tiers[i] > tiers[i + 1])
    seen = set()
    dups = 0
    for r in rows:
        q = re.sub(r"[^a-z0-9]+", " ", r.get("prompt", "").split("<|q|>")[-1].split("<|a|>")[0].lower()).strip()
        if q in seen:
            dups += 1
        seen.add(q)
    print(f"=== VANA CURRICULUM ARCHITECT CHECK ===")
    print(f"  train.jsonl : {len(rows):,} rows | duplicates={dups} | tier_inversions={inversions}")
    print(f"  Tiers       : T1={counts[1]:,} | T2={counts[2]:,} | T3={counts[3]:,} | T4={counts[4]:,}")
    print(f"  ZIP         : {ZIP_PATH.stat().st_size / 1e6:.2f} MB")
    print(f"  STATUS      : {'ORDERED & CLEAN' if dups == 0 and inversions == 0 else 'RUN --run TO RE-ORDER'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Vana Curriculum Architect 6-Stage Pipeline")
    ap.add_argument("--check", action="store_true", help="Verify curriculum order & zero duplicates")
    ap.add_argument("--run", action="store_true", help="Run full 6-stage curriculum pipeline")
    ap.add_argument("--harvest-web", action="store_true", help="Also refresh live SciQ/Wikipedia/arXiv data")
    ap.add_argument("--sync-drive", action="store_true", help="Also sync zip & self-learn log to Google Drive")
    args = ap.parse_args()

    if args.check or not args.run:
        return check_current()

    # Stage 1: Merge core packs (+ optional web harvest)
    for script in (
        "tools/llm_train/build_symbols_foundations_polish.py",
        "tools/llm_train/build_1000_fundamental_physics_qa.py",
        "tools/llm_train/build_stem_logic_english_pack.py",
        "tools/llm_train/build_hard_derivations_equations_pack.py",
    ):
        if (ROOT / script).exists():
            run_step([sys.executable, script], f"Stage 1: {Path(script).name}")
    if args.harvest_web:
        run_step([sys.executable, "tools/llm_train/harvest_10k_global_india_physics.py"], "Stage 1b: Live India+Global Physics harvest")

    # Stage 2: Preprocess & strip robotic wrappers / emojis
    run_step([sys.executable, "tools/llm_train/preprocess_scientific_dataset.py"], "Stage 2: Preprocess & strip robotic openers")

    # Stage 3: Scientific LM repair (ftfy + pylatexenc)
    run_step([sys.executable, "tools/vana_science_lm.py", "--fix"], "Stage 3: Scientific LM repair")

    # Stage 4 & 5: DataTrove+NeMo filter + exact dedup + 4-Tier Curriculum + Length Bucketing
    print("\n[Curriculum Pipeline] Stage 4 & 5: Filter (0.00% flags), deduplicate, and 4-tier curriculum-sort...", flush=True)
    stats = filter_dedup_and_arrange(TRAIN_PATH)
    mb = rebuild_zip()
    print(f"  -> {stats['total']:,} spotless curriculum-ordered rows | dropped_dup={stats['dropped_dup']:,} | dropped_qual={stats['dropped_qual']:,} | zip={mb:.2f} MB (CRC OK)")
    print(f"  -> Tiers: T1={stats['tiers'][1]:,} | T2={stats['tiers'][2]:,} | T3={stats['tiers'][3]:,} | T4={stats['tiers'][4]:,}")

    # Stage 6: 7-Phase Verification Gate (+ optional Drive sync)
    run_step([sys.executable, "tools/vana_step_verifier.py"], "Stage 6: 7-Phase Step Verifier Gate")
    if args.sync_drive:
        run_step(["gdrive", "mutate", "update", DRIVE_ZIP_ID, str(ZIP_PATH)], "Drive Sync: colab_physics_data.zip")
        run_step(["gdrive", "mutate", "update", DRIVE_SL_ID, str(SELF_LEARN_PATH)], "Drive Sync: vana_self_learn.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
