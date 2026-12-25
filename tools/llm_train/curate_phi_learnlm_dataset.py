"""
Phi / LIMA / LearnLM / MIT FineWeb-Edu Pedagogical Dataset Curator for Vana.

Implements the exact data-engineering principles used by frontier AI labs for Small Language Models:
  1. LIMA (Meta): Separate broad factual pretraining (`pretrain_physics.txt`) from ultra-clean,
     pedagogically aligned SFT (`train.jsonl`). Never pollute SFT with broken PDF fragments!
  2. Phi-1/2/3 (Microsoft): Strict self-containment & textbook-quality scoring; drop figure/table/
     equation citations, OCR symbol soup (`10~3`, `(^-)`), stubs (`i = 5/30`), and broken starts.
  3. LearnLM (Google DeepMind): Transform dry textbook facts into warm, clear, spoken Physics
     Teacher explanations (direct hook -> physical intuition -> spoken formula -> takeaway).
  4. MIT Datamodels / FineWeb-Edu: Exact + near-duplicate fuzzy deduplication (8-gram fingerprint)
     and balanced refusal cap (<= 2.5%) so the 43M ternary model never wastes capacity or over-refuses.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
from clean_and_enrich_vana_data import LEVEL_PREFIXES, is_garbled_text
from vana_curator_filters import MinHashLSHDeduplicator, full_datatrove_nemo_filter

GOLD_SOURCES = {
    "CORE_PHYSICS_POLISH_V1",
    "CORE_PHYSICS_POLISH_V1_GAP7_MASTERY_V1",
    "CORE_PHYSICS_POLISH_V1_MSC_CSIR_NET_V1",
    "SCERT_NCERT_FOUNDATION_V1",
    "personaplex_spoken_study",
    "vana_conversation_clean",
    "vana_3d_sim_tier2",
    "AI_4Tier_Synthesis",
}

BAD_CITATION_RE = re.compile(
    r"\b(?:fig\.|figure\s+\d|eq\.|equation\s*\(\d|table\s+\d|chapter\s+\d|section\s+\d|"
    r"appendix\s+[a-z0-9]|page\s+\d|exercise\s+\d|problem\s+\d|example\s+\d|ref\.\s*\d|"
    r"reprint\s+20\d\d|rationalised\s+20\d\d)\b|\(\d+\.\d+[a-z]?\)|\[\d+\]|10~\d|\(\^[-+]\)|\\(?:frac|alpha|beta|int|sum)\b",
    re.I,
)

BROKEN_START_RE = re.compile(
    r"^(?:[a-z]|[,;:\)\]\}\.\-\*\d\(/]|(?i:and\b|or\b|but\b|however\b|therefore\b|thus\b|hence\b|"
    r"where\b|which\b|that\b|by\s+\(|in\s+which\b|from\s+eq|from\s+fig|as\s+shown\b|see\s+fig))"
)

ROBOTIC_PREFIX_RE = re.compile(
    r"^(?:From your saved notes,?\s*(?:the relation is|we have)?\s*|"
    r"According to (?:your|the) (?:saved )?notes,?\s*|"
    r"In (?:University Physics|Classical Mechanics|Quantum Mechanics|Electrodynamics|Thermodynamics),?\s*|"
    r"From the textbook,?\s*)",
    re.I,
)

TEACHER_OPENERS = [
    "Here is the clear physical picture. ",
    "Let us break this down simply. ",
    "The key idea in physics here is straightforward. ",
    "Think of it this way: ",
    "Good question! ",
    "Notice what is happening physically: ",
    "To understand this intuitively, ",
]

TEACHER_CLOSERS = [
    "",
    "",
    " Keep that physical intuition in mind and the math becomes effortless.",
    " Would you like to test this with a quick numerical example?",
    " Let me know if you want to go deeper into the derivation.",
]


def spokenize_math(text: str) -> str:
    """Convert raw ASCII/PDF math tokens into clean spoken Physics teacher phrasing."""
    s = re.sub(r"\s+", " ", text).strip()
    # Strip leftover parenthetical figure/eq tags
    s = re.sub(r"\((?:Fig\.?|Figure|Eq\.?|Table|Sec\.?)\s*[^)]{1,24}\)", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    replacements = [
        (r"\bhbar\b", "h bar"),
        (r"\bDelta\s+([A-Za-z])\b", r"delta \1"),
        (r"\bepsilon_0\b|\beps0\b", "epsilon naught"),
        (r"\bmu_0\b|\bmu0\b", "mu naught"),
        (r"\bm/s\^2\b", "meters per second squared"),
        (r"\bm/s\b", "meters per second"),
        (r"\b>=\b", "is greater than or equal to"),
        (r"\b<=\b", "is less than or equal to"),
        (r"\b!=\b", "is not equal to"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    return re.sub(r"\s+", " ", s).strip()


def split_think_and_spoken(answer: str) -> Tuple[str, str]:
    m = re.search(r"(<think>[\s\S]*?</think>)\s*([\s\S]*)", answer)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "<think>1. Identify the physics concept asked. 2. Explain it clearly like a warm physics teacher.</think>", answer.strip()


def fuzzy_fingerprint(text: str) -> str:
    """Normalized content fingerprint for FineWeb-Edu style near-deduplication."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    core = " ".join(words[:24])
    return hashlib.md5(core.encode("utf-8", errors="ignore")).hexdigest()


def is_low_quality_row(prompt: str, spoken: str, source: str) -> Tuple[bool, str]:
    """Return (should_drop, reason) using Phi / LIMA / LearnLM + DataTrove + NeMo Curator gates."""
    if source in GOLD_SOURCES:
        from vana_curator_filters import gopher_repetition_check, nemo_curator_heuristic_check
        ok_n, r_n = nemo_curator_heuristic_check(spoken)
        if not ok_n:
            return True, f"gold_{r_n}"
        ok_r, r_r = gopher_repetition_check(spoken)
        if not ok_r:
            return True, f"gold_{r_r}"
        return False, "gold"
    if not spoken or len(spoken) < 55 or len(spoken) > 700:
        return True, "bad_length"
    if is_garbled_text(spoken):
        return True, "garbled"
    if BAD_CITATION_RE.search(spoken):
        return True, "pdf_citation_or_ocr"
    if BROKEN_START_RE.match(spoken):
        return True, "broken_fragment_start"
    ok_dt, dt_reason = full_datatrove_nemo_filter(spoken, min_words=10)
    if not ok_dt:
        return True, dt_reason
    # Drop meaningless stub answers like "the relation is i = 5/30"
    if re.search(r"\bthe relation is\s+[a-z]\s*=\s*[\d/\.\-\+\s]+$", spoken, re.I):
        return True, "stub_formula"
    # Require clean English prose ratio (prevents symbol-heavy equation dumps)
    alpha_ratio = sum(c.isalpha() or c.isspace() for c in spoken) / max(1, len(spoken))
    if alpha_ratio < 0.80:
        return True, "low_alpha_ratio"
    # Require proper sentence ending
    if spoken[-1] not in ".!?":
        return True, "truncated_sentence"
    # Drop vague legacy questions like "What do my notes say about Research Methodology?"
    q = prompt.split("<|q|>")[-1].split("<|a|>")[0].strip()
    if len(q) < 12 or re.search(r"research methodology|isbn|copyright|acknowledgement|preface", q, re.I):
        return True, "off_topic_or_vague_q"
    return False, "ok"


def elevate_to_teacher_tone(spoken: str, prompt: str, source: str, rng: random.Random) -> str:
    """Transform dry textbook prose into warm, natural spoken Physics Teacher style."""
    if source in GOLD_SOURCES:
        return spoken
    s = ROBOTIC_PREFIX_RE.sub("", spoken).strip()
    if not s:
        return spoken
    s = s[0].upper() + s[1:]
    s = spokenize_math(s)
    has_teacher_voice = bool(re.search(
        r"\b(think of|imagine|picture|notice|why does|let us|let's|for example|intuitively|key idea|good question|simply put|great question|sharp catch|here is)\b",
        s, re.I,
    ))
    if not has_teacher_voice and "don't cover that" not in s.lower():
        opener = rng.choice(TEACHER_OPENERS)
        # Lowercase start if opener ends with comma or colon
        if opener.endswith((", ", ": ")) and not re.match(r"^(?:I\b|Newton|Maxwell|Gauss|Faraday|Bohr|Planck|Einstein|Heisenberg|Schrodinger|Carnot|Bernoulli|Archimedes|Pascal|Ohm|Kirchhoff|Lorentz|Coulomb|Ampere|Snell|Young|Doppler|Kepler|Hubble|Bloch|Brillouin|Debye|Fermi|Bose|Legendre|Bessel|Green|Cauchy|Fourier|Noether|SI\b|DC\b|AC\b|DNA\b)", s):
            s = s[0].lower() + s[1:]
        closer = rng.choice(TEACHER_CLOSERS)
        s = opener + s + closer
    return s


def curate_split(rows: List[dict], rng: random.Random, max_refusal_ratio: float = 0.025) -> Tuple[List[dict], Counter]:
    stats = Counter()
    gold_kept: List[dict] = []
    regular_kept: List[dict] = []
    refusals_kept: List[dict] = []
    seen_fp = set()
    seen_gold_exact = set()
    lsh = MinHashLSHDeduplicator()

    for r in rows:
        prompt = r.get("prompt", "")
        ans = r.get("answer", "")
        src = r.get("source", "legacy_pdf")
        think, spoken = split_think_and_spoken(ans)

        # Normalize prompt prefix to exact Vana persona
        if not prompt.startswith("You are Vana"):
            prompt = f"{LEVEL_PREFIXES['Degree']}\n" + prompt.lstrip()

        is_refusal = "don't cover that" in spoken.lower()
        if is_refusal:
            fp = fuzzy_fingerprint(prompt)
            if fp not in seen_fp:
                seen_fp.add(fp)
                refusals_kept.append({"prompt": prompt, "answer": f"{think}\n{spoken}", "source": src})
            else:
                stats["dedup_refusal"] += 1
            continue

        drop, reason = is_low_quality_row(prompt, spoken, src)
        if drop:
            stats[f"drop_{reason}"] += 1
            continue

        elevated = elevate_to_teacher_tone(spoken, prompt, src, rng)
        fp = fuzzy_fingerprint(prompt.split("<|q|>")[-1] + " " + elevated)
        if src not in GOLD_SOURCES and (fp in seen_fp or lsh.is_duplicate_and_add(elevated)):
            stats["drop_near_duplicate"] += 1
            continue
        seen_fp.add(fp)

        clean_row = dict(r)
        clean_row["prompt"] = prompt
        clean_row["answer"] = f"{think}\n{elevated}"
        if src in GOLD_SOURCES:
            gkey = hashlib.md5((prompt + elevated).encode("utf-8", errors="ignore")).hexdigest()
            if gkey not in seen_gold_exact:
                seen_gold_exact.add(gkey)
                gold_kept.append(clean_row)
        else:
            regular_kept.append(clean_row)

    # Cap refusal rows strictly to <= max_refusal_ratio so Vana NEVER over-refuses!
    non_ref_total = len(gold_kept) + len(regular_kept)
    max_ref = max(20, int(non_ref_total * max_refusal_ratio))
    if len(refusals_kept) > max_ref:
        stats["drop_excess_refusals"] = len(refusals_kept) - max_ref
        refusals_kept = rng.sample(refusals_kept, k=max_ref)

    # Up-weight gold teacher rows (x2) for Phi/LIMA style dominance without overfitting
    final = (gold_kept * 2) + regular_kept + refusals_kept
    rng.shuffle(final)
    stats["kept_gold_unique"] = len(gold_kept)
    stats["kept_regular_elevated"] = len(regular_kept)
    stats["kept_refusals"] = len(refusals_kept)
    stats["final_total"] = len(final)
    return final, stats


def main() -> None:
    rng = random.Random(2026)
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    sl_path = DATA_DIR / "vana_self_learn.jsonl"

    raw_train = [json.loads(l) for l in train_path.open(encoding="utf-8") if l.strip()]
    raw_val = [json.loads(l) for l in val_path.open(encoding="utf-8") if l.strip()]

    cur_train, tr_stats = curate_split(raw_train, rng, max_refusal_ratio=0.025)
    cur_val, va_stats = curate_split(raw_val, rng, max_refusal_ratio=0.025)

    with train_path.open("w", encoding="utf-8") as f:
        for r in cur_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in cur_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Also purify vana_self_learn.jsonl with the exact same teacher-tone & zero-citation gate!
    if sl_path.exists():
        raw_sl = [json.loads(l) for l in sl_path.open(encoding="utf-8") if l.strip()]
        cur_sl = []
        seen_sl = set()
        for r in raw_sl:
            src = r.get("source", "self_learn")
            think, spoken = split_think_and_spoken(r.get("answer", ""))
            drop, _ = is_low_quality_row(r.get("prompt", ""), spoken, src)
            if drop:
                continue
            elev = elevate_to_teacher_tone(spoken, r.get("prompt", ""), src, rng)
            fp = fuzzy_fingerprint(r.get("prompt", "").split("<|q|>")[-1] + " " + elev)
            if src not in GOLD_SOURCES and fp in seen_sl:
                continue
            seen_sl.add(fp)
            r2 = dict(r)
            r2["answer"] = f"{think}\n{elev}"
            cur_sl.append(r2)
        with sl_path.open("w", encoding="utf-8") as f:
            for r in cur_sl:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Purified vana_self_learn.jsonl: {len(raw_sl):,} -> {len(cur_sl):,} pure teacher-quality rows")

    # Rebuild colab_physics_data.zip and verify CRC
    zip_out = DATA_DIR / "colab_physics_data.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in ["train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"]:
            zf.write(DATA_DIR / fn, arcname=fn)
    with zipfile.ZipFile(zip_out, "r") as zf:
        assert zf.testzip() is None

    print(f"\n=== PHI / LIMA / LEARNLM CURATION REPORT ===")
    print(f"Train: {len(raw_train):,} raw -> {len(cur_train):,} pure teacher-grade rows")
    for k, v in sorted(tr_stats.items()):
        print(f"  {k:28s}: {v:,}")
    print(f"Val  : {len(raw_val):,} raw -> {len(cur_val):,} pure teacher-grade rows")
    print(f"Rebuilt colab_physics_data.zip: {zip_out.stat().st_size / (1024*1024):.2f} MB (CRC OK)")


if __name__ == "__main__":
    main()
