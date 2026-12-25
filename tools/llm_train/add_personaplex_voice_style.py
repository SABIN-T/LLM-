"""
PersonaPlex Full-Duplex Spoken Study Augmentation (ZERO Outside Data).

Enriches the local Physics dataset in `tools/llm_train/data/` with:
  1. Role-conditioned spoken study explanations (Student / Degree / PhD / Professor)
  2. Full-duplex user interruption & smooth pivot turns ("Wait, hold on...")
  3. Pause handling & concise revision summaries
  4. Polite spoken abstention when supporting facts are absent

All source facts come STRICTLY from the existing local `train.jsonl`, `val.jsonl`,
and `physics_facts_esp32.json` files — zero external downloads, zero emojis, zero demo data.
Also packages `tools/llm_train/data/colab_physics_data.zip` for 1-click Google Colab upload.
"""

from __future__ import annotations

import json
import random
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
FACTS_PATH = DATA_DIR / "physics_facts_esp32.json"
PRETRAIN_PATH = DATA_DIR / "pretrain_physics.txt"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
ZIP_PATH = DATA_DIR / "colab_physics_data.zip"

SOURCE_TAG = "personaplex_spoken_study"
PRETRAIN_MARKER = "=== PERSONAPLEX SPOKEN PHYSICS DIALOGUE CORPUS ==="

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
DEMO_TOKENS = ("bluetiger42", "cooper", "dentist")

LEVEL_DISPLAY = {
    "student": "Student",
    "degree": "Degree",
    "phd": "PhD",
    "professor": "Professor",
}

ROLE_PROMPTS = {
    "student": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Student.",
    "degree": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.",
    "phd": "You are Vana, a wise and rigorous Physics study mentor. Speak clearly and naturally without markdown. Level: PhD.",
    "professor": "You are Vana, a wise and authoritative Physics professor. Speak clearly and naturally without markdown. Level: Professor.",
}

SOCRATIC_QUESTIONS = [
    "Vana, give me a clear intuition or analogy for {topic}.",
    "Hey Vana, quiz me quickly on {topic} and explain the key point.",
    "Vana, walk me step by step through why {topic} matters in Physics.",
    "Can you connect {topic} to the core principle I should remember for exams?",
]

VANA_IDENTITY_QA = [
    (
        "Who are you?",
        "I am Vana, your personal offline Physics study mentor. Ask me anything from your notes, interrupt anytime, or ask me to quiz your weak topics.",
    ),
    (
        "Hey Vana, how can you help me study?",
        "I am Vana. I can explain Physics concepts at Student, Degree, PhD, or Professor level, walk through formulas aloud, and quiz you on topics you want to revise.",
    ),
    (
        "What is your name?",
        "My name is Vana, your personal talking study assistant.",
    ),
]

INTERRUPT_QUESTIONS = [
    "Wait, hold on, explain {topic} more simply.",
    "Sorry to interrupt, just give me the key idea of {topic}.",
    "Hold on, slow down and walk me through {topic}.",
    "Wait a second, what is the main point about {topic}?",
]

PAUSE_FOLLOWUPS = [
    "Hmm, let me think... okay, so how does {topic} work?",
    "Wait... can you summarize {topic} in one clear spoken sentence?",
    "Okay, got it so far. Give me a quick revision takeaway on {topic}.",
]

ROLE_QUESTIONS = [
    "Can you talk me through {topic}?",
    "Explain {topic} out loud like a study partner.",
    "Tell me about {topic} clearly for my revision.",
]

ABSTAIN_QUESTIONS = [
    "Wait, hold on, what do my notes say about {topic}?",
    "Quick question, do my saved notes cover {topic}?",
    "Before we move on, explain {topic} from my material.",
]

ABSTAIN_TOPICS = [
    "loop quantum gravity spin foam amplitudes",
    "topological string dualities on Calabi-Yau manifolds",
    "holographic entanglement entropy Ryu-Takayanagi",
    "neutrinoless double beta decay lifetime bounds",
    "axion dark matter haloscope cavity tuning",
    "fractional quantum Hall skyrmion lattices",
    "gravitational wave memory effect templates",
    "non-perturbative lattice QCD continuum limit",
    "quantum error correction surface code threshold",
    "superconducting qubit fluxonium coherence",
]

OPENERS_BY_LEVEL = {
    "student": [
        "Sure, let us take that calmly.",
        "Good question. Simply put,",
        "Of course, here is the easy way to remember it.",
    ],
    "degree": [
        "Right, here is the clear physical picture.",
        "Sure, let us walk through that cleanly.",
        "Good pause to check. Essentially,",
    ],
    "phd": [
        "Fair point to stop there. Precisely speaking,",
        "Sure, let us state the formal result directly.",
        "Right, focusing on the core physics,",
    ],
    "professor": [
        "Excellent question. From first principles,",
        "Let us distill the essential physics cleanly.",
        "Certainly. The unifying idea is straightforward.",
    ],
}


def verbalize_math_for_speech(text: str) -> str:
    """Convert raw ASCII Physics/math notation to natural spoken English (zero emojis/markdown)."""
    t = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    t = EMOJI_RE.sub("", t)
    t = re.sub(r"```.*?```", " ", t)
    t = t.replace("**", "").replace("`", "").replace("#", "")
    t = re.sub(r"\^2\b", " squared", t)
    t = re.sub(r"\^3\b", " cubed", t)
    t = re.sub(r"\bhbar\b", "h bar", t)
    t = re.sub(r"\beV\b", "electron volts", t)
    t = t.replace("->", " yields ")
    t = t.replace(">=", " greater than or equal to ")
    t = t.replace("<=", " less than or equal to ")
    t = t.replace("!=", " not equal to ")
    t = t.replace("=", " equals ")
    t = t.replace("/", " over ")
    t = t.replace("*", " times ")
    t = t.replace("+", " plus ")
    t = re.sub(r"(?<!\w)-(\d)", r"minus \1", t)
    t = t.replace("_", " ")
    t = re.sub(r"[^\x20-\x7E]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def is_clean_text(text: str) -> bool:
    if not text or len(text) < 40:
        return False
    low = text.lower()
    if any(tok in low for tok in DEMO_TOKENS):
        return False
    return True


def short_spoken_sentences(text: str, max_chars: int = 240) -> str:
    clean = verbalize_math_for_speech(text)
    if len(clean) <= max_chars:
        return clean
    parts = re.split(r"(?<=[.!?])\s+", clean)
    out = ""
    for p in parts:
        cand = (out + " " + p).strip() if out else p
        if len(cand) <= max_chars:
            out = cand
        else:
            break
    if not out:
        out = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return out


def extract_topic_phrase(fact_text: str, fallback: str) -> str:
    m = re.match(r"^\s*([A-Za-z][A-Za-z0-9 \-]{3,42}?)(?:\s+is\b|\s+are\b|\s+states\b|\s+gives\b|:)", fact_text)
    if m:
        phrase = re.sub(r"\s+", " ", m.group(1)).strip(" -:,.")
        if 4 <= len(phrase) <= 42:
            return phrase
    return fallback


def extract_fact_from_prompt(prompt: str) -> str:
    m = re.search(r"<\|facts\|>\s*\n-\s*(.+)", prompt)
    if not m:
        return ""
    fact = m.group(1).strip()
    if fact.lower().startswith("(none"):
        return ""
    return fact


def collect_local_fact_pool(rows: List[dict], extra_facts: List[dict]) -> List[Tuple[str, str, str]]:
    """Return deduplicated list of (fact_text, subject, level)."""
    pool: List[Tuple[str, str, str]] = []
    seen = set()

    for f in extra_facts:
        txt = (f.get("text") or "").strip()
        if not is_clean_text(txt):
            continue
        key = txt[:90].lower()
        if key in seen:
            continue
        seen.add(key)
        subj = (f.get("subject") or f.get("topic") or "Physics").strip()
        lvl = str(f.get("level") or "degree").lower()
        if lvl not in LEVEL_DISPLAY:
            lvl = "degree"
        pool.append((txt, subj, lvl))

    for r in rows:
        if not r.get("grounded", True):
            continue
        fact = extract_fact_from_prompt(r.get("prompt", ""))
        if not is_clean_text(fact) or len(fact) > 360:
            continue
        key = fact[:90].lower()
        if key in seen:
            continue
        seen.add(key)
        subj = (r.get("subject") or "Physics").strip()
        lvl = str(r.get("level") or "degree").lower()
        if lvl not in LEVEL_DISPLAY:
            lvl = "degree"
        pool.append((fact, subj, lvl))
    return pool


def build_spoken_rows(pool: List[Tuple[str, str, str]], target_count: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    rows: List[dict] = []
    if not pool:
        return rows

    levels = ["student", "degree", "phd", "professor"]
    abstain_target = int(target_count * 0.20)
    grounded_target = target_count - abstain_target

    # Grounded PersonaPlex spoken dialogue rows
    for i in range(grounded_target):
        fact, subj, _ = pool[rng.randrange(len(pool))]
        distractor, _, _ = pool[rng.randrange(len(pool))]
        lvl = levels[i % len(levels)]
        role = ROLE_PROMPTS[lvl]
        topic = extract_topic_phrase(fact, subj)

        mode_idx = i % 4
        if mode_idx == 0:
            q_tpl = ROLE_QUESTIONS[rng.randrange(len(ROLE_QUESTIONS))]
            style = "spoken_role"
            think_step = "2. Retrieve the exact matching fact and verbalize equations naturally for speech."
        elif mode_idx == 1:
            q_tpl = INTERRUPT_QUESTIONS[rng.randrange(len(INTERRUPT_QUESTIONS))]
            style = "barge_in_pivot"
            think_step = "2. Acknowledge the interruption smoothly and pivot to the clearest grounded explanation."
        elif mode_idx == 2:
            q_tpl = PAUSE_FOLLOWUPS[rng.randrange(len(PAUSE_FOLLOWUPS))]
            style = "pause_summary"
            think_step = "2. Respect the student pause and deliver a concise spoken revision takeaway."
        else:
            q_tpl = SOCRATIC_QUESTIONS[rng.randrange(len(SOCRATIC_QUESTIONS))]
            style = "socratic_generative"
            think_step = "2. Build an intuitive, Socratic spoken explanation grounded in the retrieved Physics fact."

        q = q_tpl.format(topic=topic)
        opener = OPENERS_BY_LEVEL[lvl][rng.randrange(len(OPENERS_BY_LEVEL[lvl]))]
        spoken_fact = short_spoken_sentences(fact, max_chars=230 if style == "spoken_role" else 175)
        answer_body = f"{opener} {spoken_fact}"
        if not answer_body.endswith((".", "!", "?")):
            answer_body += "."

        facts_lines = [f"- {fact}"]
        if i % 2 == 0 and distractor[:60].lower() != fact[:60].lower():
            facts_lines.append(f"- {distractor}")
        rng.shuffle(facts_lines)

        prompt = f"{role}\n<|facts|>\n" + "\n".join(facts_lines) + f"\n<|q|>{q}\n<|a|>"
        think = (
            "<think>\n"
            f"1. Persona={LEVEL_DISPLAY[lvl]}, subject={subj}, turn_mode={style}.\n"
            f"{think_step}\n"
            "3. Keep phrasing warm, concise, and free of markdown or emojis.\n"
            "</think>\n"
        )
        rows.append(
            {
                "prompt": prompt,
                "answer": think + answer_body,
                "grounded": True,
                "level": lvl,
                "subject": subj,
                "source": SOURCE_TAG,
            }
        )

    # Spoken polite abstention rows
    for i in range(abstain_target):
        distractor, subj, _ = pool[rng.randrange(len(pool))]
        lvl = levels[i % len(levels)]
        role = ROLE_PROMPTS[lvl]
        ab_topic = ABSTAIN_TOPICS[i % len(ABSTAIN_TOPICS)]
        q = ABSTAIN_QUESTIONS[i % len(ABSTAIN_QUESTIONS)].format(topic=ab_topic)
        prompt = f"{role}\n<|facts|>\n- {distractor}\n<|q|>{q}\n<|a|>"
        think = (
            "<think>\n"
            f"1. Persona={LEVEL_DISPLAY[lvl]}, turn_mode=spoken_abstention.\n"
            "2. Check retrieved facts carefully: none supports the asked topic.\n"
            "3. Refuse politely in natural spoken language without guessing.\n"
            "</think>\n"
        )
        body = (
            f"I do not see {ab_topic} in your saved study material right now. "
            "If you upload that chapter, we can go through it together."
        )
        rows.append(
            {
                "prompt": prompt,
                "answer": think + body,
                "grounded": False,
                "level": lvl,
                "subject": subj,
                "source": SOURCE_TAG,
            }
        )

    # Vana identity turns (compact, natural spoken identity across all 4 tiers)
    for lvl in levels:
        role = ROLE_PROMPTS[lvl]
        for iq, ia in VANA_IDENTITY_QA:
            rows.append(
                {
                    "prompt": f"{role}\n<|facts|>\n- Assistant name: Vana, personal offline Physics study mentor.\n<|q|>{iq}\n<|a|>",
                    "answer": (
                        "<think>\n"
                        f"1. Persona=Vana ({LEVEL_DISPLAY[lvl]}), turn_mode=identity.\n"
                        "2. Answer warmly and concisely as Vana.\n"
                        "</think>\n"
                        + ia
                    ),
                    "grounded": True,
                    "level": lvl,
                    "subject": "Vana Identity",
                    "source": SOURCE_TAG,
                }
            )

    rng.shuffle(rows)
    return rows


def load_jsonl_without_source(path: Path, exclude_source: str) -> List[dict]:
    kept: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("source") == exclude_source:
                continue
            kept.append(row)
    return kept


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


def append_spoken_pretrain_block(pool: List[Tuple[str, str, str]], max_paras: int = 1200) -> int:
    if not PRETRAIN_PATH.exists():
        return 0
    existing = PRETRAIN_PATH.read_text(encoding="utf-8")
    if PRETRAIN_MARKER in existing:
        print(f"Pretrain spoken block already present in {PRETRAIN_PATH.name}; skipping append.")
        return 0

    lines = [PRETRAIN_MARKER]
    for fact, subj, lvl in pool[:max_paras]:
        spoken = short_spoken_sentences(fact, max_chars=260)
        topic = extract_topic_phrase(fact, subj)
        para = (
            f"Study mentor speaking at {LEVEL_DISPLAY[lvl]} level on {topic}: "
            f"Sure, let us go over {topic} clearly. {spoken}"
        )
        lines.append(para)

    with PRETRAIN_PATH.open("a", encoding="utf-8") as f:
        f.write("\n" + "\n".join(lines) + "\n")
    return len(lines) - 1


def build_colab_zip() -> float:
    required = [TRAIN_PATH, VAL_PATH, PRETRAIN_PATH, TOKENIZER_PATH]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Required local dataset file missing: {p}")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in required:
            zf.write(p, arcname=p.name)
    return ZIP_PATH.stat().st_size / (1024.0 * 1024.0)


def main() -> None:
    base_train = load_jsonl_without_source(TRAIN_PATH, SOURCE_TAG)
    base_val = load_jsonl_without_source(VAL_PATH, SOURCE_TAG)

    extra_facts: List[dict] = []
    if FACTS_PATH.exists():
        raw_facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw_facts, list):
            extra_facts = raw_facts
        elif isinstance(raw_facts, dict):
            extra_facts = raw_facts.get("facts", [])

    pool = collect_local_fact_pool(base_train, extra_facts)
    print(f"Collected {len(pool):,} unique clean local Physics facts (ZERO outside data).")

    aug_train = build_spoken_rows(pool, target_count=4800, seed=202601)
    aug_val = build_spoken_rows(pool, target_count=320, seed=202602)

    all_train = base_train + aug_train
    all_val = base_val + aug_val

    write_jsonl(TRAIN_PATH, all_train)
    write_jsonl(VAL_PATH, all_val)
    n_pre = append_spoken_pretrain_block(pool, max_paras=1200)

    # Audit integrity
    for name, rows in [("train.jsonl", all_train), ("val.jsonl", all_val)]:
        think_ok = sum(1 for r in rows if "<think>" in r["answer"] and "</think>" in r["answer"])
        emoji_cnt = sum(1 for r in rows if EMOJI_RE.search(r["prompt"] + r["answer"]))
        demo_cnt = sum(
            1
            for r in rows
            if any(t in (r["prompt"] + r["answer"]).lower() for t in DEMO_TOKENS)
        )
        pp_cnt = sum(1 for r in rows if r.get("source") == SOURCE_TAG)
        print(
            f"  {name}: total={len(rows):,} | personaplex={pp_cnt:,} | "
            f"think={think_ok}/{len(rows)} | emojis={emoji_cnt} | demo={demo_cnt}"
        )

    zip_mb = build_colab_zip()
    print(f"Appended {n_pre:,} spoken paragraphs to pretrain_physics.txt")
    print(f"Packaged self-contained Google Colab archive -> {ZIP_PATH} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
