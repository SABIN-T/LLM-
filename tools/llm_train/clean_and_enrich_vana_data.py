"""
Purify Vana's Physics training dataset (remove garbled OCR/PDF symbol-soup) and
add rich, natural everyday conversational + Vana identity + study-mentor rows
so the neural network itself never emits garbled tokens on casual or Physics prompts.

Rebuilds tools/llm_train/data/colab_physics_data.zip cleanly and verifies CRC.
"""

import json
import random
import re
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_P = DATA_DIR / "train.jsonl"
VAL_P = DATA_DIR / "val.jsonl"
PRE_P = DATA_DIR / "pretrain_physics.txt"
TOK_P = DATA_DIR / "tokenizer.json"
ZIP_P = DATA_DIR / "colab_physics_data.zip"

LEVEL_PREFIXES = {
    "Student": "You are Vana, a warm, encouraging Physics study mentor. Speak clearly and naturally without markdown. Level: Student.",
    "Degree": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.",
    "PhD": "You are Vana, a sharp, supportive Physics research mentor. Speak clearly and naturally without markdown. Level: PhD.",
    "Professor": "You are Vana, a master Physics professor and study companion. Speak clearly and naturally without markdown. Level: Professor.",
}

CONVERSATIONAL_QA = [
    ("Are you happy?", "Yes, I am always happy when we are learning Physics together. What topic would you like to explore today?"),
    ("Are you happy today?", "I am very happy and energized to help you study. Tell me what Physics concept or problem is on your mind."),
    ("How are you?", "I am doing great and ready to help you master Physics. How is your study session going today?"),
    ("How are you doing Vana?", "I am doing wonderfully, thank you for asking. What chapter or equation should we work through together?"),
    ("What's your name?", "My name is Vana, your personal offline Physics study mentor. Ask me anything from mechanics to quantum physics."),
    ("What is your name?", "I am Vana, your personal Physics study assistant. I can explain concepts, derive formulas, and solve numerical problems with you."),
    ("Who are you?", "I am Vana, your offline Physics study companion built to teach you clearly from school basics up to PhD and professor level."),
    ("Who made you?", "You built and trained me as Vana, your personal offline Physics study mentor running right inside your own setup."),
    ("Hello", "Hello! I am Vana, ready to study Physics with you. What question would you like to start with?"),
    ("Hi Vana", "Hi! Great to hear from you. Which Physics topic should we dive into today?"),
    ("Hey Vana", "Hey there! I am listening and ready. Ask me any Physics concept, derivation, or numerical problem."),
    ("Good morning Vana", "Good morning! A fresh mind is the best time for Physics. What topic shall we warm up with today?"),
    ("Good afternoon", "Good afternoon! Ready for a focused Physics session? Tell me what you are studying."),
    ("Good evening", "Good evening! Let us make this study session clear and productive. What are we revising tonight?"),
    ("Good night Vana", "Good night! Rest well so your brain consolidates everything you learned today. See you next session."),
    ("Thank you", "You are very welcome! Anytime you want to revise a concept or check a calculation, just ask."),
    ("Thanks Vana", "Happy to help! Keep up the great momentum in your Physics studies."),
    ("I am tired", "Take a short breath and stretch for a minute. You are doing great, and even one clear Physics idea at a time builds real mastery."),
    ("I am stressed about my exam", "It is completely normal to feel exam pressure. Let us break one topic into small, clear steps right now so you feel confident."),
    ("Motivate me", "Every great physicist started by wrestling with the exact same equations you are learning today. Stay curious, take it step by step, and you will master this."),
    ("What can you do?", "I can explain Physics concepts at Student, Degree, PhD, or Professor level, solve numerical problems step by step, quiz your weak topics, and learn from your corrections."),
    ("Tell me a fun Physics fact", "Here is a fun fact: light from the Sun takes about eight minutes and twenty seconds to reach Earth, so whenever you look at sunlight, you are seeing the Sun as it was eight minutes ago."),
    ("Tell me another Physics fact", "In quantum mechanics, particles can tunnel through energy barriers they could never climb classically. That exact quantum tunneling powers nuclear fusion inside the Sun."),
    ("Do you like Physics?", "I love Physics because a handful of clean mathematical laws can explain everything from a swinging pendulum to atoms and stars."),
    ("Can you help me study?", "Of course! Tell me the topic, ask a question, or say quiz me on my weak topic and we will practice together."),
    ("I do not understand this", "No problem at all. Let us slow down and build the intuition from the ground up with a simple physical picture first."),
    ("Can you speak simply?", "Yes, I will keep the language plain, clear, and step by step without any heavy jargon."),
    ("Okay got it", "Awesome! Ready for the next concept, or would you like a quick practice problem to lock it in?"),
    ("Yes please", "Great, let us jump right in. Tell me the problem or topic you want to work on."),
    ("No thanks", "All good! I am right here whenever you want to continue studying."),
]


def is_garbled_text(text: str, min_len: int = 12) -> bool:
    """Strict zero-noise filter: catches OCR/PDF symbol-soup ('whilecOL', 'putputator', '3ot|pluu', 'igma0X<')."""
    body = re.sub(r"<think>[\s\S]*?</think>", "", str(text or "")).strip()
    if len(body) < min_len:
        return True
    if "|" in body and not re.search(r"\|[A-Za-z0-9_+\-]+>|<[A-Za-z0-9_+\-]+\|", body):
        return True
    if re.search(r"[\{\}\[\]\\~`<>]{2,}|[;]{2,}|[!]{2,}", body):
        return True
    words = body.split()
    if len(words) < 3:
        return True
    weird = 0
    alpha = 0
    for w in words:
        # Catch broken symbols or mixed-case/digit OCR junk like whilecOL, igma0X, 3ot, S24, P-1
        if re.search(r"[^a-zA-Z0-9.,?!'\"()\-+*/=^_:%]", w):
            weird += 1
        elif re.search(r"[a-z][A-Z]{2,}|[A-Z][a-z]+[A-Z][a-z]*\d", w):
            weird += 1
        elif re.search(r"[a-zA-Z]", w) and re.search(r"\d", w) and len(w) >= 3 and not re.match(
            r"^(?:1D|2D|3D|CO2|H2O|He4|U235|n1|n2|E1|E2|T1|T2|V1|V2|R1|R2|C1|C2|L1|L2|p1|p2|m1|m2|k1|k2|"
            r"\d+(?:eV|MeV|GeV|keV|nm|um|fm|pm|Hz|kHz|MHz|GHz|cm|mm|km|kg|mA|uF|nF|pF|mH|uH|s|K|V|A|W|J|N|Pa|T|G|C|mol))$",
            w, re.I
        ):
            weird += 1
        if re.match(r"^[a-zA-Z]{2,}[.,?!:;'\"]*$", w):
            alpha += 1
    if (weird / len(words)) > 0.14:
        return True
    if (alpha / len(words)) < 0.50:
        return True
    return False


def is_garbled_answer(ans: str) -> bool:
    return is_garbled_text(ans, min_len=12)


def purify_pretrain_corpus(path: Path) -> tuple:
    """Purify pretrain_physics.txt paragraph-by-paragraph so Stage 1 NEVER sees OCR/PDF garbage."""
    if not path.exists():
        return 0, 0
    raw = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    kept = []
    dropped = 0
    for ln in lines:
        s = ln.strip()
        if not s:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if len(s) < 35 or is_garbled_text(s, min_len=30):
            dropped += 1
            continue
        kept.append(s)
    path.write_text("\n".join(kept).strip() + "\n", encoding="utf-8")
    return len([x for x in kept if x]), dropped


def build_conversational_rows(n_train: int = 1600, n_val: int = 120) -> tuple:
    rng = random.Random(20261225)
    levels = list(LEVEL_PREFIXES.keys())
    all_rows = []
    for _ in range((n_train + n_val) // len(CONVERSATIONAL_QA) + 2):
        for q, a in CONVERSATIONAL_QA:
            lvl = rng.choice(levels)
            q_var = rng.choice([q, q.lower(), q.rstrip("?.!"), f"Vana, {q.lower()}"])
            prompt = f"{LEVEL_PREFIXES[lvl]}\n<|facts|>\n- (none)\n<|q|>{q_var}\n<|a|>"
            answer = f"<think>\n1. Friendly Vana conversational reply ({lvl}).\n2. Be warm, natural, and brief.\n</think>\n{a}"
            all_rows.append({
                "prompt": prompt,
                "answer": answer,
                "grounded": False,
                "level": lvl.lower(),
                "subject": "Vana Conversation",
                "source": "vana_conversation_clean",
            })
    rng.shuffle(all_rows)
    return all_rows[:n_train], all_rows[n_train : n_train + n_val]


def unify_persona_prefix(row: dict) -> dict:
    """Ensure 100% of training rows match the exact 'You are Vana...' prefix used at inference."""
    p = row.get("prompt", "")
    if not p.startswith("You are Vana"):
        lvl_raw = str(row.get("level", "degree")).strip().lower()
        lvl_map = {"student": "Student", "degree": "Degree", "phd": "PhD", "professor": "Professor"}
        lvl_key = lvl_map.get(lvl_raw, "Degree")
        # Strip legacy inline [Level: ...] tags if present
        p_clean = re.sub(r"\[Level:\s*(?:Student|Degree|PhD|Professor)\]\s*", "", p, flags=re.I)
        row["prompt"] = f"{LEVEL_PREFIXES[lvl_key]}\n{p_clean}"
    return row


def purify_jsonl(path: Path, add_rows: list) -> tuple:
    kept = []
    dropped = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") == "vana_conversation_clean":
                continue  # idempotent re-runs
            if is_garbled_answer(r.get("answer", "")) or is_garbled_text(r.get("prompt", "").replace("<|facts|>", " ").replace("<|q|>", " ").replace("<|a|>", " "), min_len=15):
                dropped += 1
                continue
            r = unify_persona_prefix(r)
            # Ensure SimPO also explicitly rejects noisy/garbled drafts when no rejected field exists
            if "rejected" not in r and r.get("source") == "vana_conversation_clean":
                r["rejected"] = "1. Identify topic State Physics units:0 over 2 L, level equals unknown."
            kept.append(r)
    combined = kept + add_rows
    rng = random.Random(42)
    rng.shuffle(combined)
    with path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(kept), dropped, len(combined)


def main() -> None:
    pre_kept, pre_drop = purify_pretrain_corpus(PRE_P)
    print(f"pretrain_physics.txt: kept_lines={pre_kept:,}, dropped_noisy={pre_drop:,}")
    add_tr, add_va = build_conversational_rows(1600, 120)
    tr_kept, tr_drop, tr_tot = purify_jsonl(TRAIN_P, add_tr)
    va_kept, va_drop, va_tot = purify_jsonl(VAL_P, add_va)
    print(f"train.jsonl: kept={tr_kept:,}, dropped_garbled={tr_drop:,}, added_conv={len(add_tr):,} -> total={tr_tot:,}")
    print(f"val.jsonl  : kept={va_kept:,}, dropped_garbled={va_drop:,}, added_conv={len(add_va):,} -> total={va_tot:,}")

    # Rebuild colab_physics_data.zip cleanly and verify CRC
    with zipfile.ZipFile(ZIP_P, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in (TRAIN_P, VAL_P, PRE_P, TOK_P):
            zf.write(p, arcname=p.name)
    with zipfile.ZipFile(ZIP_P, "r") as zf:
        assert zf.testzip() is None, "CRC check failed on rebuilt colab_physics_data.zip!"
    print(f"Rebuilt {ZIP_P.name}: {ZIP_P.stat().st_size / (1024*1024):.2f} MB (CRC OK)")


if __name__ == "__main__":
    main()
