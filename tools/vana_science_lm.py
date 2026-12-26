#!/usr/bin/env python3
"""Vana Science LM Engineer agent.

Audits and safely repairs Vana's scientific SFT data (train/val/self-learn) the way
a scientific-LM data engineer would, without changing equation meaning:

  --audit         Quality report: mojibake (ftfy), LaTeX residue (pylatexenc),
                  equation parse integrity (sympy), variable-definition coverage,
                  SI units, Greek symbols, robotic boilerplate, opener diversity,
                  near-duplicate answers (datasketch MinHash LSH).
  --fix           Safe repairs only: ftfy encoding fix + LaTeX -> readable text.
                  Equations are never rewritten; rows are never invented.
  --speak TEXT    Convert a LaTeX / ASCII-math string into spoken teacher English.
  --report PATH   Write the JSON report (default: build/science_lm_report.json).

Libraries are optional; each check degrades gracefully if its library is missing.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tools" / "llm_train" / "data"
FILES = ["train.jsonl", "val.jsonl", "vana_self_learn.jsonl"]

try:
    import ftfy  # type: ignore
    from ftfy.badness import is_bad as _is_mojibake  # type: ignore
except Exception:
    ftfy = None
    _is_mojibake = None
try:
    from pylatexenc.latex2text import LatexNodes2Text  # type: ignore
    _L2T = LatexNodes2Text()
except Exception:
    _L2T = None
try:
    import sympy  # type: ignore
    from sympy.parsing.sympy_parser import (  # type: ignore
        parse_expr, standard_transformations, implicit_multiplication_application, convert_xor,
    )
    _TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)
except Exception:
    sympy = None
try:
    from datasketch import MinHash, MinHashLSH  # type: ignore
except Exception:
    MinHash = None

THINK_RE = re.compile(r"<think>[\s\S]*?</think>")
LATEX_RE = re.compile(r"\\(?:frac|int|sum|sqrt|partial|nabla|hbar|alpha|beta|gamma|theta|lambda|omega|psi|mathrm|vec|cdot|times|left|right)\b|\$[^$]+\$")
ASCII_EQ_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]{0,6})\s*=\s*([A-Za-z0-9_+\-*/^()]+(?:\s*[+\-*/^]\s*[A-Za-z0-9_+\-*/^()]+)*)")
SI_RE = re.compile(r"\b(joules?|volts?|meters?|metres?|kelvin|hertz|newtons?|teslas?|coulombs?|watts?|ohms?|amperes?|pascals?|electron volts?|kilograms?|seconds?|farads?|henr(?:y|ies)|webers?|moles?)\b", re.I)
GREEK_RE = re.compile(r"\b(alpha|beta|gamma|delta|epsilon|zeta|eta|theta|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|chi|psi|omega|h bar|h-bar)\b|[\u0370-\u03FF\u210F]", re.I)
VARDEF_RE = re.compile(r"\bwhere\b|\bis the\b|\bstands for\b|\bdenotes\b|\bmeasured in\b", re.I)
BOILERPLATE = [
    "here is the clear physical picture",
    "keep that physical intuition in mind",
    "the key idea in physics here is straightforward",
    "would you like to test this with a quick numerical example",
    "notice what is happening physically",
]


def spoken(answer: str) -> str:
    return THINK_RE.sub("", answer).strip()


def latex_to_spoken(text: str) -> str:
    t = text
    if _L2T is not None and LATEX_RE.search(t):
        try:
            t = _L2T.latex_to_text(t)
        except Exception:
            pass
    greek = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "Δ": "Delta", "ε": "epsilon",
             "θ": "theta", "λ": "lambda", "μ": "mu", "ν": "nu", "π": "pi", "ρ": "rho", "σ": "sigma",
             "τ": "tau", "φ": "phi", "ψ": "psi", "ω": "omega", "Ω": "Omega", "ℏ": "h bar", "\u0127": "h bar", "∇": "del",
             "∂": "partial", "√": "square root of ", "≈": " approximately ", "≤": " less than or equal to ",
             "≥": " greater than or equal to ", "×": " times ", "·": " times ", "²": " squared", "³": " cubed"}
    for k, v in greek.items():
        t = t.replace(k, f" {v} ")
    t = re.sub(r"\^2\b", " squared", t)
    t = re.sub(r"\^3\b", " cubed", t)
    t = re.sub(r"\^\{?([A-Za-z0-9\-]+)\}?", r" to the \1", t)
    t = re.sub(r"_\{?([A-Za-z0-9]+)\}?", r" sub \1", t)
    t = t.replace("=", " equals ").replace("/", " over ").replace("*", " times ").replace("+", " plus ")
    return re.sub(r"\s+", " ", t).strip()


def equation_parses(lhs: str, rhs: str) -> bool:
    if sympy is None:
        return True
    try:
        parse_expr(rhs.replace(" ", ""), transformations=_TRANS, evaluate=False)
        return True
    except Exception:
        return False


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def audit_rows(rows: list[dict], sample_eq: int = 4000) -> dict:
    n = len(rows)
    answers = [spoken(r.get("answer", "")) for r in rows]
    moji = sum(1 for a in answers if _is_mojibake is not None and _is_mojibake(a))
    latex = sum(1 for a in answers if LATEX_RE.search(a))
    si = sum(1 for a in answers if SI_RE.search(a))
    greek = sum(1 for a in answers if GREEK_RE.search(a))
    boiler = sum(1 for a in answers if any(b in a.lower() for b in BOILERPLATE))

    eq_rows = [a for a in answers if ASCII_EQ_RE.search(a) or " equals " in a]
    vardef = sum(1 for a in eq_rows if VARDEF_RE.search(a))

    rng = random.Random(7)
    eq_total = eq_fail = 0
    fail_examples: list[str] = []
    for a in rng.sample(answers, min(sample_eq, n)):
        for m in ASCII_EQ_RE.finditer(a):
            eq_total += 1
            if not equation_parses(m.group(1), m.group(2)):
                eq_fail += 1
                if len(fail_examples) < 5:
                    fail_examples.append(m.group(0)[:80])

    openers = Counter(" ".join(a.split()[:4]).lower() for a in answers if a)
    top_open = openers.most_common(5)
    top_share = (top_open[0][1] / n) if top_open and n else 0.0

    near_dup = 0
    if MinHash is not None and n:
        lsh = MinHashLSH(threshold=0.9, num_perm=64)
        for i, a in enumerate(rng.sample(answers, min(6000, n))):
            mh = MinHash(num_perm=64)
            for sh in {a[j:j + 5] for j in range(max(1, len(a) - 4))}:
                mh.update(sh.encode("utf-8"))
            if lsh.query(mh):
                near_dup += 1
            else:
                lsh.insert(str(i), mh)

    pct = lambda x: round(100.0 * x / max(1, n), 2)
    return {
        "rows": n,
        "mojibake_pct": pct(moji),
        "latex_residue_pct": pct(latex),
        "equation_rows_pct": pct(len(eq_rows)),
        "variable_definition_coverage_pct": round(100.0 * vardef / max(1, len(eq_rows)), 2),
        "si_units_pct": pct(si),
        "greek_symbols_pct": pct(greek),
        "robotic_boilerplate_pct": pct(boiler),
        "equations_checked": eq_total,
        "equation_parse_fail_pct": round(100.0 * eq_fail / max(1, eq_total), 2),
        "equation_fail_examples": fail_examples,
        "top_openers": top_open,
        "top_opener_share_pct": round(100.0 * top_share, 2),
        "near_duplicate_answers_in_sample": near_dup,
        "libs": {"ftfy": ftfy is not None, "pylatexenc": _L2T is not None,
                 "sympy": sympy is not None, "datasketch": MinHash is not None},
    }


def verdict(rep: dict) -> list[str]:
    issues = []
    if rep["mojibake_pct"] > 0.1: issues.append("mojibake > 0.1% -> run --fix")
    if rep["latex_residue_pct"] > 0.5: issues.append("raw LaTeX in spoken answers -> run --fix")
    if rep["robotic_boilerplate_pct"] > 2.0: issues.append("robotic boilerplate > 2% -> run preprocess_scientific_dataset.py")
    if rep["top_opener_share_pct"] > 8.0: issues.append("low opener diversity (one opener > 8%)")
    if rep["equation_parse_fail_pct"] > 25.0: issues.append("many unparseable ASCII equations (review examples)")
    return issues


def fix_file(path: Path) -> tuple[int, int]:
    rows = load(path)
    changed = 0
    for r in rows:
        a0 = r.get("answer", "")
        m = THINK_RE.search(a0)
        head = a0[: m.end()] if m else ""
        body = a0[m.end():] if m else a0
        b1 = ftfy.fix_text(body) if ftfy is not None else body
        if LATEX_RE.search(b1):
            b1 = latex_to_spoken(b1)
        if b1 != body:
            r["answer"] = head + ("\n" if head and not b1.startswith("\n") else "") + b1.lstrip("\n") if head else b1
            changed += 1
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows), changed


def main() -> int:
    ap = argparse.ArgumentParser(description="Vana Science LM Engineer")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--speak", type=str, default=None)
    ap.add_argument("--report", type=str, default=str(ROOT / "build" / "science_lm_report.json"))
    args = ap.parse_args()

    if args.speak is not None:
        print(latex_to_spoken(args.speak))
        return 0

    if args.fix:
        for fn in FILES:
            p = DATA / fn
            if p.exists():
                total, changed = fix_file(p)
                print(f"[FIX] {fn}: {changed:,}/{total:,} rows repaired (encoding/LaTeX only)")

    if args.audit or not (args.fix or args.speak):
        report = {}
        bad = 0
        print("\n================ VANA SCIENCE LM ENGINEER - DATASET REPORT ================")
        for fn in FILES:
            p = DATA / fn
            if not p.exists():
                continue
            rep = audit_rows(load(p))
            report[fn] = rep
            issues = verdict(rep)
            bad += len(issues)
            tag = "PASS" if not issues else "WARN"
            print(f"  [{tag}] {fn}: rows={rep['rows']:,} | eq_rows={rep['equation_rows_pct']}% | "
                  f"var_defs={rep['variable_definition_coverage_pct']}% | SI={rep['si_units_pct']}% | "
                  f"greek={rep['greek_symbols_pct']}%")
            print(f"         mojibake={rep['mojibake_pct']}% | latex={rep['latex_residue_pct']}% | "
                  f"boilerplate={rep['robotic_boilerplate_pct']}% | eq_parse_fail={rep['equation_parse_fail_pct']}% "
                  f"of {rep['equations_checked']} | near_dups={rep['near_duplicate_answers_in_sample']} | "
                  f"top_opener={rep['top_opener_share_pct']}%")
            for i in issues:
                print(f"         -> {i}")
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("----------------------------------------------------------------------------")
        print(f"  VERDICT: {'GO' if bad == 0 else f'{bad} WARNING(S)'} | report -> {args.report}")
        print("============================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
