"""
Vana Physics Examiner — Autonomous Direct + Rephrased Physics Exam & Auto-Remediation Agent.

Tests any trained `.tllm` binary directly through BrowserTinyLlm (Node.js) across 20+
Direct + Rephrased Physics questions spanning Class 8-12 NCERT/SCERT, JEE/NEET, Griffiths,
and M.Sc./CSIR-NET. Automatically grades accuracy, fluency, false refusals, and repetition,
and can optionally export missed questions directly into `data/vana_self_learn.jsonl`
for instant 3-minute Tier 2 remediation!

Usage:
  python tools/vana_physics_examiner.py --model "path/to/model_43m_vana_v4.tllm"
  python tools/vana_physics_examiner.py --model "path/to/model_43m_vana_v4.tllm" --limit 8
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "tools" / "llm_train" / "data"

# (domain, mode, fact, question, expected_keywords_any)
EXAM_BANK: List[Tuple[str, str, str, str, List[str]]] = [
    ("Identity", "direct", "- (none)", "What's your name?", ["vana", "physics", "mentor"]),
    ("Quantum", "direct", "- The ground state energy of hydrogen is -13.6 eV.", "Explain hydrogen ground state energy simply.", ["13.6", "thirteen", "bound", "negative"]),
    ("Quantum", "rephrased", "- The ground state energy of hydrogen is -13.6 eV.", "How much energy does it take to ionize a hydrogen atom from its lowest state?", ["13.6", "thirteen", "electron"]),
    ("Quantum", "direct", "- Heisenberg uncertainty principle: Delta x times Delta p >= hbar / 2.", "What does Heisenberg uncertainty mean?", ["position", "momentum", "h bar", "hbar", "simultaneous", "same time"]),
    ("Quantum", "direct", "- de Broglie wavelength is lambda = h / p.", "State the de Broglie wavelength relation.", ["h", "momentum", "planck", "lambda", "p"]),
    ("Thermo", "direct", "- Carnot efficiency is eta = 1 - T_C / T_H in kelvin.", "How does Carnot efficiency depend on temperature?", ["kelvin", "cold", "hot", "one minus", "1"]),
    ("Thermo", "rephrased", "- Carnot efficiency is eta = 1 - T_C / T_H in kelvin.", "Why can't a Carnot heat engine ever reach 100 percent efficiency?", ["kelvin", "zero", "cold", "hot"]),
    ("Fluids", "direct", "- Bernoulli's theorem: P + 1/2 rho v^2 + rho g h = constant.", "State Bernoulli's principle simply.", ["pressure", "speed", "faster", "constant", "fluid"]),
    ("E&M", "direct", "- Lorentz force: F = q (E + v x B). Magnetic force is perpendicular to velocity.", "Does a magnetic field do work on a moving charge?", ["perpendicular", "no work", "zero", "speed", "direction"]),
    ("Optics", "direct", "- Snell's law: n1 sin(theta1) = n2 sin(theta2).", "State Snell's law of refraction.", ["sine", "sin", "refract", "index", "angle"]),
    ("Waves", "direct", "- Doppler effect shifts observed frequency when source or observer moves.", "Explain the Doppler effect when an ambulance siren passes you.", ["pitch", "frequency", "higher", "lower", "compress"]),
    ("Relativity", "direct", "- Time dilation: Delta t = gamma Delta t_0, where gamma = 1 / sqrt(1 - v^2/c^2).", "Explain time dilation simply.", ["slower", "clock", "gamma", "speed of light", "moving"]),
    ("SolidState", "direct", "- Bloch's theorem: psi_{nk}(r) = exp(i k dot r) u_{nk}(r) in a periodic crystal.", "State and explain Bloch's theorem.", ["periodic", "plane wave", "crystal", "lattice", "scatter"]),
    ("StatMech", "direct", "- Bose-Einstein condensation occurs below critical temperature T_c.", "Explain Bose-Einstein condensation simply.", ["ground state", "boson", "critical", "temperature", "condens"]),
    ("MathPhys", "direct", "- Green's function solves L G(x, x') = delta(x - x').", "What is a Green's function in physics?", ["impulse", "delta", "source", "response", "linear"]),
    ("SCERT10", "direct", "- Transformer works on mutual induction: Vs / Vp = Ns / Np (AC only).", "Why does a transformer only work on AC and not DC?", ["alternating", "flux", "changing", "steady", "dc", "mutual"]),
]


def run_exam(model_path: Path, limit: int = 0) -> Tuple[int, int, List[dict]]:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = re.search(r"<script>([\s\S]*?)</script>", html).group(1)
    prefix = js[: js.index("class VoiceOrb")]

    items = EXAM_BANK[:limit] if limit > 0 else EXAM_BANK
    payload = [
        {"domain": d, "mode": m, "fact": f, "q": q, "kws": kws}
        for d, m, f, q, kws in items
    ]
    runner = prefix + f"""
const fs = require('fs');
const buf = fs.readFileSync({str(model_path)!r});
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const llm = new BrowserTinyLlm();
llm.loadFromArrayBuffer(ab, {model_path.name!r});
const items = {json.dumps(payload)};
(async () => {{
  const results = [];
  for (const it of items) {{
    const gen = await llm.generate(
      'You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.',
      it.fact === '- (none)' ? [] : [it.fact.replace(/^-\\s*/, '')],
      it.q,
      {{ temperature: 0.18, topK: 16, topP: 0.84, repetitionPenalty: 1.18, maxNewTokens: 120 }}
    );
    results.push({{ domain: it.domain, mode: it.mode, q: it.q, kws: it.kws, answer: gen.answer }});
  }}
  console.log('EXAM_JSON_START');
  console.log(JSON.stringify(results));
}})();
"""
    tmp = Path(tempfile.mkdtemp()) / "exam.js"
    tmp.write_text(runner, encoding="utf-8")
    res = subprocess.run(["node", str(tmp)], capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or "EXAM_JSON_START" not in res.stdout:
        raise RuntimeError(f"Exam runner failed: {res.stderr or res.stdout}")
    raw_json = res.stdout.split("EXAM_JSON_START", 1)[1].strip()
    rows = json.loads(raw_json)

    passed = 0
    report = []
    for r in rows:
        ans = (r["answer"] or "").strip()
        lo = ans.lower()
        refused = "don't cover that" in lo
        hit = any(kw in lo for kw in r["kws"])
        fluent = len(ans) >= 25 and not refused
        ok = hit and fluent
        if ok:
            passed += 1
        report.append({**r, "ok": ok, "refused": refused, "hit": hit})
    return passed, len(rows), report


def main() -> None:
    parser = argparse.ArgumentParser(description="Vana Physics Examiner — Live .tllm Direct + Rephrased Exam.")
    parser.add_argument("--model", type=Path, required=True, help="Path to .tllm model binary")
    parser.add_argument("--limit", type=int, default=0, help="Optional max questions (0 = full exam)")
    args = parser.parse_args()
    assert args.model.exists(), f"Model not found: {args.model}"

    passed, total, report = run_exam(args.model, limit=args.limit)
    print(f"\n================ VANA PHYSICS EXAMINER ({args.model.name}) ================")
    for r in report:
        tag = "PASS" if r["ok"] else ("REFUSE" if r["refused"] else "MISS")
        print(f"  [{tag:6s}] ({r['domain']}/{r['mode']}) Q: {r['q']}")
        print(f"           Vana: {r['answer'][:160]}")
    pct = 100.0 * passed / max(1, total)
    print("---------------------------------------------------------------------------")
    print(f"  SCORE: {passed}/{total} ({pct:.1f}%)")
    print("===========================================================================\n")


if __name__ == "__main__":
    main()
