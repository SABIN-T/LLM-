"""
Vana Worked Physics Problem-Solving + Mistake-Correction Self-Learning Dataset
Generator (idempotent, 100% <think> tagged, 0 emojis, 0 demo data).

Generates:
  1. ~1,200 exact Python-computed step-by-step Physics numerical problem derivations
     across 12 core CSIR-NET/GATE/Degree/Student formulas (Given -> Formula ->
     Substitution -> Exact Answer + Unit Check in natural spoken English).
  2. ~400 mistake-correction & self-verification dialogues teaching Vana to catch
     sign/factor errors, accept user corrections gracefully, and re-derive cleanly.

Merges idempotently into `tools/llm_train/data/train.jsonl` & `val.jsonl`,
appends spoken derivation prose to `pretrain_physics.txt`, and rebuilds
`tools/llm_train/data/colab_physics_data.zip`.
"""

from __future__ import annotations

import json
import math
import random
import re
import zipfile
from pathlib import Path
from typing import List, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
PRETRAIN_PATH = DATA_DIR / "pretrain_physics.txt"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
ZIP_PATH = DATA_DIR / "colab_physics_data.zip"

SOURCE_TAG = "vana_physics_problems_and_corrections"
PRETRAIN_MARKER = "=== VANA WORKED PHYSICS PROBLEMS & SELF-CORRECTION CORPUS ==="

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
DEMO_TOKENS = ("bluetiger42", "cooper", "dentist")

ROLE_PROMPTS = {
    "student": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Student.",
    "degree": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.",
    "phd": "You are Vana, a wise and rigorous Physics study mentor. Speak clearly and naturally without markdown. Level: PhD.",
    "professor": "You are Vana, a wise and authoritative Physics professor. Speak clearly and naturally without markdown. Level: Professor.",
}


def fmt_num(v: float) -> str:
    if abs(v) >= 1e5 or (0 < abs(v) < 1e-3):
        s = f"{v:.3e}"
        m, e = s.split("e")
        ei = int(e)
        exp_s = f"minus {abs(ei)}" if ei < 0 else str(ei)
        return f"{m} times 10 to the {exp_s}"
    return f"{v:.3f}".rstrip("0").rstrip(".")


def build_numerical_problems(rng: random.Random) -> Tuple[List[dict], List[str]]:
    rows: List[dict] = []
    paras: List[str] = []
    levels = ["student", "degree", "phd", "professor"]

    # 1. Hydrogen Bohr energy levels E_n = -13.606 / n^2 eV (and transitions)
    for i in range(110):
        n = rng.randint(1, 8)
        e_val = -13.606 / (n * n)
        lvl = levels[i % 4]
        q = f"Vana, calculate the energy of an electron in the n equals {n} state of hydrogen."
        fact = "Hydrogen Bohr energy levels: E_n = -13.606 eV / n^2."
        ans = (
            f"Let us solve this step by step. For hydrogen, E n equals minus 13.606 electron volts over n squared. "
            f"Substituting n equals {n}, n squared is {n*n}. Dividing minus 13.606 by {n*n} gives minus {fmt_num(abs(e_val))} electron volts. "
            f"Notice the negative sign confirms the electron is still bound to the proton."
        )
        think = (
            "<think>\n"
            f"1. Given n={n} in hydrogen. Formula: E_n = -13.606 / n^2 eV.\n"
            f"2. Compute n^2 = {n*n}, E_n = -13.606 / {n*n} = {e_val:.3f} eV.\n"
            "3. State steps clearly in spoken English with unit check.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Atomic Physics", "source": SOURCE_TAG})
        if i < 12:
            paras.append(f"Worked Physics Problem (Hydrogen Atom): {q} {ans}")

    # 2. Carnot efficiency eta = 1 - T_C / T_H
    for i in range(110):
        tc = rng.randrange(200, 500, 10)
        th = tc + rng.randrange(100, 700, 20)
        eta = (1.0 - tc / th) * 100.0
        lvl = levels[i % 4]
        q = f"A Carnot engine operates between {th} kelvin and {tc} kelvin. What is its maximum efficiency?"
        fact = "Carnot efficiency: eta_C = 1 - T_C / T_H (temperatures in Kelvin)."
        ans = (
            f"First check the units: both temperatures are already in kelvin, with T hot equals {th} kelvin and T cold equals {tc} kelvin. "
            f"Using Carnot efficiency equals one minus T cold over T hot, we get one minus {tc} over {th}, which equals {fmt_num(eta)} percent."
        )
        think = (
            "<think>\n"
            f"1. Given T_H={th} K, T_C={tc} K. Formula: eta = 1 - T_C/T_H.\n"
            f"2. Compute 1 - {tc}/{th} = {eta/100:.4f} = {eta:.2f}%.\n"
            "3. Verify 0 < eta < 100% and explain aloud.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Thermodynamics", "source": SOURCE_TAG})
        if i < 12:
            paras.append(f"Worked Physics Problem (Carnot Engine): {q} {ans}")

    # 3. Relativistic Lorentz factor gamma = 1 / sqrt(1 - beta^2)
    for i in range(110):
        beta = round(rng.uniform(0.20, 0.96), 2)
        gamma = 1.0 / math.sqrt(1.0 - beta * beta)
        lvl = levels[i % 4]
        q = f"Find the Lorentz factor gamma for a particle moving at {beta} times the speed of light."
        fact = "Special relativity Lorentz factor: gamma = 1 / sqrt(1 - v^2 / c^2)."
        ans = (
            f"We use gamma equals one over square root of one minus v squared over c squared. "
            f"Here v over c is {beta}, so beta squared is {fmt_num(beta*beta)}, and one minus beta squared is {fmt_num(1-beta*beta)}. "
            f"Taking one over the square root gives gamma equals {fmt_num(gamma)}, which is greater than one as expected."
        )
        think = (
            "<think>\n"
            f"1. Given beta = v/c = {beta}. Formula: gamma = 1/sqrt(1 - beta^2).\n"
            f"2. 1 - {beta}^2 = {1-beta*beta:.4f}, gamma = {gamma:.3f}.\n"
            "3. Check gamma > 1 and speak clearly.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Relativity", "source": SOURCE_TAG})
        if i < 12:
            paras.append(f"Worked Physics Problem (Special Relativity): {q} {ans}")

    # 4. Photon energy E = 1240 eV*nm / lambda(nm)
    for i in range(110):
        lam = rng.randrange(150, 950, 10)
        e_ev = 1239.84 / lam
        lvl = levels[i % 4]
        q = f"Calculate the energy in electron volts of a photon with wavelength {lam} nanometers."
        fact = "Photon energy: E = h*c/lambda, with h*c = 1239.84 eV*nm."
        ans = (
            f"A great exam shortcut is E equals h c over lambda, where h c is 1239.84 electron volt nanometers. "
            f"Dividing 1239.84 by {lam} nanometers gives {fmt_num(e_ev)} electron volts."
        )
        think = (
            "<think>\n"
            f"1. Given lambda={lam} nm. Use E = hc/lambda = 1239.84 / {lam} eV.\n"
            f"2. Result = {e_ev:.3f} eV.\n"
            "3. Speak clearly with units.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Quantum Mechanics", "source": SOURCE_TAG})
        if i < 12:
            paras.append(f"Worked Physics Problem (Photon Energy): {q} {ans}")

    # 5. de Broglie wavelength of an electron accelerated through V volts: lambda = 1.2264 / sqrt(V) nm
    for i in range(110):
        volts = rng.choice([25, 36, 49, 64, 81, 100, 144, 225, 400, 625, 900, 1600, 2500, 10000])
        lam_nm = 1.2264 / math.sqrt(volts)
        lvl = levels[i % 4]
        q = f"What is the de Broglie wavelength of an electron accelerated from rest through {volts} volts?"
        fact = "Electron de Broglie wavelength for accelerating potential V: lambda = 1.2264 / sqrt(V) nm (non-relativistic)."
        ans = (
            f"For a non-relativistic electron accelerated through V volts, lambda equals 1.2264 over square root of V nanometers. "
            f"The square root of {volts} is {fmt_num(math.sqrt(volts))}, so dividing gives {fmt_num(lam_nm)} nanometers."
        )
        think = (
            "<think>\n"
            f"1. Given V={volts} V. Formula: lambda = h/sqrt(2meV) = 1.2264/sqrt(V) nm.\n"
            f"2. sqrt({volts})={math.sqrt(volts):.2f}, lambda={lam_nm:.4f} nm.\n"
            "3. Deliver clear spoken solution.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Quantum Mechanics", "source": SOURCE_TAG})

    # 6. 1D Infinite Potential Well energy ratio / level scaling E_n = n^2 * E_1
    for i in range(110):
        e1 = round(rng.uniform(0.5, 5.0), 1)
        n = rng.randint(2, 7)
        en = e1 * n * n
        lvl = levels[i % 4]
        q = f"In a 1D infinite potential well, the ground state energy is {e1} electron volts. What is the energy of the n equals {n} state?"
        fact = "1D infinite well energy levels: E_n = n^2 * pi^2 * hbar^2 / (2*m*L^2) = n^2 * E_1."
        ans = (
            f"In a 1D infinite square well, energy scales as n squared times the ground state energy E one. "
            f"For n equals {n}, n squared is {n*n}. Multiplying {n*n} by {e1} electron volts gives {fmt_num(en)} electron volts."
        )
        think = (
            "<think>\n"
            f"1. Given E_1={e1} eV, n={n}. Formula: E_n = n^2 * E_1.\n"
            f"2. Compute {n*n} * {e1} = {en:.2f} eV.\n"
            "3. Speak clearly.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Quantum Mechanics", "source": SOURCE_TAG})

    # 7. Series RLC Resonance Frequency f_0 = 1 / (2*pi*sqrt(L*C))
    for i in range(110):
        l_mh = rng.choice([1, 2, 4, 5, 10, 20, 25, 50, 100])
        c_uf = rng.choice([1, 2, 4, 5, 10, 20, 25, 50, 100])
        f0 = 1.0 / (2.0 * math.pi * math.sqrt((l_mh * 1e-3) * (c_uf * 1e-6)))
        lvl = levels[i % 4]
        q = f"Find the resonant frequency of a series RLC circuit with inductance {l_mh} millihenries and capacitance {c_uf} microfarads."
        fact = "Series RLC resonance frequency: f_0 = 1 / (2*pi*sqrt(L*C))."
        ans = (
            f"At resonance, inductive and capacitive reactance cancel, giving f naught equals one over two pi times square root of L C. "
            f"Converting {l_mh} millihenries and {c_uf} microfarads to SI units and substituting yields {fmt_num(f0)} hertz."
        )
        think = (
            "<think>\n"
            f"1. Given L={l_mh}e-3 H, C={c_uf}e-6 F. Formula: f_0 = 1/(2*pi*sqrt(L*C)).\n"
            f"2. f_0 = {f0:.2f} Hz.\n"
            "3. Present clearly in spoken English.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Electromagnetic Theory", "source": SOURCE_TAG})

    # 8. Nuclear radius R = R_0 * A^(1/3), R_0 = 1.2 fm
    for i in range(110):
        a_mass = rng.choice([8, 27, 64, 125, 216, 16, 40, 56, 108, 197, 235, 238])
        rad = 1.2 * (a_mass ** (1.0 / 3.0))
        lvl = levels[i % 4]
        q = f"Estimate the nuclear radius of a nucleus with mass number A equals {a_mass}."
        fact = "Nuclear radius empirical formula: R = R_0 * A^(1/3), with R_0 approx 1.2 fm."
        ans = (
            f"Using R equals R naught times A to the power of one third with R naught approximately 1.2 femtometers, "
            f"the cube root of {a_mass} is {fmt_num(a_mass**(1/3))}. Multiplying by 1.2 gives {fmt_num(rad)} femtometers."
        )
        think = (
            "<think>\n"
            f"1. Given A={a_mass}, R_0=1.2 fm. Formula: R = 1.2 * A^(1/3).\n"
            f"2. A^(1/3) = {a_mass**(1/3):.3f}, R = {rad:.2f} fm.\n"
            "3. Speak clearly with femtometers unit.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Nuclear & Particle Physics", "source": SOURCE_TAG})

    # 9. Radioactive decay remaining fraction N(t) = N_0 * (1/2)^(t / T_half)
    for i in range(110):
        thalf = rng.choice([2, 4, 5, 8, 10, 12, 15, 20])
        k_half = rng.randint(1, 5)
        t_el = thalf * k_half
        frac = 100.0 * (0.5 ** k_half)
        lvl = levels[i % 4]
        q = f"A radioactive sample has a half-life of {thalf} hours. What percentage remains after {t_el} hours?"
        fact = "Radioactive decay: N(t) = N_0 * (1/2)^(t / T_half)."
        ans = (
            f"Count the number of half-lives first: {t_el} divided by {thalf} is {k_half} half-lives. "
            f"Each half-life cuts the sample in half, so raising one half to the power {k_half} leaves {fmt_num(frac)} percent of the original nuclei."
        )
        think = (
            "<think>\n"
            f"1. Given T_half={thalf} h, t={t_el} h -> {k_half} half-lives.\n"
            f"2. Remaining fraction = (1/2)^{k_half} = {frac:.3f}%.\n"
            "3. Explain clearly.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Nuclear & Particle Physics", "source": SOURCE_TAG})

    # 10. Bragg diffraction 2*d*sin(theta) = n*lambda -> lambda
    for i in range(110):
        d_a = round(rng.uniform(1.5, 4.0), 2)
        deg = rng.choice([15, 30, 45, 60])
        lam = 2.0 * d_a * math.sin(math.radians(deg))
        lvl = levels[i % 4]
        q = f"First-order Bragg diffraction occurs at {deg} degrees from crystal planes spaced {d_a} angstroms apart. Find the X-ray wavelength."
        fact = "Bragg's law: 2*d*sin(theta) = n*lambda."
        ans = (
            f"By Bragg's law, two d times sine of theta equals n lambda. For first order, n equals one, "
            f"so lambda equals two times {d_a} times sine of {deg} degrees, which comes out to {fmt_num(lam)} angstroms."
        )
        think = (
            "<think>\n"
            f"1. Given d={d_a} A, theta={deg} deg, n=1. Formula: lambda = 2*d*sin(theta).\n"
            f"2. Compute 2 * {d_a} * sin({deg} deg) = {lam:.3f} A.\n"
            "3. Speak clearly with angstrom units.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Solid State Physics", "source": SOURCE_TAG})

    # 11. Quantum Harmonic Oscillator energy levels E_n = (n + 1/2)*hbar*omega
    for i in range(110):
        hw = round(rng.uniform(0.2, 4.0), 1)
        n = rng.randint(0, 6)
        en = (n + 0.5) * hw
        lvl = levels[i % 4]
        q = f"A quantum harmonic oscillator has level spacing h bar omega equal to {hw} electron volts. What is the energy of the n equals {n} state?"
        fact = "Quantum harmonic oscillator: E_n = (n + 1/2)*hbar*omega."
        ans = (
            f"Remember the zero-point energy! E n equals n plus one half times h bar omega. "
            f"For n equals {n}, we multiply {fmt_num(n + 0.5)} by {hw} electron volts to get {fmt_num(en)} electron volts."
        )
        think = (
            "<think>\n"
            f"1. Given hbar*omega={hw} eV, n={n}. Formula: E_n = (n + 0.5)*hbar*omega.\n"
            f"2. Compute ({n}+0.5)*{hw} = {en:.3f} eV.\n"
            "3. Remind student of zero-point shift.\n"
            "</think>\n"
        )
        rows.append({"prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>", "answer": think + ans, "grounded": True, "level": lvl, "subject": "Quantum Mechanics", "source": SOURCE_TAG})

    return rows, paras


def build_mistake_correction_rows(rng: random.Random) -> List[dict]:
    """Train Vana to gracefully catch mistakes, re-check logic, and learn from student corrections."""
    templates = [
        (
            "Quantum Mechanics",
            "1D SHO energy: E_n = (n + 1/2)*hbar*omega; ground state E_0 = hbar*omega/2 (never zero).",
            "Wait Vana, earlier you forgot the zero-point energy for the harmonic oscillator ground state.",
            "Good catch, thank you for pointing that out! The ground state energy of a quantum harmonic oscillator is not zero; it is one half h bar omega because of the Heisenberg uncertainty principle. I have noted that correction.",
            "The ground state energy is zero.",
        ),
        (
            "Atomic & Molecular Physics",
            "Diatomic homonuclear X2 reduced mass mu = m1*m2/(m1+m2) = m/2 (not m or 2m).",
            "Hold on Vana, I think you used atomic mass m instead of reduced mass m over 2 for a homonuclear diatomic molecule.",
            "You are completely right, thank you for catching that! For a homonuclear diatomic molecule X2, the reduced mass mu equals m times m over 2m, which is m over 2. Using m instead of m over 2 introduces a square root of 2 error in the vibrational frequency.",
            "For X2, the reduced mass is just m.",
        ),
        (
            "Thermodynamics",
            "Carnot efficiency eta_C = 1 - T_C / T_H requires absolute temperatures in Kelvin, never Celsius.",
            "Vana, check the units in Carnot efficiency! We cannot plug Celsius directly into T cold over T hot.",
            "Sharp catch! Carnot efficiency one minus T cold over T hot only holds in absolute kelvin. Always add 273.15 to Celsius before dividing, otherwise the ratio gives the wrong efficiency.",
            "You can divide Celsius temperatures directly in Carnot efficiency.",
        ),
        (
            "Electromagnetic Theory",
            "Faraday's law emf = -dPhi_B/dt; the minus sign is Lenz's law enforcing energy conservation.",
            "Wait Vana, you missed the minus sign in Faraday's law!",
            "Thank you for catching that sign! Faraday's law is emf equals minus d Phi B by dt. That minus sign is Lenz's law, showing the induced emf always opposes the change in magnetic flux.",
            "Faraday's law has a plus sign, emf equals dPhi by dt.",
        ),
        (
            "Relativity",
            "Full relativistic energy-momentum relation: E^2 = (p*c)^2 + (m*c^2)^2; for photons m=0 so E = p*c.",
            "Vana, E equals m c squared does not work for a massless photon—check the full equation.",
            "Great correction! E equals m c squared only applies at rest. The full invariant equation is E squared equals p c squared plus m c squared quantity squared, so for a massless photon with m equals zero it simplifies cleanly to E equals p times c.",
            "A photon has zero energy because its rest mass is zero.",
        ),
        (
            "Solid State Physics",
            "Debye low-temperature heat capacity scales as C_V ~ T^3 (T << Theta_D), whereas free electrons scale linearly as T.",
            "Hold on Vana, is phonon heat capacity linear in T or T cubed at low temperature?",
            "Good check! At very low temperature, lattice phonons follow Debye's T cubed law, while conduction electrons contribute a linear term proportional to T. Putting them together gives C V equals gamma T plus A T cubed.",
            "Lattice phonon heat capacity is linear in T at low temperatures.",
        ),
        (
            "Quantum Mechanics",
            "Hydrogen ground state energy is E_1 = -13.606 eV (negative because the electron is bound).",
            "Vana, check the sign of the hydrogen ground state energy—it should be negative!",
            "Thank you for correcting me! The hydrogen ground state energy is minus 13.606 electron volts. The minus sign is essential because it shows the electron is in a bound state below the ionization threshold.",
            "Hydrogen ground state energy is positive 13.6 eV.",
        ),
        (
            "Statistical Mechanics",
            "In 3D, ideal Bose-Einstein condensation occurs below T_c with N_0/N = 1 - (T/T_c)^(3/2), but uniform 2D ideal Bose gas does not condense at finite T.",
            "Wait Vana, does a uniform 2D ideal Bose gas undergo Bose-Einstein condensation at finite temperature?",
            "Good catch to double-check the dimension! For a non-relativistic ideal Bose gas with E proportional to k squared, condensation requires spatial dimension d greater than two. So a 3D gas condenses below T c, while a uniform 2D ideal Bose gas does not condense at any finite temperature.",
            "Yes, a uniform 2D ideal Bose gas condenses just like in 3D.",
        ),
    ]

    rows: List[dict] = []
    levels = ["student", "degree", "phd", "professor"]
    for i in range(400):
        subj, fact, q, good, bad = templates[i % len(templates)]
        lvl = levels[i % 4]
        think = (
            "<think>\n"
            f"1. Student flagged a potential error in {subj}.\n"
            "2. Verify against the grounded Physics law carefully and acknowledge the correction warmly.\n"
            "3. Re-state the exact physical law and why it matters.\n"
            "</think>\n"
        )
        rows.append(
            {
                "prompt": f"{ROLE_PROMPTS[lvl]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>",
                "answer": think + good,
                "rejected": bad,
                "grounded": True,
                "level": lvl,
                "subject": subj,
                "source": SOURCE_TAG,
            }
        )
    rng.shuffle(rows)
    return rows


def load_jsonl_without_source(path: Path, exclude_source: str) -> List[dict]:
    kept: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") == exclude_source:
                continue
            kept.append(r)
    return kept


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


def main() -> None:
    rng = random.Random(202699)
    num_rows, paras = build_numerical_problems(rng)
    corr_rows = build_mistake_correction_rows(rng)
    combined = num_rows + corr_rows
    rng.shuffle(combined)

    n_val = int(len(combined) * 0.08)
    va_new, tr_new = combined[:n_val], combined[n_val:]

    all_train = load_jsonl_without_source(TRAIN_PATH, SOURCE_TAG) + tr_new
    all_val = load_jsonl_without_source(VAL_PATH, SOURCE_TAG) + va_new
    write_jsonl(TRAIN_PATH, all_train)
    write_jsonl(VAL_PATH, all_val)

    if PRETRAIN_PATH.exists() and paras:
        existing = PRETRAIN_PATH.read_text(encoding="utf-8")
        if PRETRAIN_MARKER in existing:
            existing = existing.split("\n" + PRETRAIN_MARKER, 1)[0]
        PRETRAIN_PATH.write_text(existing.rstrip() + "\n" + PRETRAIN_MARKER + "\n" + "\n".join(paras) + "\n", encoding="utf-8")

    for name, rows in [("train.jsonl", all_train), ("val.jsonl", all_val)]:
        think_ok = sum(1 for r in rows if "<think>" in r["answer"] and "</think>" in r["answer"])
        emoji_cnt = sum(1 for r in rows if EMOJI_RE.search(r["prompt"] + r["answer"]))
        demo_cnt = sum(1 for r in rows if any(t in (r["prompt"] + r["answer"]).lower() for t in DEMO_TOKENS))
        prob_cnt = sum(1 for r in rows if r.get("source") == SOURCE_TAG)
        print(f"  {name}: total={len(rows):,} | problems+corrections={prob_cnt:,} | think={think_ok}/{len(rows)} | emojis={emoji_cnt} | demo={demo_cnt}")

    required = [TRAIN_PATH, VAL_PATH, PRETRAIN_PATH, TOKENIZER_PATH]
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in required:
            zf.write(p, arcname=p.name)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        assert zf.testzip() is None
    print(f"Rebuilt & CRC-verified {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
