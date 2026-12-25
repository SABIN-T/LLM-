"""
Build a high-signal Core Physics Spoken Mastery + Anti-False-Refusal polish pack
and append it to `tools/llm_train/data/vana_self_learn.jsonl` for fast Tier 2
SimPO+NLL polishing on an already-trained `43m_vana_v4_simpo.pt` checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_FILE = Path(__file__).resolve().parent / "data" / "vana_self_learn.jsonl"
TAG_MARKER = "CORE_PHYSICS_POLISH_V1"

LEVELS = ["Student", "Degree", "PhD"]

CORE_QA = [
    # Quantum Mechanics
    (
        "- The ground state energy of hydrogen is -13.6 eV. Energy levels follow E_n = -13.6 / n^2 eV.",
        [
            "Explain hydrogen ground state energy simply.",
            "What is the ground state energy of hydrogen?",
            "Why is the ground state energy of hydrogen negative thirteen point six electron volts?",
        ],
        "The ground state energy of hydrogen is minus thirteen point six electron volts. It is negative because the electron is bound to the proton, meaning you must supply thirteen point six electron volts of energy to free it completely. For higher orbits with principal quantum number n, the energy scales as minus thirteen point six divided by n squared.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Heisenberg uncertainty principle: Delta x times Delta p >= hbar / 2.",
        [
            "What does Heisenberg uncertainty mean?",
            "Explain the Heisenberg uncertainty principle simply.",
            "State Heisenberg uncertainty principle.",
        ],
        "The Heisenberg uncertainty principle says you cannot measure a particle's exact position and exact momentum at the same time. The product of position uncertainty delta x and momentum uncertainty delta p is always at least h bar divided by two. It is not a flaw in our instruments, but a fundamental wave property of nature.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- de Broglie wavelength is lambda = h / p = h / (m * v).",
        [
            "State the de Broglie wavelength relation.",
            "What is de Broglie wavelength?",
            "How does de Broglie wavelength depend on momentum?",
        ],
        "The de Broglie wavelength relation states that lambda equals Planck's constant h divided by momentum p. Since momentum is mass times velocity, heavier or faster particles have shorter wavelengths, while light particles like electrons show clear wave interference.",
        "For aunction wavelength relation relation = h / p = p / p.",
    ),
    (
        "- Time-independent Schrodinger equation: (-hbar^2 / 2m) d^2 psi / dx^2 + V(x) psi = E psi.",
        [
            "What is the Schrodinger equation?",
            "Explain the time-independent Schrodinger equation.",
        ],
        "The time-independent Schrodinger equation balances kinetic energy and potential energy to find a particle's allowed wavefunctions psi and discrete energy levels E. The second derivative term represents kinetic energy, V of x is potential energy, and E is the total energy eigenvalue.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Particle in a 1D infinite potential well of width L has E_n = n^2 h^2 / (8 m L^2).",
        [
            "What are the energy levels of a particle in a 1D box?",
            "How does the energy of a particle in a box depend on box length L?",
        ],
        "For a particle trapped in a one-dimensional infinite well of length L, the energy is quantized as n squared times h squared divided by eight m L squared. If you squeeze the box to half its length, the ground state energy jumps by a factor of four.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Quantum harmonic oscillator has E_n = (n + 1/2) hbar omega.",
        [
            "What is the zero-point energy of a quantum harmonic oscillator?",
            "Give the energy levels of a quantum harmonic oscillator.",
        ],
        "A quantum harmonic oscillator has equally spaced energy levels given by n plus one half, all times h bar omega. Even in the lowest state n equals zero, it keeps a nonzero zero-point energy of one half h bar omega because of the uncertainty principle.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Photoelectric effect: K_max = h * f - phi, where phi is the work function.",
        [
            "Explain the photoelectric effect equation.",
            "What determines the maximum kinetic energy in the photoelectric effect?",
        ],
        "In the photoelectric effect, each incoming photon carries energy h times frequency f. If that exceeds the metal's work function phi, an electron is ejected with maximum kinetic energy equal to h f minus phi. Increasing light intensity increases the number of electrons, not their maximum energy.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Pauli exclusion principle: no two identical fermions can occupy the same quantum state.",
        [
            "What is the Pauli exclusion principle?",
            "Why do electrons fill different atomic shells?",
        ],
        "The Pauli exclusion principle states that no two identical fermions, such as electrons, can occupy the exact same quantum state at the same time. That is why electrons stack into higher energy shells in atoms and why ordinary matter does not collapse.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    # Thermodynamics & Statistical Mechanics
    (
        "- Carnot efficiency is eta = 1 - T_C / T_H in kelvin.",
        [
            "How does Carnot efficiency depend on temperature?",
            "What is the formula for Carnot efficiency?",
        ],
        "Carnot efficiency equals one minus T cold divided by T hot, where both temperatures must be measured in kelvin. To raise efficiency, you either raise the hot reservoir temperature or lower the cold reservoir temperature, and you can never reach one hundred percent unless T cold hits absolute zero.",
        "Carnot efficiency efficiency = 1 - T / T / T.",
    ),
    (
        "- First law of thermodynamics: Delta U = Q - W.",
        [
            "State the first law of thermodynamics.",
            "Explain conservation of energy in thermodynamics.",
        ],
        "The first law of thermodynamics is conservation of energy for thermal systems. The change in internal energy delta U equals the heat added to the system Q minus the work W done by the system.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Second law of thermodynamics: total entropy of an isolated system never decreases, Delta S >= 0.",
        [
            "What is the second law of thermodynamics?",
            "Explain entropy simply.",
        ],
        "The second law of thermodynamics states that the total entropy of an isolated system never decreases. Heat flows spontaneously from hot to cold, and entropy measures the number of microscopic arrangements corresponding to a macroscopic state.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Ideal gas law: P V = n R T = N k_B T. Average translational kinetic energy is (3/2) k_B T.",
        [
            "What is the ideal gas law?",
            "How is temperature related to kinetic energy in an ideal gas?",
        ],
        "The ideal gas law connects pressure, volume, and temperature as P V equals n R T. On a microscopic level, temperature directly measures average translational kinetic energy, which is three halves k Boltzmann times T per molecule.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    # Electromagnetism & Griffiths Electrodynamics
    (
        "- Maxwell's equations: div E = rho / eps0, div B = 0, curl E = -dB/dt, curl B = mu0 J + mu0 eps0 dE/dt.",
        [
            "State Maxwell's four equations.",
            "What do Maxwell's equations tell us physically?",
        ],
        "Maxwell's four equations govern all of electricity, magnetism, and light. Gauss's law links electric field divergence to charge density, magnetic field divergence is always zero so there are no magnetic monopoles, Faraday's law says a changing magnetic field induces a curling electric field, and the Ampere-Maxwell law says currents and changing electric fields create magnetic fields.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Lorentz force: F = q (E + v x B). Magnetic force does no work because it is perpendicular to velocity.",
        [
            "What is the Lorentz force?",
            "Does a magnetic field do work on a moving charge?",
        ],
        "The Lorentz force on a charge q is q times E plus v cross B. Because the magnetic part q v cross B is always perpendicular to the velocity vector, a pure magnetic field never changes a particle's speed or kinetic energy; it only curves its trajectory into a circle or helix.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Cyclotron radius r = m v / (|q| B) and cyclotron frequency omega_c = |q| B / m.",
        [
            "What is the cyclotron radius of a charge in a magnetic field?",
            "How does cyclotron radius change if magnetic field B doubles?",
        ],
        "The cyclotron radius is m v divided by the magnitude of q times B. If you double the magnetic field strength B while keeping speed fixed, the radius shrinks to half, making the circular orbit twice as tight.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Gauss's law: integral E dot dA = Q_enc / epsilon_0.",
        [
            "State Gauss's law in electrostatics.",
            "When is Gauss's law most useful?",
        ],
        "Gauss's law states that the total electric flux through any closed surface equals the enclosed charge divided by epsilon naught. It is most powerful whenever the charge distribution has spherical, cylindrical, or planar symmetry.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Faraday's law of induction: emf = - dPhi_B / dt. Lenz's law gives the minus sign.",
        [
            "Explain Faraday's law and Lenz's law.",
            "Why is there a minus sign in Faraday's law?",
        ],
        "Faraday's law says a changing magnetic flux through a loop induces an electromotive force equal to minus d phi B by d t. The minus sign is Lenz's law: the induced current always flows to oppose the change in flux that created it, conserving energy.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Poynting vector S = (1 / mu_0) (E x B) gives electromagnetic energy flux.",
        [
            "What is the Poynting vector?",
            "How does an electromagnetic wave carry energy?",
        ],
        "The Poynting vector S equals one over mu naught times E cross B. It points in the direction the electromagnetic wave travels and tells you the power flowing per unit area.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    # Classical Mechanics & Analytical Mechanics
    (
        "- Newton's second law: F = dp/dt = m a for constant mass.",
        [
            "State Newton's second law.",
            "What is the most general form of Newton's second law?",
        ],
        "Newton's second law states that net force equals the time rate of change of momentum, F equals d p by d t. When mass is constant, that simplifies to the familiar F equals m a.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Euler-Lagrange equation: d/dt (dL / dq_dot) - dL / dq = 0, where L = T - V.",
        [
            "State the Euler-Lagrange equation.",
            "What is the Lagrangian in classical mechanics?",
        ],
        "The Lagrangian L is kinetic energy T minus potential energy V. By minimizing the action, you get the Euler-Lagrange equation: the time derivative of partial L by partial q dot minus partial L by partial q equals zero, which works cleanly in any coordinate system.",
        "like r *. Itsingin = m * v^2) feplying the Coulomblish unit resistance.",
    ),
    (
        "- Escape velocity from a planet: v_esc = sqrt(2 G M / R).",
        [
            "What is escape velocity?",
            "Does escape velocity depend on the mass of the rocket?",
        ],
        "Escape velocity is the minimum launch speed needed to escape a planet's gravity without further thrust, given by the square root of two G M over R. Remarkably, it does not depend on the mass of the rocket or the launch angle, ignoring air drag.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Simple harmonic motion: d^2 x / dt^2 = -omega^2 x, period T = 2 pi / omega.",
        [
            "What defines simple harmonic motion?",
            "What is the period of a mass on a spring?",
        ],
        "Simple harmonic motion occurs whenever the restoring force is directly proportional to displacement and opposite in direction, giving acceleration equal to minus omega squared times x. For a mass m on a spring of stiffness k, the period is two pi times the square root of m over k.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    # Relativity, Waves, Optics & Nuclear
    (
        "- Special relativity: E^2 = (p c)^2 + (m c^2)^2, time dilation Delta t = gamma Delta t_0.",
        [
            "What is the full energy-momentum relation in special relativity?",
            "Explain time dilation simply.",
        ],
        "In special relativity, total energy squared equals p c squared plus m c squared all squared, which reduces to E equals m c squared at rest and E equals p c for massless photons. Moving clocks also run slower by the Lorentz factor gamma, a real physical effect called time dilation.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Young's double-slit fringe spacing: beta = lambda D / d. Constructive interference when d sin theta = m lambda.",
        [
            "What is the fringe width in Young's double-slit experiment?",
            "What is the condition for bright fringes in double-slit interference?",
        ],
        "In Young's double-slit experiment, bright fringes appear wherever the path difference d sine theta equals an integer multiple of wavelength m lambda. The spacing between adjacent bright fringes is lambda times screen distance D divided by slit separation d.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Snell's law of refraction: n_1 sin theta_1 = n_2 sin theta_2. Total internal reflection when sin theta_c = n_2 / n_1.",
        [
            "State Snell's law.",
            "When does total internal reflection happen?",
        ],
        "Snell's law states that n one sine theta one equals n two sine theta two when light crosses between two media. Total internal reflection happens when light tries to travel from a denser medium to a rarer medium at an angle larger than the critical angle, where sine theta critical equals n two over n one.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    (
        "- Radioactive decay law: N(t) = N_0 e^(-lambda t), half-life T_1/2 = ln(2) / lambda.",
        [
            "How is half-life related to the decay constant?",
            "State the radioactive decay law.",
        ],
        "Radioactive decay follows an exponential law, N of t equals N naught times e to the minus lambda t. The half-life is natural log of two, about zero point six nine three, divided by the decay constant lambda.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
    # Vana Identity & Conversational Mentorship
    (
        "- (none)",
        [
            "What's your name?",
            "Who are you?",
            "Introduce yourself.",
        ],
        "My name is Vana, your personal offline Physics study mentor. Ask me anything from mechanics and electromagnetism to quantum physics, and we will work through it clearly together.",
        "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    ),
]


def main() -> None:
    existing = []
    if OUT_FILE.exists():
        with OUT_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip() and TAG_MARKER not in line:
                    existing.append(line.strip())

    added = []
    for fact, questions, answer, rejected in CORE_QA:
        for level in LEVELS:
            for q in questions:
                prompt = (
                    f"You are Vana, a wise and friendly Physics study mentor. "
                    f"Speak clearly and naturally without markdown. Level: {level}.\n"
                    f"<|facts|>\n{fact}\n<|q|>{q}\n<|a|>"
                )
                full_ans = (
                    f"<think>1. Identify the core physics principle asked. "
                    f"2. Use the exact relation from facts and explain it clearly in spoken English.</think>\n{answer}"
                )
                row = {
                    "prompt": prompt,
                    "answer": full_ans,
                    "rejected": rejected,
                    "source": TAG_MARKER,
                }
                added.append(json.dumps(row, ensure_ascii=False))

    # Also add fact-free ("- (none)") versions of the same core physics questions so Vana answers
    # foundational physics cleanly even without uploaded notes!
    for fact, questions, answer, rejected in CORE_QA:
        if fact == "- (none)":
            continue
        for q in questions[:2]:
            prompt = (
                "You are Vana, a wise and friendly Physics study mentor. "
                "Speak clearly and naturally without markdown. Level: Degree.\n"
                f"<|facts|>\n- (none)\n<|q|>{q}\n<|a|>"
            )
            full_ans = (
                "<think>1. Recall the fundamental physics principle directly. "
                "2. State the formula and physical intuition cleanly in spoken English.</think>\n" + answer
            )
            row = {
                "prompt": prompt,
                "answer": full_ans,
                "rejected": rejected,
                "source": TAG_MARKER,
            }
            added.append(json.dumps(row, ensure_ascii=False))

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for line in existing + added:
            f.write(line + "\n")

    print(f"Kept {len(existing):,} existing rows + added {len(added):,} Core Physics Polish rows -> total {len(existing)+len(added):,} rows in {OUT_FILE}")


if __name__ == "__main__":
    main()
