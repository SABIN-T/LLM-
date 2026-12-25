"""
4-Syllabus Master Physics Equations & Gap-Closure Builder for Vana:
  [TICK 1] Kerala SCERT Syllabus (Classes 1 - 12)
  [TICK 2] IIT Syllabus (JEE Advanced / IIT JAM / B.Tech Physics)
  [TICK 3] University of Calicut Syllabus (B.Sc. FYUGP & M.Sc. Physics)
  [TICK 4] MIT OpenCourseWare Physics (8.01, 8.02, 8.03, 8.04-8.06, 8.044/8.333, 8.07/8.962)

Every single row is:
  - 100% spoken Physics Teacher style (Phi / LIMA / LearnLM)
  - Multi-phrased (formal equation wording + intuitive student wording)
  - Verified against DataTrove (Gopher Quality + Rep) + NeMo Curator (Numbers/URL/Symbol)
  - Tagged CORE_PHYSICS_POLISH_V1 so Tier 2 Polish absorbs every equation cleanly
  - Merged into vana_self_learn.jsonl, train.jsonl, val.jsonl, pretrain_physics.txt, and colab_physics_data.zip
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
from clean_and_enrich_vana_data import LEVEL_PREFIXES
from vana_curator_filters import gopher_repetition_check, nemo_curator_heuristic_check

TAG = "CORE_PHYSICS_POLISH_V1"
SYL_MARKER = "SYLLABUS4_EQ_V1"

# (syllabus, level, fact, [questions], spoken_teacher_answer)
SYLLABUS_EQUATIONS: List[Tuple[str, str, str, List[str], str]] = [
    # ==================== TICK 1: KERALA 1-12 SCERT ====================
    ("Kerala_1_12", "Student",
     "Poiseuille's law for laminar viscous flow in a pipe: volume flow rate Q = (pi * Delta P * r^4) / (8 * eta * L).",
     ["State Poiseuille's formula for fluid flow in a narrow tube.", "How does doubling the radius of a blood vessel affect flow rate?"],
     "Poiseuille's law says the volume flow rate Q through a narrow cylindrical pipe equals pi times pressure difference delta P times radius to the fourth power, divided by eight times viscosity eta times length L. Because flow depends on the fourth power of radius, doubling a pipe's radius multiplies the flow rate by sixteen!"),
    ("Kerala_1_12", "Student",
     "Heat transfer modes: Conduction (solids, no particle migration), Convection (fluids, bulk motion), Radiation (electromagnetic waves, needs no medium).",
     ["Compare conduction, convection, and radiation with everyday examples.", "How does heat from the Sun reach Earth through empty space?"],
     "Heat travels in three ways. Conduction passes vibrations atom-to-atom through a solid metal spoon without the metal moving. Convection carries heat by moving currents of warm air or water rising and cool fluid sinking. Radiation travels as infrared electromagnetic waves straight through the vacuum of space—that is how sunlight warms Earth."),
    ("Kerala_1_12", "Student",
     "Specific heat capacity: Q = m * c * Delta T. Latent heat of phase change: Q = m * L (temperature stays constant during melting or boiling).",
     ["What is the difference between specific heat and latent heat?", "Why does temperature stay constant while ice is melting?"],
     "Specific heat Q equals m c delta T measures the heat needed to raise temperature without changing state. Latent heat Q equals m L is the hidden heat absorbed or released during a phase change like melting or boiling—during melting, all incoming energy breaks molecular bonds rather than raising kinetic energy, so temperature stays completely steady at zero degrees Celsius."),

    # ==================== TICK 2: IIT SYLLABUS (JEE ADV / JAM / B.TECH) ====================
    ("IIT_Syllabus", "Degree",
     "Fourier's law of heat conduction: H = dQ/dt = -k * A * (dT/dx). Thermal resistance R_th = L / (k * A).",
     ["State Fourier's law of heat conduction and thermal resistance.", "How do thermal resistances combine in series and parallel?"],
     "Fourier's law states that the rate of heat flow through a slab equals thermal conductivity k times cross-sectional area A times the temperature gradient d T by d x, with a minus sign because heat flows from hot to cold. Just like electrical resistors, thermal resistance equals L divided by k A, adding directly in series and by reciprocals in parallel."),
    ("IIT_Syllabus", "Degree",
     "Stefan-Boltzmann law: radiated power P = emissivity * sigma * A * T^4. Wien's displacement law: lambda_max * T = b = 2.898e-3 m K.",
     ["State the Stefan-Boltzmann law and Wien's displacement law.", "If a star's surface temperature doubles, what happens to its radiated power and peak color?"],
     "The Stefan-Boltzmann law says a hot object radiates power proportional to the fourth power of absolute temperature: emissivity times sigma times area times T to the fourth. Wien's displacement law says peak wavelength times temperature is a constant, about two point nine millimeters kelvin. So doubling a star's temperature makes it sixteen times brighter and shifts its peak light to half the wavelength—much bluer!"),
    ("IIT_Syllabus", "Degree",
     "Newton's law of cooling: dT/dt = -k * (T - T_env) for small temperature differences.",
     ["State Newton's law of cooling.", "Why does a hot cup of coffee cool faster at 80 degrees than at 40 degrees?"],
     "Newton's law of cooling states that the rate at which a warm body cools is directly proportional to the temperature difference between the body and its surroundings, d T by d t equals minus k times T minus T environment. At eighty degrees the gap to room temperature is huge, so heat leaves rapidly; as it nears room temperature, cooling slows down exponentially."),
    ("IIT_Syllabus", "Degree",
     "Kepler's three laws: (1) Elliptical orbits with Sun at one focus; (2) Equal areas in equal times (angular momentum conservation); (3) T^2 proportional to a^3.",
     ["State Kepler's three laws of planetary motion.", "Which conservation law explains Kepler's second law of equal areas?"],
     "Kepler's first law says planets move in ellipses with the Sun at one focus. The second law says a planet sweeps out equal areas in equal times—which is a direct consequence of conservation of angular momentum under central gravity, so planets move faster near the Sun. The third law says orbital period squared is proportional to semi-major axis cubed."),
    ("IIT_Syllabus", "Degree",
     "Variation of gravity g: at altitude h << R, g(h) = g * (1 - 2h/R); at depth d, g(d) = g * (1 - d/R). Orbital speed v_o = sqrt(G M / r), escape speed v_e = sqrt(2) * v_o.",
     ["How does acceleration due to gravity change with height and depth?", "What is the relation between orbital velocity and escape velocity?"],
     "Above Earth's surface at small height h, gravity drops as g times one minus two h over R. Below the surface at depth d, gravity drops linearly as g times one minus d over R, reaching zero at Earth's center. For a satellite in low circular orbit, escape speed is always the square root of two times orbital speed, meaning a forty-one percent speed boost lets it escape gravity forever."),
    ("IIT_Syllabus", "Degree",
     "Tsiolkovsky rocket equation: v = v_0 + u * ln(m_0 / m). Rocket thrust F = u * |dm/dt|. Reduced mass mu = m1 m2 / (m1 + m2).",
     ["State the Tsiolkovsky rocket equation and rocket thrust formula.", "What is reduced mass in a two-body physics problem?"],
     "By conservation of momentum for variable mass, rocket thrust equals exhaust speed u times the rate of mass ejection d m by d t, leading to the Tsiolkovsky rocket equation: final speed equals initial speed plus exhaust speed u times the natural log of initial mass over final mass. For two orbiting or vibrating bodies, reduced mass equals product m one m two divided by sum m one plus m two, turning a two-body problem into an easy one-body problem."),
    ("IIT_Syllabus", "Degree",
     "Moment of inertia theorems: Parallel axis I = I_cm + M d^2. Perpendicular axis (planar lamina) I_z = I_x + I_y. Rolling without slipping: v_cm = omega * R.",
     ["State the parallel axis theorem and perpendicular axis theorem.", "What is the condition for pure rolling without slipping?"],
     "The parallel axis theorem says the moment of inertia about any axis parallel to a center-of-mass axis equals I center-of-mass plus M d squared. The perpendicular axis theorem applies to flat two-dimensional objects and says I z equals I x plus I y. Pure rolling without slipping happens when the contact point is momentarily at rest, giving center-of-mass speed v equal to angular speed omega times radius R."),
    ("IIT_Syllabus", "Degree",
     "Series LCR AC circuit: Impedance Z = sqrt(R^2 + (X_L - X_C)^2). Resonance at omega_0 = 1 / sqrt(L C). Power factor cos(phi) = R / Z. Quality factor Q = omega_0 L / R.",
     ["What happens at resonance in a series LCR circuit?", "Define power factor and quality factor in an AC circuit."],
     "In a series LCR circuit, resonance occurs when inductive reactance omega L equals capacitive reactance one over omega C, at resonant frequency one over the square root of L C. At resonance, impedance drops to its minimum value R, current peaks, and power factor cosine phi equals one. The quality factor Q equals omega naught L over R and measures how sharply the circuit tunes to one frequency."),
    ("IIT_Syllabus", "Degree",
     "Brewster's law: tan(theta_B) = n (reflected light completely polarized). Malus's law: I = I_0 cos^2(theta). Rayleigh resolution: theta_min = 1.22 lambda / D.",
     ["State Brewster's law and Malus's law in wave optics.", "What is Rayleigh's criterion for the resolving power of a telescope?"],
     "Brewster's law says when unpolarized light hits glass at the Brewster angle whose tangent equals refractive index n, the reflected ray is completely plane-polarized and perpendicular to the refracted ray. Malus's law says transmitted intensity through an analyzer equals I naught cosine squared theta. Rayleigh's criterion gives the smallest angle a circular telescope of diameter D can resolve as one point two two lambda divided by D."),
    ("IIT_Syllabus", "Degree",
     "Compton scattering shift: Delta lambda = (h / m_e c) * (1 - cos theta). Moseley's law for characteristic X-rays: sqrt(f) = a * (Z - b).",
     ["State the Compton wavelength shift equation and what it proves.", "What is Moseley's law for X-ray spectra?"],
     "In the Compton effect, an X-ray photon bounces off a free electron and loses energy, increasing its wavelength by h over m e c times one minus cosine theta—proving directly that light carries particle-like momentum. Moseley's law showed that the square root of characteristic X-ray frequency is linear in atomic number Z minus a screening constant, proving atomic number—not atomic weight—orders the periodic table."),

    # ==================== TICK 3: UNIVERSITY OF CALICUT (B.Sc. & M.Sc.) ====================
    ("Calicut_Univ", "Degree",
     "Ideal Op-Amp golden rules: zero input current and virtual short (V+ = V-). Inverting gain A_v = -R_f / R_1; Non-inverting gain A_v = 1 + R_f / R_1. Barkhausen criterion for oscillation: |A beta| = 1 and phase shift 0 or 360 deg.",
     ["Give the voltage gain formulas for an inverting and non-inverting Op-Amp.", "State the Barkhausen criterion for sustained electronic oscillations."],
     "Using negative feedback, an ideal operational amplifier keeps its two input pins at the same voltage—a virtual short—while drawing zero input current. That gives an inverting amplifier gain of minus R feedback over R one, and a non-inverting gain of one plus R feedback over R one. For an electronic oscillator to sustain clean waves, the Barkhausen criterion requires loop gain A beta equal to one and total phase shift of zero or three hundred sixty degrees."),
    ("Calicut_Univ", "PhD",
     "Hamilton's equations: q_dot = dH/dp, p_dot = -dH/dq. Poisson bracket: {A, B} = sum (dA/dq dB/dp - dA/dp dB/dq). Time evolution: dA/dt = {A, H} + dA/dt_explicit. Coriolis force: F_cor = -2 m (omega x v').",
     ["State Hamilton's canonical equations and Poisson brackets.", "What is the Coriolis force in a rotating frame of reference?"],
     "Hamilton's equations replace second-order Lagrange equations with symmetric first-order equations: q dot equals partial H by partial p, and p dot equals minus partial H by partial q. Any observable A evolves in time via its Poisson bracket with the Hamiltonian, which maps straight into the quantum commutator divided by i h bar! In a rotating frame like Earth, moving objects feel the Coriolis force minus two m times omega cross v, deflecting cyclones counterclockwise in the Northern Hemisphere."),
    ("Calicut_Univ", "PhD",
     "Larmor formula for power radiated by a non-relativistic accelerating charge: P = (q^2 a^2) / (6 pi eps0 c^3). Skin depth in a good conductor: delta = sqrt(2 / (omega mu sigma)).",
     ["State the Larmor formula for electromagnetic radiation.", "What is skin depth in a conductor carrying high-frequency AC?"],
     "The Larmor formula proves that any accelerating electric charge radiates electromagnetic power proportional to charge squared times acceleration squared, divided by six pi epsilon naught c cubed—which is why classical orbiting electrons would spiral into the nucleus without quantum mechanics. Skin depth is how far high-frequency electromagnetic waves penetrate a conductor, equal to the square root of two over omega mu sigma, forcing radio-frequency currents to flow right near the wire's surface."),
    ("Calicut_Univ", "PhD",
     "Spectroscopy: Normal Zeeman effect splits spectral lines in a magnetic field by Delta E = mu_B B m_l. Raman scattering shifts photon frequency by vibrational/rotational modes (Stokes & anti-Stokes). NMR resonance: omega = gamma B_0.",
     ["Explain the Zeeman effect and Raman scattering in atomic and molecular spectroscopy.", "What is the basic resonance condition in NMR spectroscopy?"],
     "The Zeeman effect splits atomic spectral lines when placed in an external magnetic field because magnetic dipoles align at quantized angles, shifting energy by the Bohr magneton times B times m l. Raman scattering happens when light scatters inelastically off molecules, losing energy to create a red-shifted Stokes line or gaining vibrational energy to create a blue-shifted anti-Stokes line. In NMR, nuclear spins absorb radio waves when the wave frequency matches the Larmor frequency, gamma times magnetic field B naught."),
    ("Calicut_Univ", "PhD",
     "Weizsacker semi-empirical mass formula (Liquid Drop Model): B(A, Z) = a_v A - a_s A^(2/3) - a_c Z(Z-1)/A^(1/3) - a_a (A - 2Z)^2 / A +- delta. Nuclear magic numbers: 2, 8, 20, 28, 50, 82, 126.",
     ["Explain the five terms of the semi-empirical mass formula in nuclear physics.", "What are nuclear magic numbers in the nuclear shell model?"],
     "The liquid drop semi-empirical mass formula predicts nuclear binding energy using five physical terms: a positive volume term proportional to A, a negative surface tension correction for surface nucleons, a negative Coulomb repulsion between protons, an asymmetry penalty when neutrons and protons are unequal, and a pairing term favoring even-even nuclei. Extra-stable nuclei with closed shells occur at the nuclear magic numbers: two, eight, twenty, twenty-eight, fifty, eighty-two, and one hundred twenty-six."),

    # ==================== TICK 4: MIT PHYSICS (8.01 - 8.962) ====================
    ("MIT_Physics", "PhD",
     "MIT 8.03 Waves & Dispersion: Phase velocity v_p = omega / k; Group velocity v_g = d omega / d k (speed of wave packet energy & information). Non-dispersive when omega = v k.",
     ["What is the difference between phase velocity and group velocity?", "Why can phase velocity exceed the speed of light without violating relativity?"],
     "Phase velocity omega divided by k is the speed of an individual wave crest, whereas group velocity d omega by d k is the speed of the overall wave packet envelope that actually carries energy and information. In a waveguide or plasma, phase velocity can exceed c because no signal travels with a pure infinite sine crest—while the group velocity that carries real information stays strictly at or below the speed of light."),
    ("MIT_Physics", "PhD",
     "MIT 8.05/8.06 Quantum: Time-independent 1st-order perturbation E_n^(1) = <n|H'|n>. Variational principle: <psi|H|psi> >= E_0. Fermi's Golden Rule: transition rate Gamma = (2 pi / hbar) |<f|H'|i>|^2 rho(E_f).",
     ["State Fermi's Golden Rule and the variational principle in quantum mechanics.", "How does first-order perturbation theory estimate an energy shift?"],
     "In first-order perturbation theory, a small extra potential H prime shifts an energy level simply by its expectation value in the unperturbed state, bra n H prime ket n. The variational principle guarantees that any normalized trial wavefunction gives an energy expectation value greater than or equal to the true ground-state energy. Fermi's Golden Rule gives the quantum transition rate between states as two pi over h bar times the squared matrix element times the final density of states."),
    ("MIT_Physics", "PhD",
     "MIT 8.044/8.333 Stat Mech: All 4 Maxwell thermodynamic relations derive from exact differentials of U, H, F, G. Clausius-Clapeyron equation for phase boundary slope: dP/dT = L / (T * Delta V).",
     ["What are Maxwell's thermodynamic relations and the Clausius-Clapeyron equation?", "Why does water's melting point decrease under higher pressure according to Clausius-Clapeyron?"],
     "Maxwell's four thermodynamic relations link hard-to-measure entropy derivatives directly to easy-to-measure pressure, volume, and temperature derivatives, coming from mixed second partial derivatives of internal energy U, enthalpy H, Helmholtz F, and Gibbs G. The Clausius-Clapeyron equation gives the slope of any phase-transition boundary as latent heat L divided by T times volume change delta V. Because ice expands on freezing, delta V is negative—so squeezing ice lowers its melting point!"),
    ("MIT_Physics", "PhD",
     "MIT 8.07/8.962 Relativistic QM & GR: Klein-Gordon equation (spin-0): (box + (mc/hbar)^2) phi = 0. Dirac equation (spin-1/2): (i hbar gamma^mu d_mu - m c) psi = 0 (predicts antimatter & spin). Einstein Field Equations: G_{mu nu} + Lambda g_{mu nu} = (8 pi G / c^4) T_{mu nu}.",
     ["Compare the Klein-Gordon equation and the Dirac equation.", "What do Einstein's Field Equations say physically in General Relativity?"],
     "The Klein-Gordon equation describes relativistic spin-zero bosons, while the first-order Dirac equation describes relativistic spin-half fermions like electrons—automatically predicting electron spin, magnetic moment, and antimatter positrons! In General Relativity, Einstein's Field Equations equate spacetime curvature—the Einstein tensor G mu nu plus cosmological constant—to eight pi G over c to the fourth times the stress-energy tensor. As John Wheeler summarized it: spacetime tells matter how to move, and matter tells spacetime how to curve."),
]


def main() -> None:
    new_rows = []
    new_pre = []
    for syl, base_lv, fact, questions, answer in SYLLABUS_EQUATIONS:
        ok_n, r_n = nemo_curator_heuristic_check(answer)
        ok_r, r_r = gopher_repetition_check(answer)
        assert ok_n and ok_r, f"Quality filter failed on {syl}/{questions[0]}: {r_n}, {r_r}"

        alt_lv = "Degree" if base_lv == "Student" else ("PhD" if base_lv == "Degree" else "Degree")
        for lv in [base_lv, alt_lv]:
            for q in questions:
                prompt = f"{LEVEL_PREFIXES[lv]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>"
                full_ans = (
                    "<think>1. Identify the exact physics equation and syllabus concept asked. "
                    "2. State the formula clearly in spoken English with strong physical intuition.</think>\n"
                    + answer
                )
                new_rows.append({
                    "prompt": prompt,
                    "answer": full_ans,
                    "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
                    "source": f"{TAG}_{SYL_MARKER}_{syl}",
                })
        # Also add fact-free ("- (none)") version for direct recall without notes
        prompt0 = f"{LEVEL_PREFIXES[base_lv]}\n<|facts|>\n- (none)\n<|q|>{questions[0]}\n<|a|>"
        full_ans0 = (
            "<think>1. Recall the fundamental physics equation directly. "
            "2. Explain the equation and physical intuition cleanly like a warm physics teacher.</think>\n"
            + answer
        )
        new_rows.append({
            "prompt": prompt0,
            "answer": full_ans0,
            "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
            "source": f"{TAG}_{SYL_MARKER}_{syl}",
        })
        new_pre.append(f"{fact} {answer}")

    # 1. Update vana_self_learn.jsonl (idempotent replace of SYL_MARKER)
    sl_p = DATA_DIR / "vana_self_learn.jsonl"
    ex_sl = [l.strip() for l in sl_p.open(encoding="utf-8") if l.strip() and SYL_MARKER not in l] if sl_p.exists() else []
    for r in new_rows:
        ex_sl.append(json.dumps(r, ensure_ascii=False))
    sl_p.write_text("\n".join(ex_sl) + "\n", encoding="utf-8")

    # 2. Merge into train.jsonl, val.jsonl, pretrain_physics.txt
    tr_p = DATA_DIR / "train.jsonl"
    va_p = DATA_DIR / "val.jsonl"
    pre_p = DATA_DIR / "pretrain_physics.txt"

    ex_tr = [l.strip() for l in tr_p.open(encoding="utf-8") if l.strip() and SYL_MARKER not in l]
    ex_va = [l.strip() for l in va_p.open(encoding="utf-8") if l.strip() and SYL_MARKER not in l]
    rng = random.Random(2028)
    shuf = list(new_rows)
    rng.shuffle(shuf)
    add_tr = add_va = 0
    for r in shuf:
        s = json.dumps(r, ensure_ascii=False)
        if rng.random() < 0.05:
            ex_va.append(s)
            add_va += 1
        else:
            ex_tr.append(s)
            add_tr += 1
    tr_p.write_text("\n".join(ex_tr) + "\n", encoding="utf-8")
    va_p.write_text("\n".join(ex_va) + "\n", encoding="utf-8")

    ex_pre = [l.strip() for l in pre_p.open(encoding="utf-8") if l.strip()]
    seen_pre = {hashlib.md5(l[:140].lower().encode("utf-8", errors="ignore")).hexdigest() for l in ex_pre}
    add_pre = 0
    for pl in new_pre:
        h = hashlib.md5(pl[:140].lower().encode("utf-8", errors="ignore")).hexdigest()
        if h not in seen_pre:
            seen_pre.add(h)
            ex_pre.append(pl)
            add_pre += 1
    pre_p.write_text("\n".join(ex_pre) + "\n", encoding="utf-8")

    # 3. Rebuild colab_physics_data.zip (CRC verified)
    zip_out = DATA_DIR / "colab_physics_data.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in ["train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"]:
            zf.write(DATA_DIR / fn, arcname=fn)
    with zipfile.ZipFile(zip_out, "r") as zf:
        assert zf.testzip() is None

    print(f"ALL 4 SYLLABI TICKED! Added {len(new_rows)} Master Equation rows (DataTrove + NeMo verified 0 flags):")
    print(f"  vana_self_learn.jsonl : {len(ex_sl):,} rows")
    print(f"  train.jsonl           : {len(ex_tr):,} rows (+{add_tr})")
    print(f"  val.jsonl             : {len(ex_va):,} rows (+{add_va})")
    print(f"  pretrain_physics.txt  : {len(ex_pre):,} lines (+{add_pre})")
    print(f"  colab_physics_data.zip: {zip_out.stat().st_size / (1024*1024):.2f} MB (CRC OK)")


if __name__ == "__main__":
    main()
