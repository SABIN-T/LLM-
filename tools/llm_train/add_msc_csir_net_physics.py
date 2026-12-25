"""
M.Sc. / CSIR-NET / GATE / JEST / TIFR Advanced Theoretical Physics Mastery Pack:
  1. Solid-State Band Theory (Bloch's Theorem, Brillouin Zones, Effective Mass, Phonons, Hall Effect, BCS Superconductivity)
  2. Statistical Mechanics & Partition Functions (Ensembles, Gibbs Paradox, Fermi-Dirac, Bose-Einstein Condensation, Ising Model)
  3. Mathematical Physics & Special Functions (Legendre, Bessel, Hermite/Laguerre, Green's Functions, Residues, Fourier/Laplace, Group Theory)

Appends directly to:
  - data/vana_self_learn.jsonl (tagged CORE_PHYSICS_POLISH_V1 for Tier 2 Polish!)
  - data/train.jsonl, data/val.jsonl, data/pretrain_physics.txt
  - rebuilds data/colab_physics_data.zip (CRC verified)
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
sys.path.insert(0, str(ROOT))
from clean_and_enrich_vana_data import LEVEL_PREFIXES

TAG = "CORE_PHYSICS_POLISH_V1"
MSC_MARKER = "MSC_CSIR_NET_V1"

# Each entry: (level, fact, [questions], spoken_answer)
MSC_QA: List[Tuple[str, str, List[str], str]] = [
    # ==================== 1. SOLID-STATE BAND THEORY & CONDENSED MATTER ====================
    ("PhD",
     "Bloch's theorem: Electron eigenfunctions in a periodic crystal potential V(r + R) = V(r) take the form psi_{nk}(r) = exp(i k dot r) u_{nk}(r), where u_{nk}(r + R) = u_{nk}(r).",
     ["State and explain Bloch's theorem in solid-state physics.", "Why can electrons move through a perfect crystal lattice without scattering?"],
     "Bloch's theorem states that an electron wavefunction in a periodic crystal potential is a plane wave e to the i k dot r modulated by a function u sub n k that has the same periodicity as the lattice. Physically, this means an electron moves through a perfectly periodic crystal without scattering at all; electrical resistance comes only from impurities, defects, and thermal lattice vibrations called phonons."),
    ("PhD",
     "Brillouin zones: The first Brillouin zone is the Wigner-Seitz primitive cell of the reciprocal lattice. Bragg reflection at zone boundaries (k = +- pi/a in 1D) opens forbidden energy band gaps.",
     ["What is the first Brillouin zone and why do energy band gaps open at its boundaries?", "Explain Brillouin zones in solid-state band theory."],
     "The first Brillouin zone is the Wigner-Seitz cell built in reciprocal k-space, containing every unique crystal momentum state. Right at the zone boundary—such as k equals plus or minus pi over a in one dimension—electron waves satisfy the Bragg diffraction condition and form two standing waves: one piles charge on the positive ions and lowers energy, while the other puts charge between ions and raises energy, opening a forbidden energy band gap."),
    ("PhD",
     "Reciprocal lattice vectors G satisfy exp(i G dot R) = 1. Laue diffraction condition: k' - k = G, equivalent to Bragg's law 2 d sin(theta) = n lambda.",
     ["What is the reciprocal lattice and how is the Laue condition related to Bragg's law?", "Explain reciprocal lattice vectors in X-ray diffraction."],
     "The reciprocal lattice is the Fourier transform of the real-space crystal lattice, defined so that e to the i G dot R equals one for every lattice translation R. X-rays diffract constructively whenever the change in wavevector equals a reciprocal lattice vector G, which is the Laue condition and is mathematically identical to Bragg's law, two d sine theta equals n lambda."),
    ("PhD",
     "Effective mass of an electron in a band: 1/m* = (1/hbar^2) d^2E / dk^2. Near the top of a band, curvature is negative, so m* < 0 and empty states behave as positively charged holes.",
     ["Define effective mass in a crystal band and explain how holes arise.", "Why can an electron have negative effective mass near the top of a band?"],
     "Effective mass m star is inversely proportional to the curvature of the energy dispersion curve, one over m star equals one over h bar squared times the second derivative of E with respect to k. Near the top of a valence band, the curve bends downward so the curvature and effective mass become negative; an empty state there accelerates like a positively charged particle with positive mass, which we call a hole."),
    ("PhD",
     "Debye model of lattice specific heat: phonons follow Bose-Einstein statistics with cutoff frequency omega_D. At low T, C_V scales as T^3 (Debye T-cubed law); at high T, C_V approaches Dulong-Petit limit 3 N k_B.",
     ["Compare the Einstein and Debye models of specific heat in solids.", "What is the Debye T-cubed law for solids at low temperature?"],
     "The Einstein model treats every atom as an independent oscillator of one frequency, which drops too fast exponentially at very low temperatures. The Debye model treats coupled atomic vibrations as collective acoustic sound waves—phonons—up to a cutoff Debye frequency, accurately predicting that specific heat scales as T cubed at low temperature and reaches the classical Dulong-Petit limit three N k Boltzmann at high temperature."),
    ("PhD",
     "Hall effect: transverse electric field balances Lorentz force, giving Hall coefficient R_H = -1/(n e) for electrons or +1/(p e) for holes.",
     ["What does the Hall effect measure in a metal or semiconductor?", "How does the sign of the Hall coefficient distinguish n-type from p-type semiconductors?"],
     "When a magnetic field is applied perpendicular to a current-carrying strip, the Lorentz force deflects charge carriers to one side, creating a measurable transverse Hall voltage. The sign of the Hall coefficient immediately tells you whether the majority carriers are negative electrons or positive holes, and its magnitude gives the exact carrier concentration n."),
    ("PhD",
     "BCS theory of superconductivity: electron-phonon attraction binds opposite-spin, opposite-momentum electrons into Cooper pairs (bosons), opening an energy gap 2 Delta(0) = 3.53 k_B T_c. Meissner effect expels magnetic flux (perfect diamagnetism).",
     ["Explain BCS theory of superconductivity and Cooper pairs.", "What is the Meissner effect and how do Type-I and Type-II superconductors differ?"],
     "In BCS theory, an electron moving through a lattice slightly pulls positive ions inward, creating a phonon vibration that attracts a second electron of opposite momentum and opposite spin into a bound Cooper pair. Cooper pairs condense into a single macroscopic quantum state with an energy gap of about three point five three k Boltzmann T c, allowing zero-resistance current. By the Meissner effect, superconductors actively expel magnetic fields; Type-I expels flux completely until one critical field, while Type-II allows quantized magnetic flux vortices between lower and upper critical fields."),

    # ==================== 2. STATISTICAL MECHANICS & PARTITION FUNCTIONS ====================
    ("PhD",
     "Statistical ensembles: Microcanonical (N, V, E: S = k_B ln Omega), Canonical (N, V, T: Z = sum exp(-beta E_i), F = -k_B T ln Z), Grand Canonical (mu, V, T: Grand Z = sum exp(-beta (E_i - mu N_i)), Phi_G = -P V = -k_B T ln Grand Z).",
     ["Compare the microcanonical, canonical, and grand canonical ensembles in statistical mechanics.", "How do you get average energy and Helmholtz free energy from the canonical partition function Z?"],
     "The microcanonical ensemble describes an isolated system with fixed N, V, and E where entropy is k Boltzmann log Omega. The canonical ensemble exchanges heat with a reservoir at temperature T; its partition function Z is the sum of e to the minus beta E i, giving Helmholtz free energy F equals minus k Boltzmann T log Z and average energy minus d log Z by d beta. The grand canonical ensemble exchanges both heat and particles at chemical potential mu, with grand potential equal to minus P V."),
    ("PhD",
     "Gibbs paradox: classical ideal gas entropy appears non-extensive unless you divide phase space by N! for indistinguishable particles, yielding the Sackur-Tetrode equation.",
     ["What is the Gibbs paradox and how is it resolved?", "Why must we divide the classical partition function by N factorial?"],
     "The Gibbs paradox arises when classical statistics predicts an increase in entropy upon removing a partition between two chambers of the exact same gas at equal temperature and pressure. Dividing the partition function by N factorial—which comes naturally from quantum indistinguishability of identical particles—fixes the paradox and makes entropy properly extensive, yielding the Sackur-Tetrode equation."),
    ("PhD",
     "Quantum distributions: n(E) = 1 / (exp(beta(E - mu)) + 1) for Fermi-Dirac (fermions, spin half-integer), and 1 / (exp(beta(E - mu)) - 1) for Bose-Einstein (bosons, spin integer). Classical Maxwell-Boltzmann limit holds when n * lambda_T^3 << 1.",
     ["Compare Maxwell-Boltzmann, Fermi-Dirac, and Bose-Einstein distribution functions.", "When does a quantum gas behave like a classical Maxwell-Boltzmann gas?"],
     "Fermi-Dirac statistics applies to half-integer spin fermions obeying the Pauli exclusion principle, with a plus one in the denominator capping occupation at one per state. Bose-Einstein statistics applies to integer-spin bosons with a minus one in the denominator, allowing unlimited bosons to crowd into the same state. Both reduce to classical Maxwell-Boltzmann statistics at high temperature and low density, when the thermal de Broglie wavelength is much smaller than the spacing between particles."),
    ("PhD",
     "Fermi gas at T = 0: electrons fill states up to Fermi energy E_F = (hbar^2 / 2m) (3 pi^2 n)^(2/3). Average energy is (3/5) E_F; electronic heat capacity is linear in T: C_V = (pi^2 / 2) N k_B (T / T_F).",
     ["What is Fermi energy and why is the electronic heat capacity of a metal linear in temperature?", "Explain Fermi degeneracy pressure."],
     "At absolute zero, electrons cannot all drop to zero energy because of the Pauli exclusion principle, so they stack up to the Fermi energy E F, which scales as electron density to the two-thirds power. Even at room temperature, only the tiny fraction T over T Fermi of electrons near the Fermi surface can absorb thermal energy, making the electronic specific heat linear in T. The zero-point motion of stacked fermions creates huge Fermi degeneracy pressure that keeps metals rigid and supports white dwarf stars."),
    ("PhD",
     "Bose-Einstein Condensation (BEC): Below critical temperature T_c = (2 pi hbar^2 / (m k_B)) (n / 2.612)^(2/3), chemical potential hits zero and a macroscopic fraction N_0 / N = 1 - (T / T_c)^(3/2) condenses into the ground state.",
     ["Explain Bose-Einstein condensation and its critical temperature.", "What happens to the ground state fraction below the BEC critical temperature T_c?"],
     "When a gas of non-interacting bosons is cooled below its critical temperature T c, its thermal de Broglie wavelength overlaps neighboring atoms and the chemical potential reaches zero. Excited states can no longer hold all the particles, so a macroscopic fraction—equal to one minus T over T c to the three-halves power—collapses coherently into the single lowest quantum ground state, forming a Bose-Einstein condensate."),
    ("PhD",
     "Ising model of ferromagnetism: H = -J sum <i,j> s_i s_j - h sum s_i. In 1D, there is NO phase transition at any T > 0 (Peierls argument). In 2D (Onsager exact solution), a second-order phase transition occurs at k_B T_c / J = 2 / ln(1 + sqrt(2)) ≈ 2.269.",
     ["Why does the 1D Ising model have no phase transition at nonzero temperature, whereas the 2D Ising model does?", "Explain spontaneous symmetry breaking in the Ising model."],
     "In the one-dimensional Ising model, flipping a whole chain of spins creates only one domain wall costing fixed energy two J, while entropy grows as log N—so at any temperature above absolute zero, thermal fluctuations destroy long-range order. In two dimensions, a domain boundary grows with perimeter, beating entropy below Onsager's critical temperature of about two point two six nine J over k Boltzmann, where spins spontaneously align and break up-down symmetry."),

    # ==================== 3. MATHEMATICAL PHYSICS & SPECIAL FUNCTIONS ====================
    ("PhD",
     "Legendre polynomials P_l(x) solve (1 - x^2) y'' - 2 x y' + l(l+1) y = 0. Orthogonality: integral_{-1}^1 P_l(x) P_m(x) dx = 2/(2l+1) delta_{lm}. Generating function: 1 / sqrt(1 - 2 x t + t^2) = sum P_l(x) t^l.",
     ["What are Legendre polynomials and where do they appear in physics?", "State the orthogonality relation and generating function of Legendre polynomials."],
     "Legendre polynomials P sub l of x are the angular solutions of Laplace's equation in spherical coordinates with azimuthal symmetry, appearing directly in electrostatic multipole expansions and quantum angular momentum via spherical harmonics. They are orthogonal on minus one to plus one with norm two divided by two l plus one, and their generating function is one over the square root of one minus two x t plus t squared."),
    ("PhD",
     "Bessel functions J_n(x) solve x^2 y'' + x y' + (x^2 - n^2) y = 0. Appear in cylindrical symmetry: vibrating circular drumhead, cylindrical waveguides, and circular aperture diffraction (Airy pattern).",
     ["Where do Bessel functions appear in physics and what differential equation do they solve?", "Explain the physical meaning of Bessel functions J_n(x)."],
     "Bessel functions J sub n of x are the cylindrical cousins of sine and cosine waves, solving Bessel's equation whenever you separate Laplace's or the wave equation in cylindrical coordinates. They describe the vibration modes of a circular drumhead, electromagnetic modes inside circular waveguides and optical fibers, and the Airy diffraction rings of light passing through a circular telescope aperture."),
    ("PhD",
     "Hermite polynomials H_n(x) give quantum harmonic oscillator wavefunctions (weight exp(-x^2)). Associated Laguerre polynomials L_n^k(r) give radial hydrogen atom wavefunctions (weight exp(-r)).",
     ["Where do Hermite polynomials and Laguerre polynomials appear in quantum mechanics?", "Compare Hermite, Laguerre, and Legendre polynomials in physics."],
     "Each major quantum system maps to its own orthogonal polynomial family: Hermite polynomials multiplied by a Gaussian give the wavefunctions of the quantum harmonic oscillator, associated Laguerre polynomials describe the radial wavefunctions of the hydrogen atom, and Legendre polynomials build the spherical harmonics that describe angular momentum."),
    ("PhD",
     "Green's function G(x, x') solves L G(x, x') = delta(x - x'). General solution for source f(x) is u(x) = integral G(x, x') f(x') dx'. For 3D Laplacian: nabla^2 G = delta^3(r - r') gives G(r, r') = -1 / (4 pi |r - r'|).",
     ["What is a Green's function in mathematical physics and why is it so powerful?", "What is the Green's function for Poisson's equation in 3D electrostatics?"],
     "A Green's function is the response of a linear differential operator to a single point impulse represented by a Dirac delta function. Once you know the Green's function, you can solve for ANY arbitrary source distribution simply by integrating the Green's function against the source. In three-dimensional electrostatics, the Green's function of the Laplacian is minus one over four pi times the distance r minus r prime—which is literally the Coulomb potential of a point charge."),
    ("PhD",
     "Cauchy's Residue Theorem: closed contour integral f(z) dz = 2 pi i * sum of residues at poles inside the contour. Cauchy-Riemann conditions: du/dx = dv/dy and du/dy = -dv/dx for analyticity.",
     ["State Cauchy's residue theorem and explain how physicists use it.", "What are the Cauchy-Riemann conditions for an analytic function?"],
     "A complex function is analytic if its real and imaginary parts satisfy the Cauchy-Riemann equations: partial u by partial x equals partial v by partial y, and partial u by partial y equals minus partial v by partial x. Cauchy's residue theorem states that the integral around a closed contour equals two pi i times the sum of residues of all poles enclosed inside—letting physicists evaluate difficult real integrals in quantum scattering, propagators, and Kramers-Kronig dispersion relations in seconds."),
    ("PhD",
     "Fourier transform maps position/time to wavevector/frequency: convolution in real space becomes simple multiplication in Fourier space. Parseval's theorem equates total energy in time and frequency domains.",
     ["State the convolution theorem and Parseval's theorem for Fourier transforms.", "What is the Fourier transform of a Dirac delta function?"],
     "The Fourier transform breaks any signal or wavefunction into pure sine and cosine frequencies. By the convolution theorem, a complicated convolution integral in time or space turns into ordinary multiplication in frequency or momentum space. Parseval's theorem guarantees total energy is identical in both domains, and the Fourier transform of a sharp Dirac delta spike is a completely flat constant spectrum containing all frequencies equally."),
    ("PhD",
     "Noether's theorem: every continuous symmetry yields a conserved quantity (time translation -> energy, space translation -> linear momentum, rotation -> angular momentum, U(1) phase -> electric charge). SU(2) is the double cover of SO(3).",
     ["State Noether's theorem with three concrete physics examples.", "What is the relationship between SU(2) and SO(3) in quantum mechanics?"],
     "Noether's theorem proves that every continuous symmetry of the action creates a conserved physical quantity: time-translation invariance gives conservation of energy, space-translation invariance gives conservation of linear momentum, rotational invariance gives conservation of angular momentum, and U one phase symmetry gives conservation of electric charge. In quantum mechanics, the spin group SU two is a two-to-one double cover of three-dimensional rotations SO three, which is why a spin-half electron must be rotated by seven hundred twenty degrees to return to its exact original phase."),
]


def main() -> None:
    new_rows = []
    new_pre_lines = []
    for base_level, fact, questions, answer in MSC_QA:
        for lv in ["PhD", "Degree"]:
            for q in questions:
                prompt = f"{LEVEL_PREFIXES[lv]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>"
                full_ans = (
                    "<think>1. Identify the advanced theoretical physics theorem or special function asked. "
                    "2. State the exact mathematical form and deep physical intuition clearly in spoken English.</think>\n"
                    + answer
                )
                new_rows.append({
                    "prompt": prompt,
                    "answer": full_ans,
                    "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
                    "source": f"{TAG}_{MSC_MARKER}",
                })
        # Also add fact-free ("- (none)") version for direct M.Sc./CSIR-NET recall without notes
        q0 = questions[0]
        prompt0 = f"{LEVEL_PREFIXES['PhD']}\n<|facts|>\n- (none)\n<|q|>{q0}\n<|a|>"
        full_ans0 = (
            "<think>1. Recall the M.Sc./CSIR-NET theoretical physics principle directly. "
            "2. Explain the equation and physical meaning cleanly without markdown.</think>\n"
            + answer
        )
        new_rows.append({
            "prompt": prompt0,
            "answer": full_ans0,
            "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
            "source": f"{TAG}_{MSC_MARKER}",
        })
        new_pre_lines.append(f"{fact} {answer}")

    # 1. Update data/vana_self_learn.jsonl
    sl_path = DATA_DIR / "vana_self_learn.jsonl"
    existing_sl = [
        l.strip() for l in sl_path.open(encoding="utf-8")
        if l.strip() and MSC_MARKER not in l
    ] if sl_path.exists() else []
    for r in new_rows:
        existing_sl.append(json.dumps(r, ensure_ascii=False))
    with sl_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_sl) + "\n")

    # 2. Merge into train.jsonl, val.jsonl, pretrain_physics.txt
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    pre_path = DATA_DIR / "pretrain_physics.txt"

    existing_train = [l.strip() for l in train_path.open(encoding="utf-8") if l.strip() and MSC_MARKER not in l]
    existing_val = [l.strip() for l in val_path.open(encoding="utf-8") if l.strip() and MSC_MARKER not in l]
    rng = random.Random(2027)
    shuffled = list(new_rows)
    rng.shuffle(shuffled)
    add_tr = add_va = 0
    for r in shuffled:
        s = json.dumps(r, ensure_ascii=False)
        if rng.random() < 0.05:
            existing_val.append(s)
            add_va += 1
        else:
            existing_train.append(s)
            add_tr += 1
    with train_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_train) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_val) + "\n")

    existing_pre = [l.strip() for l in pre_path.open(encoding="utf-8") if l.strip()]
    seen_pre = set(hashlib.md5(l[:140].lower().encode("utf-8", errors="ignore")).hexdigest() for l in existing_pre)
    add_pre = 0
    for pl in new_pre_lines:
        h = hashlib.md5(pl[:140].lower().encode("utf-8", errors="ignore")).hexdigest()
        if h not in seen_pre:
            seen_pre.add(h)
            existing_pre.append(pl)
            add_pre += 1
    with pre_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_pre) + "\n")

    # 3. Rebuild colab_physics_data.zip and verify CRC
    zip_out = DATA_DIR / "colab_physics_data.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in ["train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"]:
            zf.write(DATA_DIR / fn, arcname=fn)
    with zipfile.ZipFile(zip_out, "r") as zf:
        assert zf.testzip() is None

    print(f"Added {len(new_rows):,} M.Sc. / CSIR-NET Advanced Physics Mastery rows!")
    print(f"  vana_self_learn.jsonl : {len(existing_sl):,} rows")
    print(f"  train.jsonl           : {len(existing_train):,} rows (+{add_tr})")
    print(f"  val.jsonl             : {len(existing_val):,} rows (+{add_va})")
    print(f"  pretrain_physics.txt  : {len(existing_pre):,} lines (+{add_pre})")
    print(f"  colab_physics_data.zip: {zip_out.stat().st_size / (1024*1024):.2f} MB (CRC OK)")


if __name__ == "__main__":
    main()
