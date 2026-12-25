"""
Fetch Open-Access Pedagogical Physics Papers (arXiv API) + Curated YouTube-Class
Spoken Physics Lectures (MIT OCW / Feynman-style derivations & verbalized equations)
for Vana, strictly inside the ESP32-S3 N16R8 training pipeline.

Outputs (idempotent, zero emojis, zero demo data, 100% <think> tagged):
  - Appends/replaces `source == "vana_youtube_lecture_arxiv"` rows in
    `tools/llm_train/data/train.jsonl` and `tools/llm_train/data/val.jsonl`
  - Appends an idempotent spoken-lecture prose block to
    `tools/llm_train/data/pretrain_physics.txt`
  - Rebuilds & CRC-verifies `tools/llm_train/data/colab_physics_data.zip`
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
PRETRAIN_PATH = DATA_DIR / "pretrain_physics.txt"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
ZIP_PATH = DATA_DIR / "colab_physics_data.zip"
ARXIV_CACHE_PATH = DATA_DIR / "arxiv_physics_ed_cache.json"

SOURCE_TAG = "vana_youtube_lecture_arxiv"
PRETRAIN_MARKER = "=== VANA YOUTUBE-CLASS & ARXIV PHYSICS LECTURE CORPUS ==="

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
DEMO_TOKENS = ("bluetiger42", "cooper", "dentist")

ROLE_PROMPTS = {
    "student": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Student.",
    "degree": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.",
    "phd": "You are Vana, a wise and rigorous Physics study mentor. Speak clearly and naturally without markdown. Level: PhD.",
    "professor": "You are Vana, a wise and authoritative Physics professor. Speak clearly and naturally without markdown. Level: Professor.",
}

ARXIV_QUERIES = [
    ("Quantum Mechanics", "cat:physics.ed-ph AND (quantum OR schrodinger OR uncertainty OR entanglement)"),
    ("Electromagnetic Theory", "cat:physics.ed-ph AND (electrodynamics OR maxwell OR faraday OR electromagnetic)"),
    ("Thermodynamics & Statistical Mechanics", "cat:physics.ed-ph AND (thermodynamics OR entropy OR boltzmann OR statistical)"),
    ("Classical Mechanics & Relativity", "cat:physics.ed-ph AND (lagrangian OR hamiltonian OR relativity OR lorentz)"),
    ("Atomic, Solid State & Nuclear Physics", "cat:physics.ed-ph AND (atomic OR semiconductor OR crystal OR nuclear OR laser)"),
    ("Quantum Foundations & Pedagogy", "cat:quant-ph AND (ti:pedagogical OR ti:tutorial OR ti:introduction)"),
]

# Curated YouTube-class / MIT OCW / Feynman-style spoken Physics lectures with equations & intuition
YOUTUBE_CLASS_LECTURES: List[Dict[str, str]] = [
    {
        "subject": "Classical Mechanics",
        "topic": "Euler-Lagrange equation and Principle of Least Action",
        "fact": "L = T - V. Action S = integral(L dt) is stationary: (d/dt)(dL/dq_dot_i) - dL/dq_i = 0.",
        "student": "Think of nature as choosing the smartest path between two points. We define the Lagrangian L as kinetic energy T minus potential energy V. The Euler-Lagrange equation says the time derivative of partial L by partial q dot equals partial L by partial q. Whenever forces are messy, this single equation gives you the motion cleanly.",
        "degree": "Instead of wrestling with constraint forces in Newton's second law, we write the Lagrangian L equals T minus V and require the action S, the integral of L dt, to be stationary. Setting the first variation delta S to zero yields d by dt of partial L over partial q dot minus partial L over partial q equals zero, which holds in any generalized coordinate system.",
        "phd": "Stationarity of the action functional S equals integral L of q, q dot, t dt under fixed-endpoint variations yields the Euler-Lagrange equations d over dt of partial L over partial q dot i minus partial L over partial q i equals zero. Because the action is a scalar, the equations are manifestly covariant under point transformations q i to Q i of q and t, and cyclic coordinates immediately generate Noether conserved momenta.",
        "professor": "Hamilton's principle elevates mechanics from vector force balance to variational geometry on configuration space. Requiring delta integral L dt equals zero produces the Euler-Lagrange system d over dt of partial L over partial q dot i minus partial L over partial q i equals zero, directly linking continuous symmetries to conserved currents via Noether's theorem.",
    },
    {
        "subject": "Classical Mechanics",
        "topic": "Hamilton's equations and phase space",
        "fact": "Canonical momentum p_i = dL/dq_dot_i; H(q,p,t) = sum(p_i*q_dot_i) - L; q_dot_i = dH/dp_i, p_dot_i = -dH/dq_i.",
        "student": "Hamilton's approach describes a system using both position q and momentum p together. The Hamiltonian H is usually total energy T plus V. Then the rate of change of position is partial H by partial p, and the rate of change of momentum is minus partial H by partial q.",
        "degree": "By taking a Legendre transform of the Lagrangian, we define canonical momentum p i equals partial L over partial q dot i and the Hamiltonian H equals sum of p i q dot i minus L. This replaces n second-order equations with 2n symmetric first-order equations: q dot i equals partial H over partial p i, and p dot i equals minus partial H over partial q i.",
        "phd": "Hamiltonian flow evolves phase-space coordinates via q dot i equals partial H over partial p i and p dot i equals minus partial H over partial q i, or compactly df over dt equals the Poisson bracket of f with H plus partial f over partial t. Because the flow is symplectic, Liouville's theorem guarantees phase-space volume is strictly preserved.",
        "professor": "The Legendre map from the tangent bundle to the cotangent bundle equips phase space with a canonical symplectic two-form. Hamilton's equations q dot equals partial H over partial p and p dot equals minus partial H over partial q generate volume-preserving canonical transformations that serve as the direct bridge to quantum commutators.",
    },
    {
        "subject": "Classical Mechanics",
        "topic": "Noether's theorem and conservation laws",
        "fact": "Every continuous symmetry of the action implies a conservation law: time translation -> energy, space translation -> momentum, rotation -> angular momentum.",
        "student": "Here is one of the most beautiful ideas in all of Physics. Whenever the laws of physics look the same after a smooth shift, something stays conserved. If physics is the same today and tomorrow, energy is conserved. If it is the same here and ten meters away, momentum is conserved. If it is the same when you rotate, angular momentum is conserved.",
        "degree": "Noether's theorem proves that every continuous symmetry of the action S produces an exact conserved quantity. Time-translation invariance conserves energy H, spatial-translation invariance conserves linear momentum p, and rotational invariance conserves angular momentum L equals r cross p.",
        "phd": "Under an infinitesimal symmetry variation delta q i with delta L equals d F over dt, the Noether charge Q equals sum of partial L over partial q dot i times delta q i minus F satisfies dQ over dt equals zero on shell. Thus spacetime translations and rotations generate the conserved energy-momentum four-vector and angular momentum tensor.",
        "professor": "Noether's first theorem establishes the exact correspondence between one-parameter Lie symmetries of the action functional and conserved currents. In field theory this generalizes to partial mu J mu equals zero, anchoring both spacetime conservation laws and gauge charge conservation.",
    },
    {
        "subject": "Electromagnetic Theory",
        "topic": "Maxwell's equations and the speed of light",
        "fact": "div E = rho/epsilon_0, div B = 0, curl E = -dB/dt, curl B = mu_0*J + mu_0*epsilon_0*dE/dt; c = 1/sqrt(mu_0*epsilon_0) = 2.998e8 m/s.",
        "student": "Picture electric and magnetic fields feeding each other as they travel through empty space. A changing magnetic field creates a curling electric field, which is Faraday's law, and a changing electric field creates a curling magnetic field, which is Maxwell's displacement current. Put them together and you get a light wave moving at c equals one over the square root of mu naught epsilon naught, about three times ten to the eight meters per second.",
        "degree": "In vacuum with zero charges and currents, divergence of E and B are zero, curl E equals minus partial B over partial t, and curl B equals mu naught epsilon naught partial E over partial t. Taking the curl of Faraday's law and substituting Ampere-Maxwell yields the three-dimensional wave equation del squared E equals mu naught epsilon naught times second time derivative of E, giving wave speed c equals one over square root of mu naught epsilon naught.",
        "phd": "Maxwell's four equations unify electrostatics, magnetostatics, induction, and displacement current into a single relativistic gauge theory with field tensor F mu nu. In source-free space, the coupled curl equations decouple into the d'Alembert wave equation with phase velocity c equals one over square root of mu naught epsilon naught and vacuum impedance Z naught equals square root of mu naught over epsilon naught, approximately 376.7 ohms.",
        "professor": "In covariant form, Maxwell's equations reduce to partial mu F mu nu equals mu naught J nu and the Bianchi identity partial lambda F mu nu plus cyclic permutations equals zero. The displacement current term mu naught epsilon naught partial E over partial t enforces local charge conservation partial mu J mu equals zero and predicts transverse electromagnetic waves propagating at c equals one over square root of mu naught epsilon naught.",
    },
    {
        "subject": "Electromagnetic Theory",
        "topic": "Faraday's law and Lenz's law",
        "fact": "emf = -dPhi_B/dt, where magnetic flux Phi_B = integral(B . dA); Lenz's law gives the minus sign opposing flux change.",
        "student": "Think of a conducting loop as stubborn about magnetic flux. Whenever the magnetic flux Phi B through the loop changes, an induced emf appears equal to minus d Phi B over dt. That minus sign is Lenz's law: the induced current always pushes back to oppose the change, which is how energy conservation stays intact.",
        "degree": "Faraday's law states that the line integral of E dot dl around a closed loop equals minus the time derivative of magnetic flux Phi B equals integral of B dot dA. The negative sign encodes Lenz's law, ensuring induced currents oppose the flux change and preventing runaway perpetual motion.",
        "phd": "By Stokes' theorem, the integral form of Faraday's law becomes curl E equals minus partial B over partial t for stationary circuits, while moving boundaries add the motional Lorentz contribution v cross B inside the total convective derivative of magnetic flux.",
        "professor": "Faraday induction reflects the non-conservative rotational electric field generated by time-varying magnetic flux, curl E equals minus partial B over partial t. Together with the Lorentz force law, it ensures frame-consistent electromotive force in both lab and co-moving frames.",
    },
    {
        "subject": "Electromagnetic Theory",
        "topic": "Poynting vector and electromagnetic energy flow",
        "fact": "S = (1/mu_0)*(E x B), energy density u = (1/2)*(epsilon_0*E^2 + B^2/mu_0), continuity du/dt + div S = -J . E.",
        "student": "Light carries real energy through space, and the Poynting vector S tells you which way that energy flows and how much crosses each square meter per second. It equals one over mu naught times E cross B, so energy flows perpendicular to both the electric and magnetic fields.",
        "degree": "Poynting's theorem expresses local energy conservation for electromagnetic fields: partial u over partial t plus divergence of S equals minus J dot E. Here u equals one half epsilon naught E squared plus one half B squared over mu naught is the field energy density, and S equals one over mu naught times E cross B is the energy flux density.",
        "phd": "Dotting J equals one over mu naught curl B minus epsilon naught partial E over partial t with E and applying the vector identity divergence of E cross B yields the local balance partial u over partial t plus divergence of S equals minus J dot E. For a plane wave, the time-averaged intensity is one half c epsilon naught E naught squared.",
        "professor": "The Poynting vector S equals one over mu naught E cross B forms the energy-flux components T zero i of the symmetric electromagnetic stress-energy tensor, while S over c squared gives the local field momentum density responsible for radiation pressure.",
    },
    {
        "subject": "Quantum Mechanics",
        "topic": "Time-dependent Schrodinger equation and probability current",
        "fact": "i*hbar*d|psi>/dt = H|psi>; probability continuity dP/dt + div j = 0 with P = |psi|^2 and j = (hbar/m)*Im(psi^* grad psi).",
        "student": "The Schrodinger equation is the quantum version of Newton's second law. It says i times h bar times the time derivative of psi equals the Hamiltonian H acting on psi. The square of the wave function, mod psi squared, tells you the probability density of finding the particle at a spot.",
        "degree": "In position space, the time-dependent Schrodinger equation is i h bar partial psi over partial t equals minus h bar squared over two m times del squared psi plus V of x times psi. Multiplying by psi star and subtracting the complex conjugate gives the continuity equation partial P over partial t plus divergence of j equals zero, proving total probability is conserved whenever H is Hermitian.",
        "phd": "Unitary evolution under a self-adjoint Hamiltonian H gives psi of t equals exp of minus i H t over h bar acting on psi of zero. Hermiticity guarantees real energy eigenvalues, orthogonal eigenstates, and local probability conservation partial rho over partial t plus divergence of j equals zero with j equals h bar over m times the imaginary part of psi star grad psi.",
        "professor": "The Schrodinger equation i h bar d over dt of ket psi equals H ket psi defines a strongly continuous one-parameter unitary group on Hilbert space via Stone's theorem. Probability conservation follows identically from self-adjointness of H, with gauge-covariant current j when coupled to a vector potential A.",
    },
    {
        "subject": "Quantum Mechanics",
        "topic": "Heisenberg uncertainty principle",
        "fact": "Delta_x * Delta_p >= hbar / 2; general Robertson bound Delta_A * Delta_B >= (1/2) * |<[A, B]>|.",
        "student": "Do not think of Heisenberg uncertainty as a clumsy microscope problem; it is built into waves themselves. A tightly squeezed wave packet has a sharp position Delta x, so it must be built from many wavelengths, giving a wide spread in momentum Delta p. Their product is always at least h bar over two.",
        "degree": "Because position x and momentum p satisfy the canonical commutator x p minus p x equals i h bar, the wave functions in position and momentum space are Fourier transforms of each other. Applying the Cauchy-Schwarz inequality yields Delta x times Delta p is greater than or equal to h bar over two, with equality achieved only by Gaussian wave packets.",
        "phd": "The Robertson-Schrodinger inequality states Delta A squared times Delta B squared is greater than or equal to one fourth of mod expectation of the commutator A with B squared plus one fourth of the squared covariance. For canonical conjugates, commutator of x and p equals i h bar immediately yields Delta x Delta p greater than or equal to h bar over two.",
        "professor": "Heisenberg's bound is an intrinsic theorem of non-commutative operator algebra and Fourier duality on L2 space: Delta A Delta B greater than or equal to one half mod expectation of the commutator of A and B. Minimum-uncertainty coherent states saturate the bound identically.",
    },
    {
        "subject": "Quantum Mechanics",
        "topic": "Quantum harmonic oscillator and ladder operators",
        "fact": "H = hbar*omega*(a^dag*a + 1/2), [a, a^dag] = 1, E_n = (n + 1/2)*hbar*omega, zero-point energy E_0 = hbar*omega/2.",
        "student": "Here is a neat trick from quantum classes that avoids ugly differential equations. For a quantum harmonic oscillator, we define a lowering operator a and a raising operator a dagger that step you down or up by one energy rung. The energies are evenly spaced: E n equals n plus one half times h bar omega, so even the ground state keeps a zero-point energy of one half h bar omega.",
        "degree": "Factoring the Hamiltonian H equals p squared over two m plus one half m omega squared x squared using ladder operators with commutator of a and a dagger equal to one gives H equals h bar omega times quantity N plus one half. Since N equals a dagger a has non-negative integer eigenvalues n equals zero, one, two, the spectrum is E n equals n plus one half times h bar omega, and the virial theorem splits energy evenly between kinetic and potential terms.",
        "phd": "The Heisenberg-Weyl algebra commutator of a and a dagger equals one fixes the Fock spectrum E n equals n plus one half h bar omega with a acting on ket n equals square root of n ket n minus one and a dagger acting on ket n equals square root of n plus one ket n plus one. Zero-point energy one half h bar omega directly reflects the non-vanishing x-p commutator.",
        "professor": "Algebraic diagonalization of the harmonic oscillator via creation and annihilation operators underpins second quantization in quantum field theory and condensed matter, where each normal mode becomes an independent bosonic Fock ladder with vacuum energy one half h bar omega.",
    },
    {
        "subject": "Quantum Mechanics",
        "topic": "Quantum tunneling through a potential barrier",
        "fact": "Inside a classically forbidden barrier V_0 > E, psi decays exponentially as exp(-kappa*x) with kappa = sqrt(2*m*(V_0 - E))/hbar; WKB transmission T ~ exp(-2*integral kappa dx).",
        "student": "Classically, if a ball does not have enough energy to climb a hill, it always bounces back. In quantum mechanics, the wave function does not drop abruptly to zero at the wall; it decays exponentially inside the barrier as e to the minus kappa x. If the barrier is thin enough, part of the wave leaks out the other side, which is quantum tunneling.",
        "degree": "Inside a barrier where V naught exceeds E, the Schrodinger equation gives real exponential solutions with decay constant kappa equals square root of two m times quantity V naught minus E, all over h bar. Matching psi and its derivative at both edges gives non-zero transmission probability T, approximated in the WKB limit by exp of minus two times the integral of kappa dx across the forbidden region.",
        "phd": "For a rectangular or smooth barrier, boundary matching or WKB connection formulas yield tunneling transmission T approximately exp of minus two over h bar times the integral of square root of two m times V of x minus E dx. This exponential sensitivity governs alpha decay Gamow factors, scanning tunneling microscopy currents, and Josephson junctions.",
        "professor": "Quantum tunneling arises from evanescent continuation of the wave function across classically forbidden regions where p squared is negative. In semiclassical path-integral terms, the WKB exponent equals minus twice the Euclidean instanton action along the bounce trajectory.",
    },
    {
        "subject": "Quantum Mechanics",
        "topic": "Time-independent perturbation theory",
        "fact": "First-order energy shift E_n^(1) = <n^(0)|H'|n^(0)>; second-order E_n^(2) = sum_{m!=n} |<m^(0)|H'|n^(0)>|^2 / (E_n^(0) - E_m^(0)).",
        "student": "Most real quantum systems cannot be solved exactly, so we start from a clean problem we already know and add a small nudge H prime. The first-order energy shift is super easy to remember: it is just the average value of the perturbation H prime in the original state.",
        "degree": "Expanding energy and eigenstates in powers of a small perturbation H prime gives the first-order shift E n one equals expectation value of H prime in unperturbed state n, and the second-order shift E n two equals the sum over m not equal to n of mod matrix element m H prime n squared divided by E n zero minus E m zero. Notice the ground state always shifts downward at second order because every denominator is negative.",
        "phd": "Rayleigh-Schrodinger perturbation theory yields E n one equals expectation of H prime in ket n zero and E n two equals sum over m not equal to n of mod H prime m n squared over E n zero minus E m zero. When unperturbed levels are degenerate, one must first diagonalize H prime inside the degenerate subspace before computing higher-order corrections.",
        "professor": "Non-degenerate Rayleigh-Schrodinger perturbation theory follows from projecting the resolvent onto the orthogonal complement of ket n zero, while degenerate subspaces require secular diagonalization of P H prime P to lift degeneracies and identify the good basis.",
    },
    {
        "subject": "Atomic & Molecular Physics",
        "topic": "Bohr hydrogen atom, fine structure, and 21 cm hyperfine line",
        "fact": "Hydrogen E_n = -13.606 eV/n^2, a_0 = 0.529 A, alpha ~ 1/137.036; 21 cm hyperfine F=1->0 is 1420.4 MHz.",
        "student": "In the hydrogen atom, the allowed electron energies follow the famous formula E n equals minus thirteen point six electron volts divided by n squared. The minus sign means the electron is bound to the proton, so you need thirteen point six electron volts to knock it free from the ground state n equals one.",
        "degree": "Solving the Coulomb Schrodinger equation yields bound levels E n equals minus thirteen point six zero six electron volts over n squared and Bohr radius a naught equals zero point five two nine angstroms. Adding relativistic kinetic correction, spin-orbit coupling L dot S, and the Darwin term gives fine structure proportional to alpha squared, where the fine-structure constant alpha is about one over one hundred thirty seven.",
        "phd": "Fine structure splits hydrogen levels by j according to E n j equals E n times quantity one plus alpha squared over n times quantity one over j plus one half minus three over four n, separating 2P three halves and 2P one half by 10.95 gigahertz. Coupling electron spin to proton nuclear spin creates the ground-state hyperfine F equals one to zero transition at 1420.4 megahertz, the 21 centimeter radio-astronomy line.",
        "professor": "The Dirac equation reproduces the exact hydrogen fine-structure spectrum automatically, leaving the QED Lamb shift between 2S one half and 2P one half due to vacuum fluctuations and electron self-energy, while nuclear magnetic dipole coupling produces the 21 centimeter hyperfine splitting.",
    },
    {
        "subject": "Atomic & Molecular Physics",
        "topic": "Zeeman effect and Lande g-factor",
        "fact": "Weak-field Zeeman shift Delta_E = m_j * g_J * mu_B * B, with Lande g_J = 1 + [J(J+1) + S(S+1) - L(L+1)] / (2*J*(J+1)).",
        "student": "Put an atom inside a magnetic field and its spectral lines split into multiple lines—that is the Zeeman effect. Because electron spin is twice as magnetic per unit angular momentum as orbital motion, the splitting depends on the Lande g factor g J.",
        "degree": "In a weak magnetic field where Zeeman energy is smaller than spin-orbit coupling, each J level splits into 2J plus one sublevels with energy shift Delta E equals m j times g J times Bohr magneton mu B times B. The Lande factor is g J equals one plus quantity J times J plus one plus S times S plus one minus L times L plus one, divided by two J times J plus one.",
        "phd": "Projecting the magnetic dipole interaction H Z equals mu B over h bar times quantity L plus two S dot B onto the coupled J subspace via the Wigner-Eckart theorem yields Delta E equals g J mu B B m j. In the strong-field Paschen-Back limit, L and S decouple and precess independently around B.",
        "professor": "The anomalous Zeeman pattern directly reflects the gyromagnetic ratio g s approximately two of the Dirac electron. Diagonalizing H so plus H Z interpolates continuously from the weak-field Lande g J regime to the strong-field Paschen-Back basis.",
    },
    {
        "subject": "Thermodynamics & Statistical Mechanics",
        "topic": "Boltzmann entropy and canonical partition function",
        "fact": "S = k_B*ln(Omega); Canonical Z = sum exp(-beta*E_i), beta = 1/(k_B*T), F = -k_B*T*ln(Z), <E> = -d(ln Z)/dbeta.",
        "student": "In statistical mechanics, the partition function Z is your master key. You sum e to the minus energy over k B T across every state. Once you have Z, you can pull out average energy, free energy, pressure, and heat capacity just by taking derivatives of log Z.",
        "degree": "Microcanonically, entropy is S equals k B times natural log of Omega, counting accessible microstates. In thermal contact with a reservoir at temperature T, state probabilities follow the Boltzmann weight exp of minus beta E i divided by Z, where beta equals one over k B T. The Helmholtz free energy is F equals minus k B T log Z, and average energy is minus partial log Z over partial beta.",
        "phd": "Maximizing Gibbs entropy S equals minus k B sum of p i log p i subject to fixed mean energy yields the canonical ensemble with partition function Z equals trace of exp of minus beta H. Cumulants of energy follow directly from derivatives of log Z: mean energy is minus d log Z over d beta and heat capacity C V equals k B beta squared times the second derivative of log Z with respect to beta.",
        "professor": "The canonical partition function Z of beta is the Laplace transform of the microcanonical density of states Omega of E. In the thermodynamic limit, saddle-point evaluation shows the Helmholtz potential F equals minus k B T log Z reproduces exact Legendre equivalence between ensembles.",
    },
    {
        "subject": "Thermodynamics & Statistical Mechanics",
        "topic": "Laws of thermodynamics and Carnot efficiency",
        "fact": "First Law dU = TdS - PdV; Second Law dS_universe >= 0; Carnot efficiency eta_C = 1 - T_C/T_H; Third Law S(T->0) -> const.",
        "student": "Think of the laws of thermodynamics as the rules of energy and heat. The First Law says energy is conserved: dU equals heat added minus work done. The Second Law says heat never flows spontaneously from cold to hot, so even the most perfect heat engine, a Carnot engine, has efficiency at most one minus T cold over T hot in Kelvin.",
        "degree": "Combining the First and Second Laws gives the fundamental thermodynamic identity dU equals T dS minus P dV. For any cyclic heat engine operating between reservoirs T H and T C, Clausius' inequality bounds efficiency by the reversible Carnot limit eta C equals one minus T C over T H. The Third Law states entropy approaches a constant and heat capacity vanishes as T approaches zero.",
        "phd": "Thermodynamic potentials U, H, F, and G are related by Legendre transforms, and equality of mixed second partial derivatives immediately yields the four Maxwell relations. Irreversible processes generate strictly positive entropy production delta S irr greater than zero, capping work extraction at the Carnot bound one minus T C over T H.",
        "professor": "The fundamental relation dU equals T dS minus P dV plus mu dN defines a convex potential surface whose stability requires C V greater than zero and isothermal compressibility kappa T greater than zero, while the Clausius theorem enforces the universal Carnot upper bound on thermal-to-mechanical conversion.",
    },
    {
        "subject": "Thermodynamics & Statistical Mechanics",
        "topic": "Bose-Einstein condensation and Fermi energy",
        "fact": "3D Bose gas T_c = (2*pi*hbar^2/(m*k_B))*(n/zeta(3/2))^(2/3), N_0/N = 1 - (T/T_c)^(3/2); 3D Fermi energy E_F = (hbar^2/(2*m))*(3*pi^2*n)^(2/3).",
        "student": "Quantum particles split into two personalities. Fermions like electrons refuse to share the same state, so even at absolute zero they stack up to the Fermi energy E F. Bosons love sharing the same state, so below a critical temperature T c a huge fraction piles right into the ground state—that is Bose-Einstein condensation.",
        "degree": "For a three-dimensional ideal Fermi gas, Pauli exclusion fills momentum states up to the Fermi wavevector k F, giving Fermi energy E F equals h bar squared over two m times quantity three pi squared n to the two thirds. For a three-dimensional ideal Bose gas, below critical temperature T c proportional to n to the two thirds over m, the ground-state condensate fraction grows as N naught over N equals one minus T over T c to the three halves.",
        "phd": "In d dimensions with dispersion E proportional to k to the s, Bose-Einstein condensation occurs when the excited-state integral converges at chemical potential mu equals zero, requiring d greater than s. Thus a 3D non-relativistic Bose gas with s equals two condenses with condensate fraction one minus T over T c to the three halves and C V scaling as T to the three halves below T c, whereas a uniform 2D ideal Bose gas does not condense at finite T.",
        "professor": "Quantum degeneracy arises when the thermal de Broglie wavelength exceeds interparticle spacing. Fermi-Dirac statistics yields degenerate pressure and linear low-T specific heat via Sommerfeld expansion, whereas Bose-Einstein statistics produces macroscopic ground-state occupation below T c with a cusp in C V at the transition.",
    },
    {
        "subject": "Astrophysics & Relativity",
        "topic": "Special relativity, Lorentz transformation, and E = mc^2",
        "fact": "gamma = 1/sqrt(1 - v^2/c^2); x' = gamma*(x - v*t), t' = gamma*(t - v*x/c^2); E^2 = (p*c)^2 + (m*c^2)^2.",
        "student": "Einstein's special relativity starts from one bold fact: the speed of light c is the exact same for every observer. Because c never changes, space and time must stretch and mix through the Lorentz factor gamma equals one over square root of one minus v squared over c squared. Moving clocks tick slower by gamma, and total energy obeys E squared equals p c squared plus m c squared quantity squared.",
        "degree": "Preserving the invariant spacetime interval ds squared equals c squared dt squared minus dx squared minus dy squared minus dz squared leads to the Lorentz boost x prime equals gamma times x minus v t and t prime equals gamma times t minus v x over c squared. In four-momentum language, the invariant p mu p mu equals m squared c squared yields the dispersion relation E squared equals p squared c squared plus m squared c to the fourth.",
        "phd": "Lorentz transformations form the pseudo-orthogonal group SO(3,1) preserving the Minkowski metric eta mu nu. Time dilation dt equals gamma d tau and length contraction L equals L naught over gamma follow directly from invariance of proper time, while relativistic energy-momentum conservation unifies rest energy m c squared and massless photon momentum p equals E over c inside E squared equals p squared c squared plus m squared c to the fourth.",
        "professor": "Special relativity replaces Galilean invariance with Poincare invariance on flat Minkowski spacetime. Every physical law must transform covariantly under Lorentz boosts, yielding the mass-shell invariant E squared minus p squared c squared equals m squared c to the fourth as a Casimir invariant of the Poincare algebra.",
    },
    {
        "subject": "Solid State Physics",
        "topic": "Bragg diffraction, Bloch theorem, and Debye T^3 specific heat",
        "fact": "Bragg 2*d_hkl*sin(theta) = n*lambda; Bloch psi_k(r) = exp(i*k.r)*u_k(r); Debye C_V = (12*pi^4/5)*N*k_B*(T/Theta_D)^3 for T << Theta_D.",
        "student": "In a crystal, atoms sit in a repeating pattern. X-rays reflecting off parallel crystal planes interfere constructively when Bragg's law holds: two d sin theta equals n lambda. And at very low temperatures, crystal vibrations follow Debye's law, so heat capacity drops as T cubed.",
        "degree": "Diffraction from a periodic lattice satisfies the Laue condition Delta k equals reciprocal lattice vector G, which reduces geometrically to Bragg's law two d hkl sin theta equals n lambda. For electrons in a periodic potential, Bloch's theorem states eigenstates take the form psi k of r equals exp of i k dot r times a lattice-periodic function u k of r, producing energy bands and band gaps.",
        "phd": "Summing atomic scattering amplitudes over a crystal basis gives structure factor S G equals sum of f j exp of minus i G dot r j, yielding systematic extinctions such as h plus k plus l even for BCC. Phonon quantization with linear acoustic dispersion omega equals v s k up to the Debye cutoff omega D yields the low-temperature specific heat C V equals twelve pi to the fourth over five times N k B times T over Theta D cubed.",
        "professor": "Discrete translational symmetry of a Bravais lattice diagonalizes the translation operator into Bloch states labeled by crystal momentum k in the first Brillouin zone. Bragg reflection at zone boundaries opens electronic band gaps, while quantized acoustic Goldstone modes govern the universal Debye T cubed heat capacity at T much less than Theta D.",
    },
    {
        "subject": "Nuclear & Particle Physics",
        "topic": "Semi-empirical mass formula, magic numbers, and Gell-Mann-Nishijima",
        "fact": "SEMF B(A,Z) = a_v*A - a_s*A^(2/3) - a_c*Z*(Z-1)/A^(1/3) - a_a*(A-2Z)^2/A + delta; magic numbers 2,8,20,28,50,82,126; Q = I_3 + (B+S)/2.",
        "student": "You can picture an atomic nucleus like a charged liquid drop. Its binding energy grows with volume, loses energy at the surface and from proton-proton repulsion, and prefers balanced protons and neutrons. On top of that, nuclei with magic numbers 2, 8, 20, 28, 50, 82, or 126 nucleons form extra-stable closed shells.",
        "degree": "The Bethe-Weizsacker semi-empirical mass formula models nuclear binding energy B of A and Z with five terms: volume a v A, minus surface a s A to the two thirds, minus Coulomb repulsion a c Z times Z minus one over A to the one third, minus asymmetry a a times A minus 2Z squared over A, plus pairing delta. Nuclear radius scales as R equals R naught A to the one third with R naught around 1.2 femtometers.",
        "phd": "While the liquid-drop SEMF captures smooth binding trends and fission energetics, reproducing the magic shell closures at 2, 8, 20, 28, 50, 82, and 126 requires adding a strong attractive spin-orbit interaction V so of r times L dot S to the central nuclear potential, lowering j equals l plus one half below j equals l minus one half. In hadron physics, quark charges follow Gell-Mann-Nishijima: Q equals I three plus hypercharge Y over two.",
        "professor": "Nuclear structure synthesizes collective liquid-drop saturation with single-particle shell closures driven by strong spin-orbit splitting, while sub-nucleonic spectroscopy organizes baryons and mesons into SU(3) flavor multiplets governed by Q equals I three plus one half of baryon number plus strangeness.",
    },
    {
        "subject": "Mathematical Physics",
        "topic": "Cauchy residue theorem and Dirac delta function",
        "fact": "oint_C f(z) dz = 2*pi*i * sum Res(f, z_k); int f(x)*delta(x - x_0) dx = f(x_0); delta(g(x)) = sum delta(x - x_i)/|g'(x_i)|.",
        "student": "Complex analysis gives physicists a superpower for hard integrals: Cauchy's residue theorem. Instead of integrating along a messy path, you just find the poles trapped inside the closed loop, add up their residues, and multiply by two pi i.",
        "degree": "Cauchy's residue theorem states that the closed contour integral of f of z dz equals two pi i times the sum of residues at poles enclosed inside C. For a pole of order m at z naught, the residue is one over m minus one factorial times the m minus first derivative of z minus z naught to the m times f of z. Alongside this, the Dirac delta sifts values: integral f of x delta of x minus x naught dx equals f of x naught.",
        "phd": "Contour deformation and Cauchy's residue theorem evaluate real improper integrals and Green's functions directly via pole prescriptions such as i epsilon causal shifts. For composite arguments, the Dirac delta transforms as delta of g of x equals sum over simple roots x i of delta of x minus x i divided by mod g prime of x i, with Fourier representation delta of x equals one over two pi integral of exp of i k x dk.",
        "professor": "Meromorphic contour integration via residues and tempered-distribution calculus with the Dirac delta form the analytic backbone of Green's function theory, Kramers-Kronig dispersion relations, and Feynman propagators across mathematical physics.",
    },
    {
        "subject": "Optics & Modern Physics",
        "topic": "Interference, diffraction, Rayleigh criterion, and Brewster angle",
        "fact": "Two-slit d*sin(theta) = m*lambda; single-slit minima a*sin(theta) = m*lambda; Rayleigh theta_min = 1.22*lambda/D; Brewster tan(theta_B) = n_2/n_1.",
        "student": "Wave optics is all about path differences. In Young's double-slit experiment, bright fringes appear where the path difference d sin theta equals a whole number of wavelengths m lambda. For a circular lens of diameter D, diffraction limits how sharply you can resolve two stars to Rayleigh's angle one point two two lambda over D.",
        "degree": "In two-slit interference, maxima occur at d sin theta equals m lambda, while single-slit Fraunhofer diffraction has minima at a sin theta equals m lambda for non-zero integer m. Circular apertures obey Rayleigh's resolution limit theta min equals 1.22 lambda over D, polarization obeys Malus's law I equals I naught cosine squared theta, and reflected light is completely polarized at Brewster's angle tan theta B equals n two over n one.",
        "phd": "Fraunhofer diffraction is the spatial Fourier transform of the aperture transmission function: a slit yields a sinc squared intensity profile while a circular pupil yields the Airy Bessel pattern whose first zero sets theta min equals 1.22 lambda over D. Brewster's condition tan theta B equals n two over n one occurs when reflected and refracted rays are orthogonal, suppressing p-polarized dipole radiation.",
        "professor": "Scalar diffraction theory via the Huygens-Fresnel integral reduces in the far field to Fourier optics, unifying slit modulation, grating resolving power R equals m N, and the Airy limit, while Fresnel boundary matching of transverse fields yields Brewster extinction and total internal reflection.",
    },
]

LECTURE_PROMPTS = [
    "Vana, teach me {topic} like a YouTube physics class with the main equation.",
    "Explain {topic} clearly out loud and walk me through the equation.",
    "Hey Vana, break down {topic} step by step with intuition and the formula.",
    "Can you lecture me briefly on {topic} in good spoken English?",
]

ARXIV_PROMPTS = [
    "Vana, explain the core physics idea from this pedagogical paper on {title}.",
    "Summarize the physics lesson behind {title} in clear spoken class style.",
    "Hey Vana, what is the key takeaway from {title} for my physics understanding?",
]


def clean_spoken_text(text: str) -> str:
    t = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    t = EMOJI_RE.sub("", t)
    t = re.sub(r"\\(?:frac|text|mathrm|mathbf|vec|hat|bar|tilde)\{([^{}]*)\}", r"\1", t)
    t = t.replace("$", "").replace("\\", " ")
    t = re.sub(r"\^2\b", " squared", t)
    t = re.sub(r"\^3\b", " cubed", t)
    t = re.sub(r"\bhbar\b", "h bar", t)
    t = re.sub(r"\beV\b", "electron volts", t)
    t = t.replace("->", " yields ").replace(">=", " greater than or equal to ").replace("<=", " less than or equal to ")
    t = t.replace("=", " equals ").replace("*", " times ").replace("_", " ")
    t = re.sub(r"[^\x20-\x7E]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def fetch_arxiv_pedagogical_papers(per_query: int = 25) -> List[Dict[str, str]]:
    """Fetch open-access pedagogical Physics papers from the official arXiv API."""
    if ARXIV_CACHE_PATH.exists():
        try:
            cached = json.loads(ARXIV_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) >= 40:
                print(f"Using cached arXiv pedagogical Physics papers: {len(cached)}")
                return cached
        except Exception:
            pass

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers: List[Dict[str, str]] = []
    seen_titles = set()

    for subject, q in ARXIV_QUERIES:
        url = (
            "https://export.arxiv.org/api/query?"
            + urllib.parse.urlencode(
                {
                    "search_query": q,
                    "start": 0,
                    "max_results": per_query,
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                }
            )
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VanaPhysicsMentor/1.0 (educational dataset)"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            cnt = 0
            for entry in root.findall("atom:entry", ns):
                title = clean_spoken_text((entry.findtext("atom:title", default="", namespaces=ns) or "").strip())
                summary = clean_spoken_text((entry.findtext("atom:summary", default="", namespaces=ns) or "").strip())
                aid = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip().split("/")[-1]
                if len(title) < 12 or len(summary) < 120:
                    continue
                low = (title + " " + summary).lower()
                if any(tok in low for tok in DEMO_TOKENS):
                    continue
                tkey = title.lower()[:80]
                if tkey in seen_titles:
                    continue
                seen_titles.add(tkey)
                # Keep first 2-3 clean sentences of the abstract
                sents = re.split(r"(?<=[.!?])\s+", summary)
                short_sum = ""
                for s in sents:
                    cand = (short_sum + " " + s).strip() if short_sum else s
                    if len(cand) <= 320:
                        short_sum = cand
                    else:
                        break
                if len(short_sum) < 80:
                    short_sum = summary[:280].rsplit(" ", 1)[0] + "."
                papers.append({"id": aid, "subject": subject, "title": title, "summary": short_sum})
                cnt += 1
            print(f"  arXiv [{subject}]: fetched {cnt} pedagogical papers")
            time.sleep(1.0)
        except Exception as exc:
            print(f"  arXiv [{subject}]: skipped ({exc})")

    if papers:
        ARXIV_CACHE_PATH.write_text(json.dumps(papers, ensure_ascii=True, indent=2), encoding="utf-8")
    return papers


def build_lecture_and_arxiv_rows(papers: List[Dict[str, str]]) -> Tuple[List[dict], List[dict], List[str]]:
    rng = random.Random(20261225)
    levels = ["student", "degree", "phd", "professor"]
    level_disp = {"student": "Student", "degree": "Degree", "phd": "PhD", "professor": "Professor"}

    all_rows: List[dict] = []
    pretrain_paras: List[str] = []

    # 1. Curated YouTube-class Physics lectures across all 4 depth tiers x multiple natural prompt phrasings
    for lec in YOUTUBE_CLASS_LECTURES:
        subj = lec["subject"]
        topic = lec["topic"]
        fact = lec["fact"]
        for lvl in levels:
            role = ROLE_PROMPTS[lvl]
            spoken_ans = clean_spoken_text(lec[lvl])
            pretrain_paras.append(
                f"Vana Physics Class ({level_disp[lvl]} level, {subj}) on {topic}: {spoken_ans}"
            )
            for q_tpl in LECTURE_PROMPTS:
                q = q_tpl.format(topic=topic)
                prompt = f"{role}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>"
                think = (
                    "<think>\n"
                    f"1. Persona=Vana ({level_disp[lvl]}), subject={subj}, style=youtube_physics_class.\n"
                    "2. Start with physical intuition, state the governing equation in clear spoken English, and highlight its physical meaning.\n"
                    "3. Keep phrasing warm, fluent, and free of markdown or emojis.\n"
                    "</think>\n"
                )
                all_rows.append(
                    {
                        "prompt": prompt,
                        "answer": think + spoken_ans,
                        "grounded": True,
                        "level": lvl,
                        "subject": subj,
                        "source": SOURCE_TAG,
                    }
                )

    # 2. Fetched open-access arXiv pedagogical Physics papers turned into Vana spoken class briefings
    openers = {
        "student": "Think of this paper as a clear classroom insight.",
        "degree": "Here is the core physics lesson from this pedagogical article.",
        "phd": "This physics education review clarifies an important conceptual structure.",
        "professor": "From a pedagogical research perspective, the central point is concise.",
    }
    for idx, p in enumerate(papers):
        subj = p["subject"]
        title = p["title"]
        summary = p["summary"]
        pretrain_paras.append(
            f"Vana Physics Paper Review ({subj}, arXiv {p['id']}): {title}. {summary}"
        )
        # Emit 2 level variants per paper so train+val stay balanced and rich
        chosen_lvls = [levels[idx % 4], levels[(idx + 2) % 4]]
        for lvl in chosen_lvls:
            role = ROLE_PROMPTS[lvl]
            q = ARXIV_PROMPTS[rng.randrange(len(ARXIV_PROMPTS))].format(title=title)
            fact_line = f"{title} (arXiv:{p['id']}): {summary}"
            prompt = f"{role}\n<|facts|>\n- {fact_line[:300]}\n<|q|>{q}\n<|a|>"
            spoken_body = f"{openers[lvl]} {summary}"
            if not spoken_body.endswith((".", "!", "?")):
                spoken_body += "."
            think = (
                "<think>\n"
                f"1. Persona=Vana ({level_disp[lvl]}), subject={subj}, source=arxiv:{p['id']}.\n"
                "2. Distill the retrieved pedagogical physics paper into smooth spoken classroom English.\n"
                "3. Stay strictly grounded in the abstract without inventing extra claims.\n"
                "</think>\n"
            )
            all_rows.append(
                {
                    "prompt": prompt,
                    "answer": think + spoken_body,
                    "grounded": True,
                    "level": lvl,
                    "subject": subj,
                    "source": SOURCE_TAG,
                }
            )

    rng.shuffle(all_rows)
    n_val = max(40, int(len(all_rows) * 0.08))
    return all_rows[n_val:], all_rows[:n_val], pretrain_paras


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


def append_pretrain_block(paras: List[str]) -> int:
    if not PRETRAIN_PATH.exists() or not paras:
        return 0
    existing = PRETRAIN_PATH.read_text(encoding="utf-8")
    if PRETRAIN_MARKER in existing:
        existing = existing.split("\n" + PRETRAIN_MARKER, 1)[0]
    with PRETRAIN_PATH.open("w", encoding="utf-8") as f:
        f.write(existing.rstrip() + "\n" + PRETRAIN_MARKER + "\n" + "\n".join(paras) + "\n")
    return len(paras)


def rebuild_colab_zip() -> float:
    required = [TRAIN_PATH, VAL_PATH, PRETRAIN_PATH, TOKENIZER_PATH]
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in required:
            assert p.exists(), f"Missing {p}"
            zf.write(p, arcname=p.name)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        assert zf.testzip() is None, "CRC verification failed on colab_physics_data.zip!"
    return ZIP_PATH.stat().st_size / (1024.0 * 1024.0)


def main() -> None:
    print("Fetching open-access pedagogical Physics papers from arXiv API...")
    papers = fetch_arxiv_pedagogical_papers(per_query=25)
    print(f"Total unique arXiv pedagogical Physics papers collected: {len(papers)}")

    tr_new, va_new, pre_paras = build_lecture_and_arxiv_rows(papers)

    base_train = load_jsonl_without_source(TRAIN_PATH, SOURCE_TAG)
    base_val = load_jsonl_without_source(VAL_PATH, SOURCE_TAG)

    all_train = base_train + tr_new
    all_val = base_val + va_new

    write_jsonl(TRAIN_PATH, all_train)
    write_jsonl(VAL_PATH, all_val)
    n_pre = append_pretrain_block(pre_paras)

    for name, rows in [("train.jsonl", all_train), ("val.jsonl", all_val)]:
        think_ok = sum(1 for r in rows if "<think>" in r["answer"] and "</think>" in r["answer"])
        emoji_cnt = sum(1 for r in rows if EMOJI_RE.search(r["prompt"] + r["answer"]))
        demo_cnt = sum(1 for r in rows if any(t in (r["prompt"] + r["answer"]).lower() for t in DEMO_TOKENS))
        lec_cnt = sum(1 for r in rows if r.get("source") == SOURCE_TAG)
        print(
            f"  {name}: total={len(rows):,} | vana_lectures_arxiv={lec_cnt:,} | "
            f"think={think_ok}/{len(rows)} | emojis={emoji_cnt} | demo={demo_cnt}"
        )

    zip_mb = rebuild_colab_zip()
    print(f"Updated pretrain_physics.txt with {n_pre:,} YouTube-class & arXiv Physics paragraphs.")
    print(f"Rebuilt & CRC-verified {ZIP_PATH} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
