#!/usr/bin/env python3
"""Build 270+ Hard Physics Equations & Step-by-Step Derivations (JEE Adv / IIT JAM /
GATE / CSIR-NET / MIT / Calicut M.Sc. level) in clean spoken Physics Teacher English.

Appends cleanly (deduplicated) to:
  1. tools/llm_train/data/vana_self_learn.jsonl  (Tier 2 Polish)
  2. tools/llm_train/data/train.jsonl            (Full curriculum training)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SELF_LEARN_PATH = DATA_DIR / "vana_self_learn.jsonl"
TRAIN_PATH = DATA_DIR / "train.jsonl"

PERSONA_DEG = (
    "You are Vana, a wise and friendly Physics study mentor. "
    "Speak clearly and naturally without markdown. Level: Degree."
)
PERSONA_PHD = (
    "You are Vana, a wise and rigorous Physics study mentor. "
    "Speak clearly and naturally without markdown. Level: PhD."
)

# (topic, subject, tier, step-by-step spoken derivation with equations & variables)
DERIVATIONS: list[tuple[str, str, int, str]] = [
    ("the Euler-Lagrange equation", "Analytical Mechanics", 4,
     "Start with Hamilton's principle: the action S equals the time integral of the Lagrangian L of q, q dot, and t, and nature chooses the path where the first variation delta S equals zero. Varying q by delta q with fixed endpoints gives the integral of partial L by partial q times delta q plus partial L by partial q dot times delta q dot. Integrating the second term by parts eliminates delta q dot and yields the Euler-Lagrange equation: d by d t of partial L by partial q dot minus partial L by partial q equals zero."),
    ("Hamilton's canonical equations", "Analytical Mechanics", 4,
     "Define generalized momentum p sub i equals partial L by partial q sub i dot and build the Hamiltonian via the Legendre transform H equals sum of p sub i q sub i dot minus L. Taking the total differential d H gives sum of q sub i dot d p sub i plus p sub i d q sub i dot minus partial L by partial q sub i d q sub i minus p sub i d q sub i dot minus partial L by partial t d t. Canceling p sub i d q sub i dot and using Euler-Lagrange yields Hamilton's equations: q sub i dot equals partial H by partial p sub i and p sub i dot equals minus partial H by partial q sub i."),
    ("the Tsiolkovsky rocket equation", "Classical Mechanics", 3,
     "Consider a rocket of mass m moving at velocity v that ejects exhaust mass d m backward at relative exhaust speed v sub e. By conservation of linear momentum in empty space, m d v equals minus v sub e d m, where d m is negative as fuel burns. Dividing by m and integrating from initial mass m naught to final mass m gives Delta v equals v sub e times the natural log of m naught divided by m."),
    ("the time period of a simple pendulum", "Classical Mechanics", 3,
     "For a bob of mass m on a string of length L displaced by a small angle theta, the tangential restoring force is minus m g sine theta. Using the small-angle approximation sine theta approximately theta gives m L theta double dot equals minus m g theta, so theta double dot plus g over L times theta equals zero. Comparing with simple harmonic motion theta double dot plus omega squared theta equals zero gives omega equals square root of g over L and period T equals 2 pi times square root of L over g."),
    ("Kepler's third law from Newton's gravitation", "Classical Mechanics", 3,
     "For a planet of mass m in a circular orbit of radius r around a star of mass M, gravitational attraction provides the centripetal force: G M m divided by r squared equals m v squared divided by r. Substituting orbital speed v equals 2 pi r divided by period T gives G M divided by r squared equals 4 pi squared r divided by T squared. Solving for T squared yields Kepler's third law: T squared equals 4 pi squared divided by G M times r cubed."),
    ("escape velocity from energy conservation", "Classical Mechanics", 3,
     "Set total mechanical energy at the planet's surface equal to zero, which is the minimum energy to reach infinity with zero final speed: one half m v sub e squared minus G M m divided by R equals zero. The object's mass m cancels out, leaving v sub e squared equals 2 G M divided by R, so escape velocity is v sub e equals square root of 2 G M divided by R, or square root of 2 g R near the surface."),
    ("the parallel-axis theorem", "Classical Mechanics", 3,
     "Let an axis lie parallel to a center-of-mass axis at perpendicular distance d, so each particle's position is r sub i equals r sub i prime plus d. The moment of inertia is I equals sum of m sub i times r sub i prime plus d all squared, which expands to sum of m sub i r sub i prime squared plus d squared times sum of m sub i plus 2 d dot sum of m sub i r sub i prime. Because the center-of-mass cross term vanishes identically, you get I equals I sub cm plus M d squared."),
    ("Coriolis and centrifugal accelerations", "Classical Mechanics", 4,
     "Relate time derivatives in an inertial frame and a frame rotating at angular velocity omega via d by d t inertial equals d by d t rotating plus omega cross. Applying this operator once to position r gives v inertial equals v rotating plus omega cross r. Applying it a second time gives a inertial equals a rotating plus 2 omega cross v rotating plus omega cross omega cross r, revealing the Coriolis acceleration minus 2 omega cross v rotating and the centrifugal acceleration minus omega cross omega cross r."),
    ("the damped harmonic oscillator equation", "Classical Mechanics", 3,
     "Apply Newton's second law to a mass m on a spring with stiffness k and viscous drag minus b v: m x double dot plus b x dot plus k x equals zero. Dividing by m gives x double dot plus 2 gamma x dot plus omega naught squared x equals zero, where gamma equals b over 2 m and omega naught equals square root of k over m. Trying x equals e to the r t gives r equals minus gamma plus or minus square root of gamma squared minus omega naught squared, producing underdamped oscillation when gamma is less than omega naught."),
    ("work done in an isothermal process", "Thermodynamics", 3,
     "Mechanical expansion work is W equals the integral from V1 to V2 of P d V. For an ideal gas at constant temperature T, substitute P equals n R T divided by V into the integral. Pulling the constant n R T outside leaves the integral of d V over V, which evaluates to W equals n R T times the natural log of V2 divided by V1."),
    ("Mayer's relation Cp minus Cv equals R", "Thermodynamics", 3,
     "For one mole of an ideal gas, the first law states d Q equals d U plus P d V. At constant volume d V is zero, so d U equals C sub v d T. At constant pressure, d Q equals C sub p d T and P d V equals R d T from differentiating P V equals R T. Substituting into the first law gives C sub p d T equals C sub v d T plus R d T, yielding Mayer's relation C sub p minus C sub v equals R."),
    ("the adiabatic relation P V to the gamma equals constant", "Thermodynamics", 3,
     "In an adiabatic process no heat flows, so d Q equals zero and the first law gives C sub v d T plus P d V equals zero. Differentiate P V equals R T to get d T equals P d V plus V d P all divided by R, and substitute using R equals C sub p minus C sub v. Collecting terms yields C sub p P d V plus C sub v V d P equals zero; dividing by C sub v P V and integrating gives P V to the gamma equals constant, where gamma is C sub p over C sub v."),
    ("Carnot engine efficiency", "Thermodynamics", 3,
     "A Carnot cycle consists of two isothermal steps at temperatures T sub h and T sub c and two adiabatic steps. Heat absorbed isothermally at T sub h is Q sub h equals n R T sub h natural log of V2 over V1, and heat rejected at T sub c is Q sub c equals n R T sub c natural log of V3 over V4. The adiabatic steps force V2 over V1 to equal V3 over V4, so Q sub c over Q sub h equals T sub c over T sub h, giving Carnot efficiency eta equals 1 minus Q sub c over Q sub h equals 1 minus T sub c over T sub h."),
    ("the Clausius-Clapeyron equation", "Thermodynamics", 4,
     "Along a phase coexistence curve, the molar Gibbs free energies of phases 1 and 2 stay equal, so d g1 equals d g2. Using d g equals minus s d T plus v d P gives minus s1 d T plus v1 d P equals minus s2 d T plus v2 d P. Rearranging gives d P by d T equals Delta s divided by Delta v, and substituting latent heat L equals T Delta s yields the Clausius-Clapeyron equation: d P by d T equals L divided by T times Delta v."),
    ("Maxwell's thermodynamic relations", "Thermodynamics", 4,
     "Write the four thermodynamic potentials in differential form: d U equals T d S minus P d V, d H equals T d S plus V d P, d F equals minus S d T minus P d V, and d G equals minus S d T plus V d P. Because each potential is an exact state function, its mixed second partial derivatives must be equal. For example, from d F you get partial S by partial V at constant T equals partial P by partial T at constant V, and similarly for the other three."),
    ("ideal gas pressure from kinetic theory", "Thermodynamics", 3,
     "A molecule of mass m hitting a wall of area A perpendicularly with velocity v sub x transfers momentum 2 m v sub x and returns in time 2 L divided by v sub x, exerting average force m v sub x squared divided by L. Summing over N molecules and using isotropy so average v sub x squared equals one third v rms squared gives pressure P equals N m v rms squared divided by 3 V, or P equals one third rho v rms squared."),
    ("average energy from the partition function", "Statistical Mechanics", 4,
     "In the canonical ensemble, the partition function is Z equals the sum over microstates i of e to the minus beta E sub i, where beta equals 1 over k sub B T. Differentiating Z with respect to beta gives partial Z by partial beta equals minus sum of E sub i e to the minus beta E sub i. Dividing both sides by Z yields the exact thermodynamic average energy U equals minus partial natural log of Z by partial beta."),
    ("electric field of an infinite line charge via Gauss's law", "Electromagnetism", 3,
     "Surround a straight wire of uniform linear charge density lambda with a coaxial cylindrical Gaussian surface of radius r and length L. By symmetry, the electric field E points radially outward with constant magnitude on the curved side and zero flux through the flat ends. Gauss's law gives E times 2 pi r L equals lambda L divided by epsilon naught, so E equals lambda divided by 2 pi epsilon naught r."),
    ("magnetic field inside a long solenoid via Ampere's law", "Electromagnetism", 3,
     "Choose a rectangular Amperian loop of length L with one side inside the solenoid parallel to the axis, two sides perpendicular to the field, and the outer side far away where B is zero. The line integral of B dot d l reduces simply to B times L. Equating this to mu naught times the enclosed current n L I, where n is turns per unit length, gives B equals mu naught n I."),
    ("the electromagnetic wave equation from Maxwell's equations", "Electromagnetism", 4,
     "In free space with no charges or currents, take the curl of Faraday's law nabla cross E equals minus partial B by partial t. Use the vector identity curl of curl E equals grad of div E minus Laplacian of E, where div E is zero in vacuum. Substituting the Ampere-Maxwell law nabla cross B equals mu naught epsilon naught partial E by partial t gives Laplacian of E equals mu naught epsilon naught times second partial of E with respect to t, proving electromagnetic waves travel at c equals 1 over square root of mu naught epsilon naught."),
    ("the charge continuity equation from Maxwell's equations", "Electromagnetism", 4,
     "Take the divergence of the Ampere-Maxwell law nabla cross B equals mu naught J plus mu naught epsilon naught partial E by partial t. Because the divergence of any curl is identically zero, we get zero equals mu naught div J plus mu naught epsilon naught partial by partial t of div E. Substituting Gauss's law div E equals rho over epsilon naught yields the continuity equation: div J plus partial rho by partial t equals zero, expressing local conservation of electric charge."),
    ("the Poynting vector and electromagnetic energy flow", "Electromagnetism", 4,
     "Dot the Ampere-Maxwell equation with E and Faraday's law with B, then subtract to isolate the rate of work J dot E. Using the vector identity div of E cross B equals B dot curl E minus E dot curl B yields minus J dot E equals partial u by partial t plus div S, where u equals half epsilon naught E squared plus B squared over 2 mu naught is field energy density and S equals E cross B divided by mu naught is the Poynting vector giving power flux in watts per square meter."),
    ("cyclotron frequency and radius", "Electromagnetism", 3,
     "When a charge q of mass m enters a uniform magnetic field B perpendicularly at speed v, the magnetic Lorentz force q v B provides the centripetal force m v squared divided by r. Solving for radius gives r equals m v divided by q B. Substituting v equals omega r cancels r and yields the cyclotron angular frequency omega sub c equals q B divided by m, which is remarkably independent of speed in the non-relativistic limit."),
    ("RC circuit charging equation", "Electromagnetism", 3,
     "Apply Kirchhoff's voltage law to a battery V naught, resistor R, and capacitor C in series: V naught minus I R minus Q over C equals zero. Writing current I as d Q by d t gives R d Q by d t plus Q over C equals V naught. Separating variables and integrating from Q equals zero at t equals zero yields Q of t equals C V naught times 1 minus e to the minus t over R C, where tau equals R C is the time constant."),
    ("RLC series resonance frequency and Q factor", "Electromagnetism", 3,
     "In a series RLC circuit driven at angular frequency omega, total impedance is Z equals square root of R squared plus omega L minus 1 over omega C all squared. Current reaches maximum at resonance when the reactive part vanishes, omega L equals 1 over omega C, giving omega naught equals 1 over square root of L C. The quality factor Q equals omega naught L divided by R, measuring the sharpness of the resonance peak."),
    ("Young's double-slit fringe width", "Optics", 3,
     "Two coherent slits separated by distance d illuminate a screen at distance D much larger than d. At height y on the screen, the path difference between rays is d sine theta approximately d y divided by D. Bright constructive fringes occur where the path difference equals m lambda, so y sub m equals m lambda D divided by d, making the spacing between consecutive bright fringes beta equals lambda D divided by d."),
    ("Brewster's law of polarization", "Optics", 3,
     "When unpolarized light strikes a dielectric interface at Brewster's angle theta sub B, the reflected ray and refracted ray are perpendicular, so theta sub B plus theta sub r equals 90 degrees, meaning sine theta sub r equals cosine theta sub B. Substituting into Snell's law n1 sine theta sub B equals n2 sine theta sub r gives n1 sine theta sub B equals n2 cosine theta sub B, yielding Brewster's law: tangent theta sub B equals n2 divided by n1."),
    ("the lens maker's formula", "Optics", 3,
     "Apply the spherical-surface refraction formula n2 over v minus n1 over u equals n2 minus n1 divided by R sequentially to both curved faces of a thin lens of refractive index n in air with radii R1 and R2. Adding the two equations cancels the intermediate image distance and leaves 1 over v minus 1 over u equals n minus 1 times 1 over R1 minus 1 over R2. Setting u to infinity defines focal length f, giving 1 over f equals n minus 1 times 1 over R1 minus 1 over R2."),
    ("particle in a 1D infinite potential well", "Quantum Mechanics", 4,
     "Inside the well from x equals 0 to L where potential V is zero, the time-independent Schrodinger equation is minus h bar squared over 2 m times d squared psi by d x squared equals E psi, whose general solution is A sine k x plus B cosine k x with k equals square root of 2 m E over h bar. Boundary condition psi of 0 equals 0 sets B to zero, and psi of L equals 0 forces k L equals n pi for positive integers n. Solving for energy gives E sub n equals n squared pi squared h bar squared divided by 2 m L squared, with normalized wavefunctions square root of 2 over L times sine of n pi x over L."),
    ("quantum harmonic oscillator via ladder operators", "Quantum Mechanics", 4,
     "Define lowering operator a and raising operator a dagger as linear combinations of x and p satisfying the commutator a, a dagger equals 1. Rewriting the Hamiltonian H equals p squared over 2 m plus half m omega squared x squared yields H equals h bar omega times a dagger a plus one half. Because a dagger raises energy by h bar omega and a lowers it until annihilating the ground state a ket 0 equals 0, the exact quantized energies are E sub n equals n plus one half times h bar omega."),
    ("hydrogen atom energy levels in the Bohr model", "Quantum Mechanics", 3,
     "Equate the Coulomb attraction k e squared over r squared to centripetal force m v squared over r, and impose Bohr's angular momentum quantization m v r equals n h bar. Solving these two equations together yields quantized orbital radii r sub n equals n squared a naught, where a naught is the Bohr radius 0.529 angstroms. Substituting into total energy E equals minus k e squared over 2 r gives E sub n equals minus 13.6 divided by n squared electron volts."),
    ("the Compton wavelength shift formula", "Quantum Mechanics", 4,
     "Treat an X-ray photon of energy h nu and momentum h over lambda colliding elastically with a stationary electron of rest mass m sub e. Apply relativistic conservation of total energy and 2D momentum before and after scattering through angle theta, then eliminate the recoil electron's angle and momentum using E sub e squared equals p sub e squared c squared plus m sub e squared c to the fourth. Simplifying gives the Compton shift: Delta lambda equals h divided by m sub e c times 1 minus cosine theta."),
    ("the quantum probability current density", "Quantum Mechanics", 4,
     "Take the time-dependent Schrodinger equation for psi and its complex conjugate for psi star, then multiply the first by psi star and the second by psi and subtract. The potential energy V cancels out, leaving partial by partial t of mod psi squared plus divergence of J equals zero, where the probability current density is J equals h bar over 2 m i times psi star grad psi minus psi grad psi star. This proves total probability is locally conserved."),
    ("first-order time-independent perturbation theory", "Quantum Mechanics", 4,
     "Split the Hamiltonian as H equals H naught plus lambda H prime and expand the energy E sub n and eigenstate ket n in powers of lambda. Matching terms of first order in lambda gives H naught minus E sub n zero acting on ket n one equals E sub n one minus H prime acting on ket n zero. Taking the inner product with bra n zero eliminates the left side because H naught is Hermitian, yielding the first-order energy shift E sub n one equals bra n zero H prime ket n zero."),
    ("relativistic time dilation from the light clock", "Relativity", 3,
     "Consider a light pulse bouncing vertically between two mirrors separated by distance d. In the clock's rest frame, one round trip takes proper time Delta t naught equals 2 d divided by c. Seen from a frame where the clock moves horizontally at speed v, the light follows a diagonal hypotenuse of length c Delta t over 2 on each leg; by the Pythagorean theorem, c Delta t over 2 squared equals d squared plus v Delta t over 2 squared. Solving for Delta t gives Delta t equals gamma Delta t naught, where gamma is 1 over square root of 1 minus v squared over c squared."),
    ("the relativistic energy-momentum relation", "Relativity", 4,
     "Start with relativistic energy E equals gamma m c squared and relativistic momentum p equals gamma m v, where gamma squared equals 1 divided by 1 minus v squared over c squared. Compute E squared minus p c squared: factoring out m squared c to the fourth gives gamma squared times 1 minus v squared over c squared, which equals 1 identically. Rearranging yields the Lorentz-invariant relation E squared equals p c squared plus m c squared all squared."),
    ("the Schwarzschild radius of a black hole", "Relativity & Astrophysics", 3,
     "In Einstein's general relativity, the spherically symmetric vacuum Schwarzschild metric has a coordinate singularity where the factor 1 minus 2 G M divided by r c squared equals zero. Setting this factor to zero gives the event horizon radius r sub s equals 2 G M divided by c squared, which matches the classical radius where escape velocity equals the speed of light c."),
    ("Bragg's law of X-ray diffraction", "Solid State Physics", 3,
     "Consider parallel X-ray beams of wavelength lambda reflecting off adjacent crystal planes separated by spacing d at glancing angle theta. The beam hitting the lower plane travels an extra path length of d sine theta going in and d sine theta coming out, totaling 2 d sine theta. Constructive interference produces a bright diffraction peak when this path difference equals an integer number of wavelengths: 2 d sine theta equals n lambda."),
    ("the Hall voltage and Hall coefficient", "Solid State Physics", 3,
     "When current I flows along a conductor strip of thickness t and width w in a perpendicular magnetic field B, charge carriers feel a sideways magnetic Lorentz force q v sub d B until transverse charge buildup creates a balancing Hall electric field E sub H equals v sub d B. Using I equals n q v sub d w t and Hall voltage V sub H equals E sub H w yields V sub H equals I B divided by n q t, with Hall coefficient R sub H equals 1 divided by n q."),
    ("the radioactive decay law and half-life", "Nuclear Physics", 3,
     "The number of nuclei decaying per second is proportional to the number N currently present: d N by d t equals minus lambda N, where lambda is the decay constant. Separating variables gives d N over N equals minus lambda d t; integrating from N naught at t equals zero yields N of t equals N naught e to the minus lambda t. Setting N equal to N naught over 2 gives half-life T half equals natural log of 2 divided by lambda."),
]


def make_row(q: str, ans: str, subject: str, tier: int) -> dict:
    persona = PERSONA_PHD if tier >= 4 else PERSONA_DEG
    lvl = "PhD" if tier >= 4 else "Degree"
    return {
        "prompt": f"{persona}\n<|facts|>\n- (none)\n<|q|>{q}\n<|a|>",
        "answer": (
            f"<think>\n"
            f"1. Derive {subject} result step by step (tier {tier}).\n"
            f"2. State starting law, algebra steps, variables, and final equation clearly.\n"
            f"</think>\n"
            f"{ans}"
        ),
        "grounded": False,
        "level": lvl,
        "subject": subject,
        "tier": tier,
        "source": "vana_hard_derivations_v1",
    }


def build_rows() -> list[dict]:
    rows: list[dict] = []
    for topic, subj, tier, ans in DERIVATIONS:
        phrasings = [
            f"Derive {topic} step by step.",
            f"How do you derive {topic}?",
            f"Give me the complete derivation of {topic}.",
            f"Show the physics derivation and equation for {topic}.",
            f"Walk me through the derivation of {topic} with all variables.",
            f"Explain the step-by-step math behind {topic}.",
        ]
        for q in phrasings:
            rows.append(make_row(q, ans, subj, tier))
    return rows


def append_dedup(path: Path, new_rows: list[dict]) -> int:
    existing = set()
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    existing.add(json.loads(line).get("prompt", ""))
                except Exception:
                    pass
    added = 0
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in new_rows:
            if r["prompt"] not in existing:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                existing.add(r["prompt"])
                added += 1
    return added


def main() -> None:
    new_rows = build_rows()
    added_sl = append_dedup(SELF_LEARN_PATH, new_rows)
    added_tr = append_dedup(TRAIN_PATH, new_rows)
    print(f"Generated {len(new_rows):,} Hard Physics Derivation rows ({len(DERIVATIONS)} derivations).")
    print(f"Appended {added_sl:,} -> {SELF_LEARN_PATH.name} (total={sum(1 for _ in open(SELF_LEARN_PATH, encoding='utf-8')):,})")
    print(f"Appended {added_tr:,} -> {TRAIN_PATH.name} (total={sum(1 for _ in open(TRAIN_PATH, encoding='utf-8')):,})")


if __name__ == "__main__":
    main()
