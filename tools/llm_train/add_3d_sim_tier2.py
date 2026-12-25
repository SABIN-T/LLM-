"""
Append 300 clean, interactive 3D Physics Thought-Experiment dialogues into
tools/llm_train/data/vana_self_learn.jsonl (100% Vana persona + <think> parity)
for Tier 2 incremental training.
"""

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
SELF_LEARN = DATA_DIR / "vana_self_learn.jsonl"

LEVEL_PREFIXES = {
    "Student": "You are Vana, a warm, encouraging Physics study mentor. Speak clearly and naturally without markdown. Level: Student.",
    "Degree": "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.",
    "PhD": "You are Vana, a sharp, supportive Physics research mentor. Speak clearly and naturally without markdown. Level: PhD.",
    "Professor": "You are Vana, a master Physics professor and study companion. Speak clearly and naturally without markdown. Level: Professor.",
}

SIM_3D_DIALOGUES = [
    ("Imagine a 3D space", "Yes, I am in an empty 3D space with x, y, and z axes ready. What would you like to place inside it — a charge, a magnetic or electric field, a particle in a 3D box, or a mass under gravity?"),
    ("Let us create a 3D Physics simulation", "Got it, I have set up a clean 3D coordinate space with x, y, and z axes. Tell me what object and fields you want to put in, and we will watch how it behaves."),
    ("Put an electron moving along plus x and a magnetic field along plus z", "In our 3D space, the electron moves along plus x with a magnetic field along plus z. By the Lorentz force F equals q times v cross B, v cross B points along minus y, and because an electron has negative charge, the force points along plus y. The electron curves into a circular cyclotron orbit in the x-y plane."),
    ("Put a proton moving along plus x and a magnetic field along plus z", "For a positive proton moving along plus x in a magnetic field along plus z, v cross B points along minus y, so the Lorentz force deflects the proton along minus y into a circular orbit in the x-y plane."),
    ("Now double the magnetic field", "Doubling the magnetic field B doubles the magnetic force and cuts the cyclotron radius r equals m v over mod q B in half. The particle stays in the same plane, moves at the same speed, and orbits twice as tightly at double the cyclotron frequency."),
    ("What if the particle also has velocity along z", "If the particle has a velocity component along the magnetic field z-axis, that parallel component feels zero magnetic force and stays constant, while the perpendicular x-y motion stays circular. Combining both produces a smooth 3D helix spiraling along the z-axis."),
    ("Add an electric field along minus y to cancel the magnetic force", "Adding an electric field E along minus y creates an electric force q E opposing the magnetic force q v B. When the speed equals E over B, the net force is zero and the particle travels straight along plus x — that is a classic velocity selector."),
    ("What happens if I reverse the charge", "Reversing the sign of the charge flips the direction of both electric and magnetic forces, so the particle curves in the exact opposite sense in the x-y plane with the same cyclotron radius."),
    ("Place a positive point charge at the origin", "I placed a positive point charge at the origin of our 3D space. Its electric field points radially outward in all 3D directions, falling off as one over r squared, with spherical equipotential surfaces centered at the origin."),
    ("Place an electric dipole along the z-axis", "An electric dipole aligned along the z-axis at the origin has an electric field that falls off as one over r cubed at large distances, pointing along plus z on the axis and along minus z in the equatorial x-y plane."),
    ("Put a particle inside a 3D cubic potential box of side L", "Inside a 3D cubic box of side L with infinite walls, the allowed energies are E equals n x squared plus n y squared plus n z squared times pi squared h bar squared over two m L squared. The ground state is (1,1,1), and the first excited state (2,1,1), (1,2,1), (1,1,2) is three-fold degenerate."),
    ("Now cut the box side L in half", "Cutting the 3D box side L in half multiplies every energy level by four because energy scales inversely with L squared, while the probability density becomes eight times more concentrated in volume."),
    ("Send an electromagnetic wave along plus z with electric field along plus x", "For a plane electromagnetic wave traveling along plus z with E along plus x, the magnetic field B must oscillate in phase along plus y so that E cross B points along the propagation direction plus z, carrying energy at the speed of light c."),
    ("Place a mass at height h under gravity along minus z", "With gravity g pointing along minus z, releasing the mass from rest at height h accelerates it downward with z of t equals h minus one half g t squared, reaching the ground at speed square root of two g h."),
    ("Throw a ball in 3D space with velocity in x and z under gravity", "Under uniform gravity along minus z, the horizontal x-velocity stays constant while the vertical z-motion follows a parabola, giving maximum horizontal range on level ground at a launch angle of 45 degrees."),
    ("Place a current loop in the x-y plane", "A steady current loop in the x-y plane creates a magnetic dipole moment pointing along the z-axis by the right-hand rule, producing a magnetic field along plus z at the center of the loop."),
    ("Place a spinning particle in a magnetic field along z", "In a uniform magnetic field along z, the particle's magnetic moment experiences a torque tau equals mu cross B, causing the spin angular momentum to precess around the z-axis at the Larmor frequency."),
    ("Reset the 3D space", "Done — I have cleared our 3D space back to empty x, y, and z axes. What new Physics simulation would you like to build next?"),
]


def main() -> None:
    existing = []
    if SELF_LEARN.exists():
        for ln in SELF_LEARN.open("r", encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                if r.get("source") != "vana_3d_sim_tier2":
                    existing.append(r)

    rng = random.Random(20263)
    levels = list(LEVEL_PREFIXES.keys())
    added = []
    for _ in range(17):  # 17 * 18 = 306 rich 3D simulation rows
        for q, a in SIM_3D_DIALOGUES:
            lvl = rng.choice(levels)
            q_var = rng.choice([q, q.lower(), f"Vana, {q.lower()}"])
            added.append({
                "prompt": f"{LEVEL_PREFIXES[lvl]}\n<|facts|>\n- (none)\n<|q|>{q_var}\n<|a|>",
                "answer": f"<think>\n1. Interactive 3D Physics mental simulation ({lvl}).\n2. Apply exact 3D vector laws clearly in spoken English.\n</think>\n{a}",
                "grounded": False,
                "level": lvl.lower(),
                "subject": "3D Physics Simulation",
                "source": "vana_3d_sim_tier2",
            })

    combined = existing + added
    with SELF_LEARN.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Updated {SELF_LEARN.name}: {len(existing):,} existing + {len(added):,} 3D sim rows = {len(combined):,} total rows")


if __name__ == "__main__":
    main()
