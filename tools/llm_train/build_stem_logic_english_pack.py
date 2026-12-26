#!/usr/bin/env python3
"""Build a compact, ultra-clean SmolLM/Phi-style Reasoning, English, Logic,
Mathematics, Chemistry, Biology, CS/AI, and Social Science foundations pack
for Vana (keeping >94% of Vana's 30K+ dataset strictly Physics-focused).

Inspired by open-source small-LM curricula used by Ollama/Phi/SmolLM/Grok-style
distillation (HuggingFaceTB/smollm-corpus, FineWeb-Edu, SciQ, GSM8K, ARC):
- Direct, concise, human-spoken answers (zero filler, zero robotic openers).
- Answers exactly what was asked.

Appends cleanly (deduplicated) to:
  1. tools/llm_train/data/vana_self_learn.jsonl  (used by Tier 2 Polish Cell 6)
  2. tools/llm_train/data/train.jsonl            (used by full 4-stage training)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SELF_LEARN_PATH = DATA_DIR / "vana_self_learn.jsonl"
TRAIN_PATH = DATA_DIR / "train.jsonl"

PERSONA_PREFIX = (
    "You are Vana, a wise and friendly Physics study mentor. "
    "Speak clearly and naturally without markdown. Level: Student."
)

# (concept, subject, crisp human-spoken answer)
MULTI_SUBJECT_CONCEPTS: list[tuple[str, str, str]] = [
    # --- LOGIC, CRITICAL THINKING & CLEAR ENGLISH ---
    ("deductive reasoning", "Logic",
     "Deductive reasoning starts from general rules that are known to be true and reaches a guaranteed specific conclusion. For example, if all metals conduct electricity and copper is a metal, then copper must conduct electricity."),
    ("inductive reasoning", "Logic",
     "Inductive reasoning draws a likely general rule from repeated specific observations. For example, observing that the sun has risen in the east every day leads to the general conclusion that it rises in the east."),
    ("the scientific method", "Logic & Science",
     "The scientific method is a step-by-step way to test ideas against reality: observe a phenomenon, form a testable hypothesis, run controlled experiments to gather data, analyze the results, and refine or reject the hypothesis based on evidence."),
    ("correlation versus causation", "Logic",
     "Correlation means two things tend to change together, while causation means one directly makes the other happen. Ice cream sales and sunburns rise together in summer, but hot weather causes both; ice cream does not cause sunburns."),
    ("Occam's razor", "Logic",
     "Occam's razor is the problem-solving principle that when two explanations fit the exact same evidence equally well, the simpler explanation with fewer unnecessary assumptions is usually the better one to test first."),
    ("a syllogism", "Logic",
     "A syllogism is a logical argument with two premises and a conclusion that follows from them. If premise A implies B and B implies C, then A logically implies C."),

    # --- MATHEMATICS ---
    ("calculus", "Mathematics",
     "Calculus is the branch of mathematics that studies continuous change. Differential calculus finds instantaneous rates of change and slopes using derivatives, while integral calculus finds accumulated totals and areas under curves using integrals."),
    ("a derivative", "Mathematics",
     "A derivative measures the instantaneous rate of change of a function with respect to a variable, equal to the slope of the tangent line at a point. In physics, velocity is the derivative of position with respect to time."),
    ("an integral", "Mathematics",
     "An integral adds up infinitely many tiny slices to find a total accumulated quantity, such as the area under a curve. In physics, displacement is the integral of velocity over time, and work is the integral of force over distance."),
    ("the Pythagorean theorem", "Mathematics",
     "The Pythagorean theorem states that in any right-angled triangle, the square of the hypotenuse c equals the sum of the squares of the other two sides: a squared plus b squared equals c squared."),
    ("a logarithm", "Mathematics",
     "A logarithm is the inverse of exponentiation: log base b of x asks what power you must raise b to in order to get x. For example, log base 10 of 1,000 is 3 because 10 cubed equals 1,000."),
    ("a matrix", "Mathematics",
     "A matrix is a rectangular grid of numbers arranged in rows and columns used to represent linear transformations, solve systems of equations, and describe quantum operators and 3D rotations."),
    ("probability", "Mathematics",
     "Probability measures how likely an event is to happen on a scale from 0 for impossible to 1 for certain, equal to the number of favorable outcomes divided by the total number of equally likely outcomes."),
    ("a vector", "Mathematics",
     "A vector is a mathematical quantity that has both magnitude and direction, such as velocity, force, or electric field. Unlike a scalar, adding two vectors depends on the angle between them."),
    ("trigonometry", "Mathematics",
     "Trigonometry studies the relationships between the angles and side lengths of triangles using sine, cosine, and tangent. In a right triangle, sine is opposite over hypotenuse, cosine is adjacent over hypotenuse, and tangent is opposite over adjacent."),
    ("complex numbers", "Mathematics",
     "A complex number has the form a plus b i, where a is the real part, b is the imaginary part, and i is the square root of minus one. Complex numbers are essential in alternating-current circuits, waves, and quantum mechanics."),
    ("Euler's identity", "Mathematics",
     "Euler's identity states that e to the i pi plus 1 equals 0, linking five fundamental mathematical constants in one equation. It comes from Euler's formula e to the i theta equals cosine theta plus i sine theta."),
    ("prime numbers", "Mathematics",
     "A prime number is a whole number greater than 1 whose only whole-number divisors are 1 and itself, such as 2, 3, 5, 7, 11, and 13. Every whole number greater than 1 can be factored uniquely into prime numbers."),

    # --- CHEMISTRY ---
    ("chemistry", "Chemistry",
     "Chemistry is the science of matter's composition, structure, properties, and how atoms rearrange during chemical reactions to form new substances."),
    ("the periodic table", "Chemistry",
     "The periodic table organizes all chemical elements in order of increasing atomic number, which is the number of protons. Elements in the same vertical column share the same number of outer valence electrons and therefore have similar chemical behavior."),
    ("chemical bonding", "Chemistry",
     "Chemical bonds hold atoms together so they achieve lower energy and stable outer electron shells. Ionic bonds transfer electrons between metals and non-metals, covalent bonds share electron pairs between non-metals, and metallic bonds pool free electrons across metal ions."),
    ("pH", "Chemistry",
     "pH measures how acidic or basic a water solution is on a scale typically from 0 to 14, defined as minus log base 10 of hydrogen ion concentration. Pure neutral water has pH 7, acids are below 7, and bases are above 7."),
    ("a mole in chemistry", "Chemistry",
     "A mole is the SI unit for amount of substance, containing exactly Avogadro's number of particles, 6.022 times 10 to the 23 atoms, ions, or molecules. One mole of any substance has a mass in grams equal to its atomic or molecular mass."),
    ("oxidation and reduction", "Chemistry",
     "Oxidation is the loss of electrons and reduction is the gain of electrons, remembered by the phrase OIL RIG. Because lost electrons must go somewhere, oxidation and reduction always happen together in redox reactions."),
    ("a catalyst", "Chemistry",
     "A catalyst speeds up a chemical reaction by providing an alternative pathway with a lower activation energy, without being consumed in the overall reaction. Enzymes are biological catalysts inside living cells."),
    ("electrolysis", "Chemistry",
     "Electrolysis uses direct electric current to drive a non-spontaneous chemical reaction, such as splitting water into hydrogen gas at the cathode and oxygen gas at the anode."),

    # --- BIOLOGY ---
    ("biology", "Biology",
     "Biology is the scientific study of living organisms, covering how cells function, how genes pass traits across generations, how organisms obtain energy, and how species evolve and interact in ecosystems."),
    ("photosynthesis", "Biology",
     "Photosynthesis is the process by which green plants, algae, and some bacteria use sunlight, water, and carbon dioxide inside chloroplasts to make glucose sugar for energy and release oxygen gas into the air."),
    ("cellular respiration", "Biology",
     "Cellular respiration is the process inside mitochondria where cells break down glucose using oxygen to release usable chemical energy stored in ATP molecules, producing carbon dioxide and water as byproducts."),
    ("DNA", "Biology",
     "DNA, deoxyribonucleic acid, is a double-helix molecule inside cells that stores the genetic instructions for building and running a living organism using four chemical bases: adenine, thymine, cytosine, and guanine."),
    ("a cell", "Biology",
     "A cell is the basic structural and functional unit of all living organisms. Prokaryotic cells like bacteria lack a nucleus, while eukaryotic cells in plants and animals have a membrane-bound nucleus and specialized organelles."),
    ("mitosis and meiosis", "Biology",
     "Mitosis divides one cell into two genetically identical daughter cells for growth and repair. Meiosis divides a cell into four genetically unique gametes with half the chromosome count for sexual reproduction."),
    ("evolution by natural selection", "Biology",
     "Evolution by natural selection, proposed by Charles Darwin, explains how populations change over generations: individuals with heritable traits better suited to their environment survive and reproduce more, making those helpful traits more common."),
    ("the human nervous system", "Biology",
     "The nervous system is the body's fast electrical and chemical communication network, made of the brain, spinal cord, and peripheral nerves. Specialized cells called neurons transmit rapid electrical impulses called action potentials."),

    # --- COMPUTER SCIENCE & AI ---
    ("artificial intelligence", "Computer Science",
     "Artificial intelligence is the branch of computer science focused on building systems that can learn patterns, reason, understand language, and solve problems that normally require human intelligence. Modern AI relies heavily on neural networks trained on data."),
    ("a neural network", "Computer Science",
     "A neural network is a mathematical model made of interconnected layers of weighted numbers inspired loosely by neurons in the brain. During training, it adjusts those weights using backpropagation and gradient descent to minimize prediction errors."),
    ("an algorithm", "Computer Science",
     "An algorithm is a clear, finite, step-by-step set of instructions for solving a problem or performing a calculation, such as sorting a list or finding the shortest route on a map."),
    ("binary code", "Computer Science",
     "Binary is a base-2 number system using only the digits 0 and 1, matching the off and on states of microscopic transistors inside a computer processor."),

    # --- SOCIAL SCIENCE, HISTORY & GEOGRAPHY ---
    ("democracy", "Social Science",
     "Democracy is a system of government in which political power belongs to the people, who choose their leaders and shape laws through free and fair elections, protected by constitutional rights and the rule of law."),
    ("the constitution", "Social Science",
     "A constitution is the supreme legal document of a country that defines the structure of government, divides powers among the legislature, executive, and judiciary, and guarantees fundamental rights to citizens."),
    ("supply and demand", "Economics",
     "Supply is how much of a good sellers offer at a given price, and demand is how much buyers want to purchase. When demand rises above supply, prices tend to rise; when supply exceeds demand, prices tend to fall toward an equilibrium."),
    ("inflation", "Economics",
     "Inflation is the sustained rise in the general price level of goods and services over time, which reduces the purchasing power of each unit of currency."),
    ("climate change", "Geography & Science",
     "Climate change refers to long-term shifts in global temperatures and weather patterns. Today it is driven primarily by human burning of fossil fuels releasing greenhouse gases like carbon dioxide that trap outgoing infrared heat in Earth's atmosphere."),
    ("plate tectonics", "Geography",
     "Plate tectonics is the theory that Earth's outer rocky crust is broken into giant moving plates floating over the slowly convecting mantle. Their collisions, separations, and sliding cause earthquakes, volcanoes, and mountain ranges."),
    ("the Scientific Revolution", "History",
     "The Scientific Revolution of the 16th and 17th centuries transformed human knowledge by replacing untested authority with mathematics and experiment, led by thinkers like Copernicus, Galileo, Kepler, and Isaac Newton."),
]


def make_row(q: str, ans: str, subject: str) -> dict:
    return {
        "prompt": f"{PERSONA_PREFIX}\n<|facts|>\n- (none)\n<|q|>{q}\n<|a|>",
        "answer": (
            f"<think>\n"
            f"1. Identify subject ({subject}) and answer directly.\n"
            f"2. Speak clearly like a human teacher without filler.\n"
            f"</think>\n"
            f"{ans}"
        ),
        "grounded": False,
        "level": "Student",
        "subject": subject,
        "source": "vana_stem_logic_v1",
    }


def build_rows() -> list[dict]:
    rows: list[dict] = []
    for concept, subj, ans in MULTI_SUBJECT_CONCEPTS:
        phrasings = [
            f"What is {concept}?",
            f"Explain {concept} simply.",
            f"Tell me about {concept}.",
            f"Define {concept}.",
            f"So what is {concept}?",
            f"Can you explain {concept}?",
        ]
        for q in phrasings:
            rows.append(make_row(q, ans, subj))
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
    print(f"Generated {len(new_rows):,} Logic/Maths/Chem/Bio/AI/Social-Science rows ({len(MULTI_SUBJECT_CONCEPTS)} topics).")
    print(f"Appended {added_sl:,} -> {SELF_LEARN_PATH.name} (total={sum(1 for _ in open(SELF_LEARN_PATH, encoding='utf-8')):,})")
    print(f"Appended {added_tr:,} -> {TRAIN_PATH.name} (total={sum(1 for _ in open(TRAIN_PATH, encoding='utf-8')):,})")


if __name__ == "__main__":
    main()
