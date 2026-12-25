"""
Official NCERT (Classes 3-12 Science/EVS/Physics) + Kerala SCERT (Classes 8-12 Physics)
Zero-Noise Textbook Downloader, Extractor & Vana Dataset Builder.

Note:
- NCERT Classes 1-2 have no standalone Science/EVS textbook (EVS begins Class 3, Science Class 6, Physics Class 11).
- Kerala SCERT Plus One (Class 11) and Plus Two (Class 12) Physics are the official NCERT Physics textbooks.
- All downloaded ZIPs/PDFs are cached in scratch space (never bloating the git repo).
- Every extracted paragraph and Q&A pair passes `is_garbled_text()` + 100% Vana persona + `<think>` parity.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SCRATCH = Path(r"C:\Users\sabin\.gemini\antigravity\brain\eddb8c91-6633-4424-ae66-d99f9f773baf\scratch")
CACHE_DIR = SCRATCH / "ncert_scert_pdfs"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from clean_and_enrich_vana_data import LEVEL_PREFIXES, is_garbled_text

NCERT_BOOKS: List[Tuple[str, str, str]] = [
    ("NCERT_Class12_Physics_Part1", "leph1dd.zip", "Degree"),
    ("NCERT_Class12_Physics_Part2", "leph2dd.zip", "Degree"),
    ("NCERT_Class11_Physics_Part1", "keph1dd.zip", "Degree"),
    ("NCERT_Class11_Physics_Part2", "keph2dd.zip", "Degree"),
    ("NCERT_Class10_Science",       "jesc1dd.zip", "Student"),
    ("NCERT_Class9_Science",        "iesc1dd.zip", "Student"),
    ("NCERT_Class8_Science",        "hesc1dd.zip", "Student"),
    ("NCERT_Class7_Science",        "gesc1dd.zip", "Student"),
    ("NCERT_Class6_Science",        "fecu1dd.zip", "Student"),
    ("NCERT_Class5_EVS",            "eeap1dd.zip", "Student"),
    ("NCERT_Class4_EVS",            "deap1dd.zip", "Student"),
    ("NCERT_Class3_EVS",            "ceap1dd.zip", "Student"),
]

# Keep all chapters from Physics 11-12; for Classes 3-10 Science/EVS, prioritize Physics,
# Physical Science, Astronomy, Matter, Energy, Light, Sound, Electricity, Magnetism, Motion, Forces, Fluids.
SCIENCE_PHYSICS_RE = re.compile(
    r"force|motion|newton|gravity|gravitation|friction|pressure|fluid|buoyancy|archimedes|pascal|bernoulli|"
    r"work|energy|power|sound|wave|light|reflection|refraction|mirror|lens|prism|eye|colour|color|rainbow|"
    r"electric|circuit|current|voltage|ohm|resistance|magnet|electromagnet|induction|motor|generator|"
    r"heat|temperature|thermal|conduction|convection|radiation|evaporation|condensation|matter|atom|molecule|"
    r"nuclear|radioactiv|semiconductor|diode|transistor|quantum|photon|solar system|planet|star|moon|"
    r"eclipse|machine|lever|pulley|measurement|unit|speed|velocity|acceleration|momentum|density|surface tension|"
    r"viscosity|elasticity|modulus|oscillation|pendulum|resonance|doppler|relativity|optics|diffraction|polariz",
    re.I,
)

# Comprehensive Kerala SCERT Classes 8, 9, 10 Physics + NCERT Class 1-8 Foundational Science Q&A
SCERT_AND_FOUNDATION_QA: List[Tuple[str, str, str, str]] = [
    # Kerala SCERT Class 8 Physics
    ("Student", "SCERT Class 8 Physics: Measurements and Units — SI base units are meter (length), kilogram (mass), second (time), kelvin (temperature), ampere (current), mole (amount), candela (luminous intensity).",
     "What are the seven SI base units taught in SCERT Class 8 Physics?",
     "The seven SI base units are meter for length, kilogram for mass, second for time, kelvin for temperature, ampere for electric current, mole for amount of substance, and candela for luminous intensity. Using SI units keeps every physics calculation consistent worldwide."),
    ("Student", "SCERT Class 8 Physics: Motion — Distance is total path length (scalar); displacement is shortest straight-line path with direction (vector). Velocity = displacement / time; acceleration = (v - u) / t.",
     "What is the difference between distance and displacement in Class 8 Physics?",
     "Distance is the total path length an object travels and has only magnitude, so it is a scalar. Displacement is the shortest straight-line distance from start to finish in a specific direction, so it is a vector and can even be zero if you return to your starting point."),
    ("Student", "SCERT Class 8 Physics: Force — Thrust is total normal force on a surface; Pressure = Thrust / Area (unit: pascal, N/m^2). Atmospheric pressure is measured by a barometer.",
     "How is pressure related to thrust and area?",
     "Pressure equals thrust divided by area, measured in pascals or newtons per square meter. That is why a sharp knife cuts easily—the same force concentrated on a tiny area creates very high pressure, whereas wide straps on a school bag reduce pressure on your shoulders."),
    ("Student", "SCERT Class 8 Physics: Magnetism — Like poles repel, unlike poles attract. Magnetic flux lines go from North to South outside a magnet and South to North inside. Magnetic induction magnetizes soft iron temporarily.",
     "What are the properties of magnetic field lines?",
     "Magnetic field lines form closed continuous loops, going from the north pole to the south pole outside a magnet and from south to north inside. They never cross each other, and where the lines are crowded together, the magnetic field is stronger."),
    ("Student", "SCERT Class 8 Physics: Reflection of Light in Spherical Mirrors — Concave mirror converges parallel rays at focus F; convex mirror diverges them. Focal length f = R / 2. Mirror formula: 1/f = 1/v + 1/u.",
     "What is the difference between a concave mirror and a convex mirror?",
     "A concave mirror curves inward and converges parallel light rays to a real focus, so it is used in shaving mirrors, torches, and solar concentrators. A convex mirror curves outward, diverges light rays, and always forms a smaller upright virtual image with a wide field of view, making it ideal for vehicle rear-view mirrors."),
    ("Student", "SCERT Class 8 Physics: Sound — Sound is a longitudinal mechanical wave needing a medium. Pitch depends on frequency (Hz); loudness depends on amplitude (dB). Human audible range is 20 Hz to 20,000 Hz.",
     "What determines the pitch and loudness of sound?",
     "Pitch depends on frequency: higher frequency vibrations produce a sharper, higher-pitched sound. Loudness depends on amplitude: larger vibrations carry more energy and sound louder. Humans normally hear frequencies between twenty hertz and twenty thousand hertz."),
    ("Student", "SCERT Class 8 Physics: Static Electricity — Rubbing transfers electrons; losing electrons gives positive charge, gaining electrons gives negative charge. Lightning conductor protects buildings via earthing.",
     "How does a lightning conductor protect a tall building?",
     "A lightning conductor has sharp metallic spikes at the top of the building connected by a thick copper strip to a metal plate buried deep in the ground. When a charged thundercloud passes overhead, it safely guides the huge electric discharge straight into the earth instead of through the building."),
    # Kerala SCERT Class 9 Physics
    ("Student", "SCERT Class 9 Physics: Forces in Fluids — Buoyancy is the upward force exerted by a fluid. Archimedes' principle: buoyant force equals weight of displaced fluid. Pascal's law: pressure applied to an enclosed liquid transmits equally in all directions. Capillarity arises from adhesive and cohesive forces.",
     "State Archimedes' principle and Pascal's law from SCERT Class 9 Physics.",
     "Archimedes' principle states that when an object is partly or completely immersed in a fluid, the upward buoyant force equals the weight of the fluid it displaces. Pascal's law states that pressure applied at any point in a confined liquid is transmitted equally in every direction, which is how hydraulic brakes and lifts work."),
    ("Student", "SCERT Class 9 Physics: Forces in Fluids — Surface tension pulls liquid surfaces into minimum area (spherical drops). Viscosity is internal friction between fluid layers; viscosity of liquids decreases with temperature.",
     "Why are small raindrops spherical and what is viscosity?",
     "Small raindrops are spherical because surface tension pulls the water surface into the smallest possible surface area for a given volume, which is a sphere. Viscosity is the internal friction resisting flow between adjacent layers of a fluid, which is why honey flows much slower than water."),
    ("Student", "SCERT Class 9 Physics: Equations of Motion — v = u + a t, s = u t + 1/2 a t^2, v^2 = u^2 + 2 a s. Area under velocity-time graph gives displacement; slope gives acceleration.",
     "State the three equations of uniformly accelerated motion.",
     "For constant acceleration a starting from initial velocity u, the three equations of motion are: v equals u plus a t, displacement s equals u t plus half a t squared, and v squared equals u squared plus two a s. On a velocity-time graph, the slope is acceleration and the area under the curve is displacement."),
    ("Student", "SCERT Class 9 Physics: Laws of Motion — First law defines inertia. Second law: F = m a = (mv - mu)/t. Impulse = F * t = change in momentum. Third law: equal and opposite action-reaction pairs.",
     "What is impulse and why does a cricketer pull his hands back while catching a fast ball?",
     "Impulse equals force times time, which equals the total change in momentum. By pulling his hands back while catching a fast ball, the cricketer increases the stopping time t, which greatly reduces the average impact force F on his palms for the same momentum change."),
    ("Student", "SCERT Class 9 Physics: Gravitation — Universal law: F = G M m / d^2, G = 6.674e-11 N m^2/kg^2. Acceleration due to gravity g = G M / R^2 (9.8 m/s^2 on Earth; higher at poles than equator). Mass is constant; weight W = m g varies.",
     "Why is acceleration due to gravity slightly higher at the poles than at the equator?",
     "Acceleration due to gravity g equals G M divided by R squared. Because Earth is slightly flattened at the poles and bulges at the equator, the polar radius R is smaller than the equatorial radius, making g slightly larger at the poles than at the equator."),
    ("Student", "SCERT Class 9 Physics: Work, Energy and Power — Work W = F s cos theta. Kinetic energy KE = 1/2 m v^2. Potential energy PE = m g h. Power P = W / t (1 watt = 1 J/s, 1 hp = 746 W).",
     "What is the relation between work, kinetic energy, and power?",
     "Work done by a force is force times displacement times cosine theta. By the work-energy theorem, net work changes an object's kinetic energy, half m v squared. Power is simply how fast work is done—work divided by time—measured in watts, where one horsepower equals seven hundred forty-six watts."),
    ("Student", "SCERT Class 9 Physics: Current Electricity — Current I = Q / t (ampere). Potential difference V = W / Q (volt). Ohm's law: V = I R. Series resistance R = R1 + R2; parallel 1/R = 1/R1 + 1/R2.",
     "How do resistances combine in series and in parallel?",
     "In series, the same current flows through every resistor, so total resistance simply adds up: R equals R one plus R two. In parallel, every resistor shares the same voltage, so the reciprocals add: one over R equals one over R one plus one over R two, making total resistance smaller than the smallest branch."),
    # Kerala SCERT Class 10 (SSLC) Physics
    ("Student", "SCERT Class 10 Physics: Effects of Electric Current — Joule's law of heating: H = I^2 R t = V I t = V^2 t / R. Nichrome is used in heating coils (high resistivity, high melting point). Fuse wire has low melting point in series.",
     "State Joule's law of heating and explain why nichrome is used in electric heaters.",
     "Joule's law of heating states that the heat produced in a conductor equals I squared times R times t. Nichrome is used in heating coils because it has high electrical resistivity, a very high melting point, and resists oxidation even when glowing red hot."),
    ("Student", "SCERT Class 10 Physics: Magnetic Effect of Electric Current — Right-hand thumb rule gives field around a straight conductor. Fleming's left-hand rule gives force direction on a current-carrying wire in a magnetic field (electric motor principle).",
     "What is the working principle of an electric motor in SCERT Class 10 Physics?",
     "An electric motor works on the motor principle: a current-carrying conductor placed in a magnetic field experiences a mechanical force perpendicular to both current and field, given by Fleming's left-hand rule. A split-ring commutator reverses the current every half turn so the coil keeps rotating continuously in one direction."),
    ("Student", "SCERT Class 10 Physics: Electromagnetic Induction — Changing magnetic flux induces emf (Faraday's law). AC generator uses slip rings; DC generator uses split rings. Transformer works on mutual induction: Vs / Vp = Ns / Np.",
     "How does a step-up transformer work and why does it only work on AC?",
     "A transformer works on mutual induction between a primary coil and a secondary coil wound on a soft iron core, with voltage ratio V s over V p equal to turns ratio N s over N p. A step-up transformer has more secondary turns to raise voltage. It only works on alternating current because steady DC produces a constant magnetic flux with zero induced emf."),
    ("Student", "SCERT Class 10 Physics: Reflection & Refraction of Light — Snell's law: sin i / sin r = n2 / n1. Lens formula: 1/f = 1/v - 1/u. Power of lens P = 1 / f (in meters), unit dioptre (D). Magnification m = v / u.",
     "What is the power of a lens and how is it calculated?",
     "The power of a lens measures how strongly it converges or diverges light, equal to the reciprocal of its focal length in meters, P equals one over f. Its SI unit is the dioptre: a converging convex lens has positive power and a diverging concave lens has negative power."),
    ("Student", "SCERT Class 10 Physics: Vision and the World of Colours — Myopia (near-sightedness) is corrected with concave lens; hypermetropia (far-sightedness) with convex lens. Dispersion splits white light through a prism; Rayleigh scattering (proportional to 1/lambda^4) makes the sky blue and sunsets red.",
     "Why is the daytime sky blue while the sunset looks red?",
     "Sunlight scatters off tiny air molecules by Rayleigh scattering, which is inversely proportional to the fourth power of wavelength. Short-wavelength blue light scatters far more strongly across the sky during the day. At sunset, sunlight travels through a much thicker layer of atmosphere, scattering most blue light away so longer-wavelength red and orange light reach your eyes."),
    ("Student", "SCERT Class 10 Physics: Energy Management — Renewable sources (solar, wind, hydro, biomass, tidal, geothermal) vs non-renewable (coal, petroleum, natural gas). Nuclear fission splits heavy nuclei like U-235; nuclear fusion powers the Sun.",
     "What is the difference between nuclear fission and nuclear fusion?",
     "Nuclear fission splits a heavy unstable nucleus like uranium-235 into lighter nuclei when hit by a slow neutron, releasing huge energy used in nuclear power plants. Nuclear fusion combines light nuclei like hydrogen isotopes at extreme temperatures into helium, releasing even more energy—that is what powers the Sun and stars."),
    # NCERT Class 1-8 Foundational Science + Experimental Instruments + Units/Vectors (Addressing Vana's Weakest Gaps!)
    ("Student", "NCERT Class 1-5 Foundational Science: States of matter are solid (fixed shape and volume), liquid (fixed volume, takes container shape), and gas (neither fixed shape nor volume). Water cycle runs by evaporation, condensation, and precipitation.",
     "Explain the three states of matter and the water cycle simply.",
     "Solids keep a fixed shape and volume because their particles are packed tightly. Liquids have a fixed volume but flow to take their container's shape, while gases expand to fill any space. In the water cycle, sunlight evaporates water into vapor, cooling condenses it into clouds, and gravity brings it back down as rain."),
    ("Student", "NCERT Class 6-8 Science: Simple machines (lever, pulley, inclined plane, wheel and axle, wedge, screw) change force magnitude or direction. Mechanical advantage = Load / Effort.",
     "What are simple machines and what is mechanical advantage?",
     "Simple machines like levers, pulleys, inclined planes, wedges, screws, and wheels with axles make work easier by multiplying your applied force or changing its direction. Mechanical advantage is the ratio of the load lifted to the effort you apply."),
    ("Student", "NCERT Class 11 Experimental Physics: Vernier calipers least count = 1 MSD - 1 VSD (typically 0.01 cm = 0.1 mm). Screw gauge (micrometer) least count = Pitch / Number of circular scale divisions (typically 0.01 mm).",
     "How do you find the least count of a vernier caliper and a screw gauge?",
     "For a vernier caliper, the least count is one main scale division minus one vernier scale division, which is typically zero point one millimeter or zero point zero one centimeter. For a screw gauge, the least count is the pitch divided by the number of divisions on the circular scale, typically zero point zero one millimeter."),
    ("Degree", "NCERT Class 11 Units & Dimensions: Dimensional analysis checks equation homogeneity and converts units. Relative error in Z = A^a B^b / C^c is dZ/Z = a(dA/A) + b(dB/B) + c(dC/C).",
     "How do percentage errors combine when quantities are multiplied or raised to powers?",
     "When a quantity Z equals A to the power a times B to the power b divided by C to the power c, the maximum fractional error adds up with each exponent as a weight: delta Z over Z equals a times delta A over A plus b times delta B over B plus c times delta C over C. Even in division, errors always add—they never cancel."),
    ("Degree", "NCERT Class 11 Fluid Mechanics: Continuity equation A1 v1 = A2 v2. Bernoulli's theorem: P + 1/2 rho v^2 + rho g h = constant for steady, incompressible, non-viscous flow. Stokes' law: F = 6 pi eta r v.",
     "State Bernoulli's principle and give a real-world example.",
     "Bernoulli's principle states that along a streamline of an ideal fluid, pressure plus half rho v squared plus rho g h stays constant. Where fluid speeds up, its pressure drops. That is why fast air flowing over the curved top of an airplane wing creates lower pressure above than below, generating upward lift."),
    ("Degree", "NCERT Class 11 Properties of Solids: Stress = Force / Area; Strain = change in dimension / original dimension. Young's modulus Y = longitudinal stress / longitudinal strain. Bulk modulus B = -P / (dV / V).",
     "Define Hooke's law and Young's modulus.",
     "Hooke's law states that within the elastic limit, stress is directly proportional to strain. The proportionality constant for stretching or compressing a wire is Young's modulus Y, equal to longitudinal stress divided by longitudinal strain, measured in pascals. Steel has a much higher Young's modulus than rubber, so steel is far more elastic in physics terms."),
    ("Degree", "NCERT Class 12 Semiconductors: Intrinsic semiconductors (pure Si, Ge) have equal electrons and holes. Doping with pentavalent atoms (P, As) gives n-type; trivalent (B, Al) gives p-type. A p-n junction diode conducts in forward bias and blocks in reverse bias, acting as a rectifier.",
     "What is the difference between n-type and p-type semiconductors?",
     "An n-type semiconductor is made by doping pure silicon or germanium with pentavalent atoms like phosphorus, adding extra free electrons as majority carriers. A p-type semiconductor is doped with trivalent atoms like boron, creating positively charged holes as majority carriers. Joining them creates a p-n junction diode that conducts easily in forward bias."),
    ("Degree", "NCERT Class 12 Moving Charges & Galvanometer: A moving-coil galvanometer is converted into an ammeter by connecting a very small shunt resistance in parallel, and into a voltmeter by connecting a very high resistance in series.",
     "How do you convert a galvanometer into an ammeter and into a voltmeter?",
     "To convert a galvanometer into an ammeter, connect a very low resistance called a shunt in parallel so most current bypasses the delicate coil and total resistance stays near zero. To convert it into a voltmeter, connect a very high resistance in series so it draws almost no current from the circuit."),
]


def download_ncert_zip(item: Tuple[str, str, str]) -> Tuple[str, str, Path | None]:
    label, code, level = item
    out_zip = CACHE_DIR / code
    if out_zip.exists() and out_zip.stat().st_size > 10_000:
        try:
            with zipfile.ZipFile(out_zip, "r") as zf:
                if zf.namelist():
                    return label, level, out_zip
        except zipfile.BadZipFile:
            out_zip.unlink(missing_ok=True)
    url = f"https://ncert.nic.in/textbook/pdf/{code}"
    try:
        res = subprocess.run(
            ["curl.exe", "-sSL", "-k", "--retry", "2", "--max-time", "300", "-o", str(out_zip), url],
            capture_output=True, text=True, timeout=315,
        )
        if res.returncode == 0 and out_zip.exists() and out_zip.stat().st_size > 10_000:
            with zipfile.ZipFile(out_zip, "r") as zf:
                if zf.namelist():
                    return label, level, out_zip
    except Exception:
        pass
    if out_zip.exists():
        out_zip.unlink(missing_ok=True)
    return label, level, None


def extract_pdf_text(pdf_path: Path) -> str:
    try:
        res = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"],
            capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=45,
        )
        if res.returncode == 0 and len(res.stdout.strip()) > 150:
            return res.stdout
    except Exception:
        pass
    return ""


def clean_paragraph(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    # Strip NCERT page headers/footers like "2024-25", "Rationalised 2023-24", "Reprint 2025-26", "PHYSICS"
    text = re.sub(r"\b(?:Reprint|Rationalised)\s*20\d\d[-–]\d\d\b", "", text, flags=re.I)
    text = re.sub(r"\b20\d\d[-–]\d\d\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def paragraph_to_qa(para: str, book_label: str, level: str) -> Tuple[str, str] | None:
    if len(para) < 95 or len(para) > 650:
        return None
    if is_garbled_text(para):
        return None
    # Require reasonable English alphabetic density and real sentence punctuation
    alpha_ratio = sum(c.isalpha() or c.isspace() for c in para) / max(1, len(para))
    if alpha_ratio < 0.78:
        return None
    # Skip boilerplate NCERT front-matter / activity / figure instructions
    if re.search(r"^(?:activity|fig\.|figure|table|example|exercise|isbn|published|copyright|preface|foreword|contents|acknowledgement)\b", para, re.I):
        return None
    if "not to be republished" in para.lower() or "ncert" in para.lower()[:40]:
        return None

    # For Classes 3-10 Science/EVS, keep paragraphs with strong physical science / physics signal
    is_dedicated_physics = "Physics" in book_label
    if not is_dedicated_physics and not SCIENCE_PHYSICS_RE.search(para):
        return None

    # Extract a clean topic anchor from the first sentence for a natural spoken question
    sents = re.split(r"(?<=[.!?])\s+", para)
    if not sents or len(sents[0]) < 35:
        return None
    spoken_ans = " ".join(sents[:3]).strip()
    if len(spoken_ans) < 70 or len(spoken_ans) > 520:
        return None

    # Build a natural question from the key concept in the paragraph
    m_def = re.search(r"\b([A-Z][a-z]+(?:\s+[a-z]+){0,3})\s+(?:is defined as|is called|is known as|refers to|means|states that)\b", spoken_ans)
    m_law = re.search(r"\b([A-Z][a-z']+(?:'s)?\s+(?:law|principle|rule|theorem|effect|equation|formula|modulus|constant))\b", spoken_ans, re.I)
    cls_tag = book_label.replace("_", " ")
    if m_law:
        q = f"Explain {m_law.group(1)} clearly."
    elif m_def:
        q = f"What is {m_def.group(1).lower()} in physics and science?"
    else:
        kw = SCIENCE_PHYSICS_RE.search(spoken_ans)
        if not kw:
            return None
        q = f"Explain how {kw.group(0).lower()} works according to {cls_tag}."

    prompt = (
        f"{LEVEL_PREFIXES[level]}\n"
        f"<|facts|>\n- {spoken_ans}\n"
        f"<|q|>{q}\n<|a|>"
    )
    ans = (
        "<think>1. Identify the textbook concept from the retrieved NCERT fact. "
        "2. Explain it clearly and accurately in natural spoken English without markdown.</think>\n"
        + spoken_ans
    )
    return prompt, ans


def main() -> None:
    print(f"Downloading {len(NCERT_BOOKS)} official NCERT Class 3-12 Science/EVS/Physics ZIPs...")
    downloaded: List[Tuple[str, str, Path]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for label, level, zpath in ex.map(download_ncert_zip, NCERT_BOOKS):
            if zpath is not None:
                print(f"  [OK]   {label:28s} ({zpath.stat().st_size/1e6:5.1f} MB)")
                downloaded.append((label, level, zpath))
            else:
                print(f"  [SKIP] {label:28s} (download failed)")

    new_pretrain_lines: List[str] = []
    new_qa_rows: List[Dict[str, str]] = []
    seen_hashes = set()

    # 1. Extract every PDF chapter inside each downloaded NCERT ZIP
    pdf_count = 0
    for label, level, zpath in downloaded:
        extract_dir = CACHE_DIR / label
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            pdf_members = [m for m in zf.namelist() if m.lower().endswith(".pdf") and not m.lower().endswith(("ps.pdf", "an.pdf"))]
            for member in pdf_members:
                out_pdf = extract_dir / Path(member).name
                if not out_pdf.exists():
                    with zf.open(member) as src, out_pdf.open("wb") as dst:
                        dst.write(src.read())
                pdf_count += 1
                txt = extract_pdf_text(out_pdf)
                if not txt:
                    continue
                # Split into clean paragraphs
                raw_paras = re.split(r"\n\s*\n+", txt)
                book_rows = 0
                for rp in raw_paras:
                    p = clean_paragraph(rp)
                    if len(p) < 85 or is_garbled_text(p):
                        continue
                    h = hashlib.md5(p[:180].lower().encode("utf-8", errors="ignore")).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    is_ded = "Physics" in label
                    if is_ded or SCIENCE_PHYSICS_RE.search(p):
                        if len(p) <= 900:
                            new_pretrain_lines.append(p)
                    qa = paragraph_to_qa(p, label, level)
                    if qa is not None:
                        pr, an = qa
                        new_qa_rows.append({"prompt": pr, "answer": an, "source": label})
                        book_rows += 1
                # Keep per-book logs concise
        print(f"  Parsed {label:28s} -> cumulative clean Q&A: {len(new_qa_rows):,}")

    # 2. Add curated Kerala SCERT Classes 8-10 Physics + NCERT Class 1-8 + Weak-Gap Mastery Pack (x2 levels)
    scert_rows: List[Dict[str, str]] = []
    for level, fact, q, spoken in SCERT_AND_FOUNDATION_QA:
        for lv in [level, "Degree" if level == "Student" else "Student"]:
            prompt = f"{LEVEL_PREFIXES[lv]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>"
            ans = (
                "<think>1. Identify the SCERT/NCERT physics principle asked. "
                "2. Explain the law, formula, and real-world intuition clearly in spoken English.</think>\n"
                + spoken
            )
            scert_rows.append({
                "prompt": prompt,
                "answer": ans,
                "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
                "source": "SCERT_NCERT_FOUNDATION_V1",
            })
        new_pretrain_lines.append(f"{fact} {spoken}")

    all_new_qa = new_qa_rows + scert_rows
    print(f"\nExtracted {pdf_count} NCERT chapter PDFs -> {len(new_qa_rows):,} NCERT Q&A + {len(scert_rows):,} SCERT/Foundation Q&A = {len(all_new_qa):,} clean rows")

    # 3. Merge deduplicated rows into data/train.jsonl, data/val.jsonl, data/pretrain_physics.txt
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    pre_path = DATA_DIR / "pretrain_physics.txt"
    sl_path = DATA_DIR / "vana_self_learn.jsonl"

    existing_train = [l.strip() for l in train_path.open(encoding="utf-8") if l.strip()] if train_path.exists() else []
    existing_val = [l.strip() for l in val_path.open(encoding="utf-8") if l.strip()] if val_path.exists() else []
    existing_keys = set()
    for l in existing_train + existing_val:
        try:
            obj = json.loads(l)
            existing_keys.add(hashlib.md5((obj.get("prompt", "") + obj.get("answer", "")[:120]).encode("utf-8", errors="ignore")).hexdigest())
        except Exception:
            pass

    rng = random.Random(2026)
    rng.shuffle(all_new_qa)
    added_train = added_val = 0
    for row in all_new_qa:
        k = hashlib.md5((row["prompt"] + row["answer"][:120]).encode("utf-8", errors="ignore")).hexdigest()
        if k in existing_keys:
            continue
        existing_keys.add(k)
        s = json.dumps(row, ensure_ascii=False)
        if rng.random() < 0.05:
            existing_val.append(s)
            added_val += 1
        else:
            existing_train.append(s)
            added_train += 1

    with train_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_train) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_val) + "\n")

    # Merge clean pretrain lines
    existing_pre = [l.strip() for l in pre_path.open(encoding="utf-8") if l.strip()] if pre_path.exists() else []
    pre_seen = set(hashlib.md5(l[:140].lower().encode("utf-8", errors="ignore")).hexdigest() for l in existing_pre)
    added_pre = 0
    for pl in new_pretrain_lines:
        h = hashlib.md5(pl[:140].lower().encode("utf-8", errors="ignore")).hexdigest()
        if h not in pre_seen:
            pre_seen.add(h)
            existing_pre.append(pl)
            added_pre += 1
    with pre_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_pre) + "\n")

    # Append SCERT/Foundation + 500 best NCERT Physics rows to vana_self_learn.jsonl (deduplicated)
    existing_sl = [l.strip() for l in sl_path.open(encoding="utf-8") if l.strip() and "SCERT_NCERT_FOUNDATION_V1" not in l and "NCERT_SELF_SAMPLE" not in l] if sl_path.exists() else []
    ncert_sample = rng.sample(new_qa_rows, k=min(len(new_qa_rows), 500))
    for r in ncert_sample:
        r2 = dict(r)
        r2["source"] = "NCERT_SELF_SAMPLE"
        existing_sl.append(json.dumps(r2, ensure_ascii=False))
    for r in scert_rows:
        existing_sl.append(json.dumps(r, ensure_ascii=False))
    with sl_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_sl) + "\n")

    print(f"Merged into train.jsonl: +{added_train:,} (total {len(existing_train):,})")
    print(f"Merged into val.jsonl:   +{added_val:,} (total {len(existing_val):,})")
    print(f"Merged into pretrain:    +{added_pre:,} lines (total {len(existing_pre):,})")
    print(f"Updated vana_self_learn: {len(existing_sl):,} rows")

    # 4. Rebuild colab_physics_data.zip cleanly and verify CRC
    zip_out = DATA_DIR / "colab_physics_data.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in ["train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"]:
            zf.write(DATA_DIR / fn, arcname=fn)
    with zipfile.ZipFile(zip_out, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"CRC error in {bad}"
    print(f"Rebuilt {zip_out.name}: {zip_out.stat().st_size / (1024*1024):.2f} MB (CRC OK)")


if __name__ == "__main__":
    main()
