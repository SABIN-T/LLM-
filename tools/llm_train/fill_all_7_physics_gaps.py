"""
Fill All 7 Knowledge Gaps in Vana's Physics Dataset (Zero-Noise, Spoken Vana Persona + <think>):
  Gap #1: Fluid Mechanics & Properties of Matter
  Gap #2: Experimental Physics & Lab Instruments
  Gap #3: Units, Dimensions & Vector Calculus (Griffiths Ch. 1)
  Gap #4: Relativity & Astrophysics / Cosmology
  Gap #5: Oscillations, Waves & Acoustics
  Gap #6: NCERT Class 10 Science & Kerala SCERT Class 8-10 Physics
  Gap #7: Worked Step-by-Step Numerical Problems (JEE / NEET / NCERT / GATE)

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
GAP_MARKER = "GAP7_MASTERY_V1"

# Each entry: (level, fact, [questions], spoken_answer)
GAP_QA: List[Tuple[str, str, List[str], str]] = [
    # ==================== GAP #1: FLUID MECHANICS & PROPERTIES OF MATTER ====================
    ("Degree",
     "Equation of continuity: A1 * v1 = A2 * v2 for incompressible steady fluid flow.",
     ["Explain the equation of continuity in fluid mechanics.", "Why does water speed up when you pinch a garden hose?"],
     "The equation of continuity comes from conservation of mass in an incompressible fluid: cross-sectional area times flow speed stays constant, A one v one equals A two v two. When you pinch a hose, you shrink the area A, so the water must shoot out proportionally faster to move the same volume each second."),
    ("Degree",
     "Torricelli's theorem: speed of efflux from a small hole at depth h is v = sqrt(2 g h).",
     ["State Torricelli's theorem for fluid efflux.", "What is the speed of water coming out of a hole at depth h in a tank?"],
     "Torricelli's theorem comes directly from Bernoulli's equation and states that water exits a small hole at depth h below the free surface with speed equal to the square root of two g h. That is the exact same speed a stone would reach if dropped freely from height h."),
    ("Degree",
     "Stokes' law: viscous drag F = 6 pi eta r v. Terminal velocity v_t = 2 r^2 (rho - sigma) g / (9 eta).",
     ["State Stokes' law and explain terminal velocity.", "How does terminal velocity depend on the radius of a falling drop?"],
     "Stokes' law says a sphere of radius r moving slowly through a fluid of viscosity eta feels a drag force of six pi eta r v. When downward weight balances upward buoyancy plus drag, the sphere reaches constant terminal velocity proportional to r squared, so a drop twice as wide falls four times faster."),
    ("Degree",
     "Excess pressure inside a liquid drop is 2T/R; inside a soap bubble with two surfaces it is 4T/R.",
     ["What is the excess pressure inside a liquid drop versus a soap bubble?", "Why is excess pressure inside a soap bubble double that of a raindrop?"],
     "Inside a liquid drop in air, there is only one liquid-air surface, so surface tension T creates an excess pressure of two T over R. A soap bubble has both an inner and an outer surface, giving twice the excess pressure, four T over R. Smaller bubbles always have higher internal pressure."),
    ("Degree",
     "Capillary rise formula: h = 2 T cos(theta) / (rho g r).",
     ["Explain capillary rise and its formula.", "Why does water rise higher in a narrower capillary tube?"],
     "Capillary rise happens when adhesive forces between liquid and glass pull the meniscus upward, balanced by the weight of the liquid column. The rise height h equals two T cosine theta divided by rho g r, so halving the tube radius r doubles the height the liquid climbs."),
    ("Degree",
     "Reynolds number Re = rho v D / eta. Laminar flow for Re < 1000; turbulent flow for Re > 2000.",
     ["What is Reynolds number and what does it tell us?", "How do you distinguish laminar flow from turbulent flow?"],
     "The Reynolds number is a dimensionless ratio of inertial forces to viscous forces, equal to rho v D divided by viscosity eta. When Reynolds number is below about one thousand, flow is smooth and layered, called laminar. Above two thousand, eddies form and the flow becomes turbulent."),
    ("Degree",
     "Bulk modulus B = -Delta P / (Delta V / V). Shear modulus G = tangential stress / shear strain. Elastic energy density u = 1/2 * stress * strain.",
     ["Compare Young's modulus, bulk modulus, and shear modulus.", "What is the elastic potential energy per unit volume in a stretched wire?"],
     "Young's modulus measures resistance to stretching a wire, bulk modulus measures resistance to uniform volume compression under pressure, and shear modulus measures resistance to sideways twisting. The elastic potential energy stored per unit volume in a stretched wire is one half times stress times strain."),

    # ==================== GAP #2: EXPERIMENTAL PHYSICS & LAB INSTRUMENTS ====================
    ("Student",
     "Vernier calipers: Least count = 1 MSD - 1 VSD (typically 0.01 cm). True reading = Observed reading - Zero error.",
     ["How do you handle positive and negative zero error in a vernier caliper?", "Explain how to take a reading with vernier calipers."],
     "To read a vernier caliper, add the main scale reading just before the vernier zero to the matching vernier division multiplied by the least count, usually zero point zero one centimeters. Always subtract the zero error with its sign: subtract a positive zero error and add the magnitude of a negative zero error."),
    ("Student",
     "Screw gauge (micrometer): Pitch = distance moved in one full rotation. Least count = Pitch / circular divisions (typically 0.01 mm).",
     ["How does a screw gauge work and what is backlash error?", "What is the least count of a standard micrometer screw gauge?"],
     "A screw gauge advances by one pitch per full turn of the thimble, and its least count is pitch divided by the number of circular scale divisions, typically zero point zero one millimeters. Backlash error happens due to tiny play in the screw threads when you reverse direction, so always rotate the screw in one direction while taking measurements."),
    ("Degree",
     "Meter bridge works on balanced Wheatstone bridge: X / R = l / (100 - l). End correction accounts for solder resistance.",
     ["Explain the principle of a meter bridge.", "Why is the balance point in a meter bridge kept near 50 centimeters?"],
     "A meter bridge uses a one-meter uniform resistance wire as two arms of a balanced Wheatstone bridge, giving unknown resistance X equals R times l divided by one hundred minus l. Keeping the null point near fifty centimeters minimizes percentage error caused by uncertainty in reading the length l."),
    ("Degree",
     "Potentiometer measures EMF without drawing current at null point: E1 / E2 = l1 / l2, and internal resistance r = R * (l1 - l2) / l2.",
     ["Why is a potentiometer more accurate than a voltmeter for measuring EMF?", "How do you find a cell's internal resistance using a potentiometer?"],
     "A potentiometer measures electromotive force at a null balance point where zero current flows through the cell, so there is no voltage drop across its internal resistance. To find internal resistance r, first balance the open cell at length l one, then balance it with a known shunt resistor R at length l two, giving r equals R times l one minus l two divided by l two."),
    ("Degree",
     "Resonance tube experiment for speed of sound: L1 + e = lambda/4, L2 + e = 3 lambda/4, so v = 2 f (L2 - L1).",
     ["How do you measure the speed of sound in air using a resonance tube?", "Why do we take two resonance lengths L1 and L2 in a resonance column experiment?"],
     "In a resonance tube, the first resonance occurs at roughly a quarter wavelength and the second at three-quarters wavelength. Subtracting L two minus L one cancels the unknown end correction completely and gives half a wavelength, so the speed of sound is two times frequency f times L two minus L one."),
    ("Degree",
     "Simple pendulum experiment: T = 2 pi sqrt(L / g), so g = 4 pi^2 L / T^2. Measure 20 oscillations to cut timing error.",
     ["How do you measure g using a simple pendulum accurately?", "Why do we time 20 oscillations instead of 1 oscillation in a pendulum lab?"],
     "From T equals two pi times the square root of L over g, acceleration due to gravity is four pi squared L divided by T squared. Timing twenty oscillations instead of one divides your human stopwatch reaction error by twenty, and keeping the swing angle small ensures true simple harmonic motion."),

    # ==================== GAP #3: UNITS, DIMENSIONS & VECTOR CALCULUS (GRIFFITHS CH. 1) ====================
    ("Degree",
     "Dimensional formulas: G = [M^-1 L^3 T^-2], Planck constant h = [M L^2 T^-1], permittivity eps0 = [M^-1 L^-3 T^4 A^2].",
     ["What are the dimensions of gravitational constant G and Planck's constant h?", "What are the limitations of dimensional analysis?"],
     "Gravitational constant G has dimensions M to the minus one, L cubed, T to the minus two, while Planck's constant h has the same dimensions as angular momentum, M L squared T to the minus one. Dimensional analysis cannot determine pure dimensionless constants like two pi, nor can it handle sums of terms or trigonometric and exponential functions."),
    ("Degree",
     "Dot product A dot B = A B cos(theta) (scalar, work = F dot d). Cross product A x B = A B sin(theta) n_hat (vector, torque = r x F).",
     ["Compare dot product and cross product of two vectors in physics.", "When is the dot product zero and when is the cross product zero?"],
     "The dot product A B cosine theta produces a scalar like work F dot d, and vanishes when two vectors are perpendicular. The cross product A B sine theta along the right-hand normal produces a perpendicular vector like torque r cross F, and vanishes when two vectors are parallel or antiparallel."),
    ("PhD",
     "Griffiths Vector Calculus: Gradient grad(f) points along steepest ascent. Divergence div(F) measures outward flux per unit volume. Curl curl(F) measures circulation per unit area.",
     ["Explain gradient, divergence, and curl physically like Griffiths Electrodynamics.", "What do divergence and curl mean in electromagnetism?"],
     "The gradient of a scalar field like electric potential points uphill in the direction of steepest increase—electric field is minus the gradient of potential. Divergence measures how much a vector field spreads out from a source point, like electric field diverging from positive charge. Curl measures how much a field swirls around a point, like magnetic field curling around an electric current."),
    ("PhD",
     "Fundamental Theorems: Gauss Divergence Theorem: integral (div F) dV = surface integral F dot dA. Stokes' Theorem: surface integral (curl F) dot dA = line integral F dot dl.",
     ["State Gauss's divergence theorem and Stokes' curl theorem.", "What are the two fundamental zero identities in vector calculus?"],
     "Gauss's divergence theorem converts a volume integral of divergence into a closed surface flux integral, while Stokes' theorem converts a surface integral of curl into a closed boundary loop integral. The two golden zero identities are that the curl of any gradient is always zero, and the divergence of any curl is always zero."),
    ("PhD",
     "Curvilinear volume elements: Cylindrical dV = r dr dphi dz. Spherical dV = r^2 sin(theta) dr dtheta dphi.",
     ["What is the volume element in spherical and cylindrical coordinates?", "Why does spherical volume element have r squared sine theta?"],
     "In cylindrical coordinates, the volume element is r d r d phi d z. In spherical coordinates, it is r squared sine theta d r d theta d phi because a small step in polar angle theta has arc length r d theta, while a small step in azimuthal angle phi sweeps a circle of radius r sine theta."),

    # ==================== GAP #4: RELATIVITY & ASTROPHYSICS / COSMOLOGY ====================
    ("Degree",
     "Special Relativity: Lorentz factor gamma = 1 / sqrt(1 - v^2 / c^2). Time dilation Delta t = gamma Delta t_0; Length contraction L = L_0 / gamma.",
     ["Explain length contraction and time dilation in special relativity.", "What happens to a clock and a ruler moving close to the speed of light?"],
     "As an object approaches light speed c, the Lorentz factor gamma grows larger than one. To a stationary observer, the moving clock ticks slower by factor gamma—time dilation—and the moving ruler shrinks along its direction of motion by factor gamma—length contraction. In the traveler's own frame, everything feels completely normal."),
    ("Degree",
     "Relativistic velocity addition: u = (u' + v) / (1 + u' v / c^2). Nothing with mass can exceed c.",
     ["Why can't two spaceships moving at 0.8c toward each other see a relative speed of 1.6c?", "State the relativistic velocity addition formula."],
     "In special relativity, velocities do not simply add as u prime plus v; you must divide by one plus u prime v over c squared. For two ships approaching at zero point eight c, the formula gives one point six c divided by one point six four, which is zero point nine seven six c—always strictly below light speed c."),
    ("Degree",
     "Schwarzschild radius r_s = 2 G M / c^2 defines a non-rotating black hole's event horizon.",
     ["What is the Schwarzschild radius of a black hole?", "What happens at the event horizon of a black hole?"],
     "The Schwarzschild radius equals two G M divided by c squared. If an object's entire mass M is compressed inside that radius, escape velocity reaches the speed of light and an event horizon forms. Beyond the event horizon, not even light can escape to the outside universe."),
    ("Degree",
     "Hubble's law: v = H_0 * d (expanding universe). Cosmic Microwave Background (CMB) has temperature 2.725 K.",
     ["State Hubble's law and explain what it proves about the universe.", "What is the Cosmic Microwave Background?"],
     "Hubble's law states that distant galaxies recede from us at a speed proportional to their distance, v equals H naught times d, proving that space itself is expanding. The Cosmic Microwave Background is the cooled thermal afterglow of the early hot Big Bang, now stretched by cosmic expansion to a uniform temperature of two point seven two five kelvin."),
    ("Degree",
     "Stellar evolution: Low-mass stars become white dwarfs below Chandrasekhar limit (1.4 solar masses); massive stars go supernova to form neutron stars or black holes.",
     ["What is the Chandrasekhar limit in astrophysics?", "How does a star's mass decide whether it becomes a white dwarf, neutron star, or black hole?"],
     "The Chandrasekhar limit is about one point four times the Sun's mass—the maximum mass electron degeneracy pressure can support against gravity. Sun-like stars end calmly as white dwarfs below this limit, while much heavier stars explode as supernovae, crushing their cores into ultra-dense neutron stars or black holes."),

    # ==================== GAP #5: OSCILLATIONS, WAVES & ACOUSTICS ====================
    ("Degree",
     "Spring combinations: Series 1/k_eq = 1/k1 + 1/k2; Parallel k_eq = k1 + k2. Period T = 2 pi sqrt(m / k_eq).",
     ["How do spring constants combine in series and in parallel?", "If you cut a spring in half, what happens to its spring constant k?"],
     "Springs in parallel share the load so their stiffness adds: k total equals k one plus k two. Springs in series stretch together so their reciprocals add: one over k total equals one over k one plus one over k two. Cutting a uniform spring in half doubles its spring constant k."),
    ("Degree",
     "Laplace's correction for speed of sound in gas: sound propagation is adiabatic, so v = sqrt(gamma P / rho) = sqrt(gamma R T / M).",
     ["Why did Newton's formula for speed of sound fail and how did Laplace fix it?", "How does speed of sound in air depend on temperature and pressure?"],
     "Newton assumed sound waves compress air isothermally, which gave a speed too low by about sixteen percent. Laplace realized sound compressions happen too fast for heat to escape, making the process adiabatic, so v equals the square root of gamma P over rho. At constant temperature, speed of sound in an ideal gas is independent of pressure and rises as the square root of absolute temperature T."),
    ("Degree",
     "Organ pipes: Open pipe has all harmonics f_n = n v / (2 L). Closed pipe (one end closed) has only odd harmonics f_n = (2n - 1) v / (4 L).",
     ["Compare the harmonics of an open organ pipe and a closed organ pipe.", "Why does a closed organ pipe produce only odd harmonics?"],
     "An open organ pipe has antinodes at both ends, so it supports all integer harmonics with fundamental frequency v over two L. A closed pipe has a node at the closed end and an antinode at the open end, fitting only odd multiples of a quarter wavelength—so it has fundamental v over four L and produces only odd harmonics, making an open pipe sound richer."),
    ("Degree",
     "Beats: f_beat = |f1 - f2| when two slightly different frequencies interfere. Doppler effect: f' = f * (v +- v_o) / (v -+ v_s).",
     ["What are acoustic beats and how is beat frequency calculated?", "Explain the Doppler effect when an ambulance siren passes you."],
     "Beats are periodic rises and falls in loudness when two sound waves of slightly different frequencies interfere, with beat frequency equal to the absolute difference f one minus f two. In the Doppler effect, an approaching siren compresses sound waves so you hear a higher pitch, and once it passes and moves away, the waves stretch out so the pitch drops sharply."),
    ("Degree",
     "Transverse wave speed on a stretched string: v = sqrt(T / mu), where T is tension and mu is mass per unit length.",
     ["What determines the speed of a wave on a stretched guitar string?", "How does doubling the tension affect wave speed on a string?"],
     "Wave speed on a stretched string equals the square root of tension T divided by linear mass density mu. Tightening a guitar string increases T and raises the pitch, while thicker strings have larger mu and produce lower notes. Doubling tension increases wave speed by the square root of two."),

    # ==================== GAP #6: NCERT CLASS 10 SCIENCE & SCERT CLASS 8-10 FULL COVERAGE ====================
    ("Student",
     "NCERT Class 10 Light: Mirror formula 1/f = 1/v + 1/u, m = -v/u. Lens formula 1/f = 1/v - 1/u, m = v/u. Refractive index n = c / v.",
     ["What is the difference between the mirror formula and the lens formula?", "Why do stars twinkle at night while planets do not?"],
     "The mirror formula is one over f equals one over v plus one over u, whereas the lens formula has a minus sign: one over f equals one over v minus one over u. Stars twinkle because they are distant point sources whose light bends erratically through shifting layers of Earth's atmosphere, while planets look like tiny extended discs whose fluctuations average out."),
    ("Student",
     "NCERT Class 10 Electricity: Resistivity rho = R A / L depends only on material and temperature. Commercial unit of energy: 1 kWh = 3.6 x 10^6 J.",
     ["How is resistance different from resistivity?", "How many joules are in one kilowatt-hour of electricity?"],
     "Resistance depends on a wire's length, thickness, and material, whereas resistivity is an intrinsic property of the material alone that only changes with temperature. One kilowatt-hour—one unit on your home electricity bill—equals one thousand watts for three thousand six hundred seconds, which is three point six million joules."),
    ("Student",
     "NCERT Class 10 Domestic Circuits: Indian household AC is 220 V at 50 Hz. Appliances are wired in parallel. Earthing prevents electric shock; fuse/MCB stops overloading and short circuits.",
     ["Why are home appliances connected in parallel instead of series?", "What is the purpose of the green earth wire in a 3-pin plug?"],
     "Home appliances are wired in parallel so every device receives the full two hundred twenty volts independently and can be switched on or off without shutting down the rest of the house. The green earth wire connects metal appliance bodies safely to the ground so if a live wire touches the casing, huge current trips the fuse immediately instead of shocking you."),
    ("Student",
     "Fleming's Left-Hand Rule gives force direction on a current in a magnetic field (motor). Fleming's Right-Hand Rule gives induced current direction when a conductor moves in a field (generator).",
     ["When do you use Fleming's left-hand rule versus Fleming's right-hand rule?", "What is the difference between an AC generator and a DC generator?"],
     "Use Fleming's left-hand rule for electric motors to find the direction of mechanical force on a current-carrying wire in a magnetic field. Use Fleming's right-hand rule for generators to find the direction of induced current when you move a wire through a magnetic field. An AC generator uses two full slip rings, whereas a DC generator uses a split-ring commutator."),

    # ==================== GAP #7: WORKED STEP-BY-STEP NUMERICAL PROBLEMS (JEE / NEET / NCERT) ====================
    ("Degree",
     "Projectile motion: R = u^2 sin(2 theta) / g, H_max = u^2 sin^2(theta) / (2 g). For u = 20 m/s, theta = 30 deg, g = 10 m/s^2: H_max = 5 m, T = 2 s, R = 20 sqrt(3) = 34.64 m.",
     ["A ball is thrown at 20 meters per second at 30 degrees with g equals 10. Find its maximum height and time of flight."],
     "Let us solve this step by step. The vertical speed is u sine thirty, which is twenty times zero point five, giving ten meters per second. Time of flight is two u y divided by g, which is twenty divided by ten, equal to two seconds. Maximum height is u y squared divided by two g, which is one hundred divided by twenty, giving five meters."),
    ("Degree",
     "Carnot engine: T_H = 600 K, T_C = 300 K -> eta = 1 - 300/600 = 0.50 (50%). If Q_H = 1000 J, W = 500 J, Q_C = 500 J.",
     ["A Carnot engine operates between 600 kelvin and 300 kelvin and absorbs 1000 joules of heat. Find its efficiency and work done."],
     "Carnot efficiency equals one minus T cold divided by T hot. Dividing three hundred by six hundred gives zero point five, so efficiency is one minus zero point five, which is fifty percent. Since it absorbs one thousand joules from the hot reservoir, the useful work output is fifty percent of one thousand, giving five hundred joules, and five hundred joules are rejected to the cold sink."),
    ("Degree",
     "Hydrogen Bohr transition n=2 to n=1: E_1 = -13.6 eV, E_2 = -3.4 eV, Delta E = 10.2 eV, lambda = 1240 / 10.2 = 121.6 nm (ultraviolet Lyman-alpha).",
     ["Calculate the photon energy emitted when an electron in hydrogen jumps from n equals 2 to n equals 1."],
     "In hydrogen, the energy of level n is minus thirteen point six divided by n squared electron volts. For n equals two, E two is minus three point four electron volts, and for n equals one, E one is minus thirteen point six electron volts. Subtracting gives an emitted photon energy of ten point two electron volts, which corresponds to an ultraviolet wavelength of about one hundred twenty-two nanometers."),
    ("Degree",
     "de Broglie wavelength of an electron accelerated through V = 100 volts: lambda = 12.27 / sqrt(V) Angstrom = 1.227 Angstrom.",
     ["Find the de Broglie wavelength of an electron accelerated from rest through 100 volts."],
     "For an electron accelerated through potential difference V, the shortcut formula for de Broglie wavelength is twelve point two seven divided by the square root of V in angstroms. Since the square root of one hundred is ten, dividing twelve point two seven by ten gives one point two two seven angstroms, which is right around atomic spacing."),
    ("Degree",
     "Photoelectric effect: photon energy E = 5 eV, work function phi = 2.2 eV -> K_max = 2.8 eV, stopping potential V_0 = 2.8 V.",
     ["Light of photon energy 5 electron volts hits a metal with work function 2.2 electron volts. Find the maximum kinetic energy and stopping potential."],
     "By Einstein's photoelectric equation, maximum kinetic energy equals photon energy minus work function. Subtracting two point two from five electron volts gives two point eight electron volts. Dividing by the electron charge gives a stopping potential of exactly two point eight volts."),
    ("Degree",
     "Radioactive half-life: T_1/2 = 10 days. After t = 30 days (n = 3 half-lives), remaining fraction N / N_0 = (1/2)^3 = 1/8 = 12.5%.",
     ["A radioactive sample has a half-life of 10 days. What fraction remains after 30 days?"],
     "Divide total time thirty days by the ten-day half-life to get exactly three half-lives. The remaining fraction is one half raised to the power three, which is one eighth, or twelve point five percent of the original nuclei."),
    ("Degree",
     "Resistors in parallel: 6 ohm and 3 ohm in parallel -> R_eq = (6 * 3) / (6 + 3) = 2 ohm. With 12 V battery, total current I = 12 / 2 = 6 A.",
     ["A 6 ohm resistor and a 3 ohm resistor are connected in parallel across a 12 volt battery. Find the equivalent resistance and total current."],
     "For two resistors in parallel, equivalent resistance is product over sum: six times three is eighteen, divided by six plus three which is nine, giving two ohms. By Ohm's law, total current is twelve volts divided by two ohms, which is six amperes."),
    ("Degree",
     "Capacitor energy: C = 4 microfarads, V = 100 V -> U = 1/2 C V^2 = 0.5 * 4e-6 * 10000 = 0.02 J = 20 mJ.",
     ["Calculate the energy stored in a 4 microfarad capacitor charged to 100 volts."],
     "Energy stored in a capacitor is one half C V squared. Squaring one hundred gives ten thousand. Multiplying one half by four microfarads by ten thousand gives zero point zero two joules, or twenty millijoules."),
    ("Degree",
     "Convex lens numerical: f = +20 cm, u = -30 cm -> 1/v = 1/20 + 1/(-30) = 1/60 -> v = +60 cm (real, inverted, magnified m = -2).",
     ["An object is placed 30 centimeters in front of a convex lens of focal length 20 centimeters. Where is the image formed?"],
     "Using the sign convention, object distance u is minus thirty centimeters and focal length f is plus twenty centimeters. From the lens formula, one over v equals one over f plus one over u, which is one over twenty minus one over thirty, equal to one over sixty. So the image forms sixty centimeters behind the lens—real, inverted, and magnified twice in size."),
    ("Degree",
     "Transformer numerical: V_p = 220 V, N_p = 1000, N_s = 100 -> V_s = 220 * (100/1000) = 22 V (step-down). If I_s = 2 A (ideal), I_p = 0.2 A.",
     ["An ideal transformer has 1000 primary turns and 100 secondary turns connected to 220 volts. Find the secondary voltage."],
     "In an ideal transformer, the voltage ratio equals the turns ratio: V secondary over V primary equals N secondary over N primary. Multiplying two hundred twenty volts by one hundred over one thousand gives twenty-two volts, so this is a step-down transformer."),
    ("Degree",
     "Relativistic time dilation: v = 0.6 c -> gamma = 1 / sqrt(1 - 0.36) = 1 / 0.8 = 1.25. If proper time is 4 years, Earth time is 1.25 * 4 = 5 years.",
     ["A spaceship travels at 0.6c for 4 years on its own clock. How much time passes on Earth?"],
     "First compute the Lorentz factor gamma: one minus zero point six squared is one minus zero point three six, which is zero point six four. Its square root is zero point eight, so gamma equals one divided by zero point eight, which is one point two five. Multiplying four years by one point two five shows that five years pass on Earth."),
    ("Degree",
     "Error propagation numerical: Z = A^2 B / C^3 with errors A=1%, B=2%, C=1% -> max % error in Z = 2(1%) + 1(2%) + 3(1%) = 7%.",
     ["If Z equals A squared times B divided by C cubed, and percentage errors in A, B, and C are 1%, 2%, and 1%, find the maximum percentage error in Z."],
     "Multiply each quantity's percentage error by the absolute value of its exponent and add them all together. That gives two times one percent for A, plus one times two percent for B, plus three times one percent for C, totaling seven percent maximum error in Z."),
    ("Degree",
     "Cyclotron numerical: proton speed v = 1e6 m/s, B = 0.1 T, m/q = 1.04e-8 kg/C -> r = m v / (q B) = 0.104 m = 10.4 cm.",
     ["A proton moves at 10 to the 6 meters per second perpendicular to a 0.1 tesla magnetic field. Roughly what is its circular radius?"],
     "The cyclotron radius is m v divided by q B. Using a proton's mass-to-charge ratio of about one point zero four times ten to the minus eight kilograms per coulomb, multiplying by ten to the six and dividing by zero point one tesla gives a radius of about zero point one zero four meters, or roughly ten point four centimeters."),
    ("Degree",
     "Young's double-slit numerical: lambda = 600 nm, D = 1 m, d = 1 mm -> fringe width beta = lambda D / d = 6e-7 * 1 / 1e-3 = 0.6 mm.",
     ["In Young's double-slit experiment with wavelength 600 nanometers, screen distance 1 meter, and slit spacing 1 millimeter, find the fringe width."],
     "Fringe width beta equals lambda D divided by d. Converting to meters, six hundred nanometers is six times ten to the minus seven meters, and one millimeter is ten to the minus three meters. Dividing gives six times ten to the minus four meters, which is zero point six millimeters between bright fringes."),
    ("Degree",
     "Bernoulli pressure drop numerical: water (rho = 1000 kg/m^3) speeds up from v1 = 2 m/s to v2 = 4 m/s in a horizontal pipe -> Delta P = 1/2 * 1000 * (16 - 4) = 6000 Pa = 6 kPa.",
     ["Water flows horizontally and speeds up from 2 meters per second to 4 meters per second. How much does its pressure drop?"],
     "By Bernoulli's equation for horizontal flow, the pressure drop equals one half rho times v two squared minus v one squared. Four squared minus two squared is sixteen minus four, which is twelve. Multiplying one half by one thousand kilograms per cubic meter by twelve gives a pressure drop of six thousand pascals, or six kilopascals."),
]


def main() -> None:
    new_rows = []
    new_pre_lines = []
    for base_level, fact, questions, answer in GAP_QA:
        alt_level = "Degree" if base_level == "Student" else ("PhD" if base_level == "Degree" else "Degree")
        for lv in [base_level, alt_level]:
            for q in questions:
                prompt = f"{LEVEL_PREFIXES[lv]}\n<|facts|>\n- {fact}\n<|q|>{q}\n<|a|>"
                full_ans = (
                    "<think>1. Identify the exact physics law or numerical steps required. "
                    "2. Work through the formula and units clearly in natural spoken English.</think>\n"
                    + answer
                )
                new_rows.append({
                    "prompt": prompt,
                    "answer": full_ans,
                    "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
                    "source": f"{TAG}_{GAP_MARKER}",
                })
        # Also include a fact-free version for foundational recall without uploaded notes
        q0 = questions[0]
        prompt0 = f"{LEVEL_PREFIXES[base_level]}\n<|facts|>\n- (none)\n<|q|>{q0}\n<|a|>"
        full_ans0 = (
            "<think>1. Recall the fundamental physics principle directly. "
            "2. State the formula, units, and physical intuition cleanly in spoken English.</think>\n"
            + answer
        )
        new_rows.append({
            "prompt": prompt0,
            "answer": full_ans0,
            "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
            "source": f"{TAG}_{GAP_MARKER}",
        })
        new_pre_lines.append(f"{fact} {answer}")

    # 1. Update data/vana_self_learn.jsonl (replace previous GAP7_MASTERY_V1 if re-run)
    sl_path = DATA_DIR / "vana_self_learn.jsonl"
    existing_sl = [
        l.strip() for l in sl_path.open(encoding="utf-8")
        if l.strip() and GAP_MARKER not in l
    ] if sl_path.exists() else []
    for r in new_rows:
        existing_sl.append(json.dumps(r, ensure_ascii=False))
    with sl_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(existing_sl) + "\n")

    # 2. Merge into train.jsonl, val.jsonl, pretrain_physics.txt (deduplicated)
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    pre_path = DATA_DIR / "pretrain_physics.txt"

    existing_train = [l.strip() for l in train_path.open(encoding="utf-8") if l.strip() and GAP_MARKER not in l]
    existing_val = [l.strip() for l in val_path.open(encoding="utf-8") if l.strip() and GAP_MARKER not in l]
    rng = random.Random(77)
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

    print(f"Added {len(new_rows):,} Gap 1-7 Mastery + Worked Numerical rows!")
    print(f"  vana_self_learn.jsonl : {len(existing_sl):,} rows")
    print(f"  train.jsonl           : {len(existing_train):,} rows (+{add_tr})")
    print(f"  val.jsonl             : {len(existing_val):,} rows (+{add_va})")
    print(f"  pretrain_physics.txt  : {len(existing_pre):,} lines (+{add_pre})")
    print(f"  colab_physics_data.zip: {zip_out.stat().st_size / (1024*1024):.2f} MB (CRC OK)")


if __name__ == "__main__":
    main()
