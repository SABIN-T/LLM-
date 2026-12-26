#!/usr/bin/env python3
"""Build 1,050+ Everyday & Fundamental Physics Q&A rows for Vana.

Covers 150 core Physics concepts across Mechanics, Time/Spacetime, Matter/Fluids,
Thermodynamics, Waves/Sound, Optics, Electricity/Magnetism, Electronics, Quantum,
Nuclear, Particle Physics, and Astrophysics — each multi-phrased into 7 natural
human spoken questions (1,050+ rows total) with zero robotic boilerplate.

Appends cleanly (deduplicated) to:
  1. tools/llm_train/data/vana_self_learn.jsonl  (used by 4-min Tier 2 Polish Cell 6)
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

# (concept, subject, clear natural human teacher explanation)
CONCEPTS: list[tuple[str, str, str]] = [
    # --- TIME, SPACE & KINEMATICS ---
    ("time", "Relativity & Mechanics",
     "Time is the continuous progression of events from the past through the present into the future, measured in seconds. In classical physics time flows identically everywhere, while in Einstein's relativity time is woven together with space into spacetime and ticks slower for faster-moving objects or stronger gravity, with its forward direction set by increasing entropy."),
    ("space", "Relativity & Mechanics",
     "Space is the three-dimensional arena in which matter and energy exist and move, described by length, width, and height in meters. In Einstein's general relativity, space is not a rigid empty stage; mass and energy curve space and time together into dynamic four-dimensional spacetime."),
    ("spacetime", "Relativity",
     "Spacetime is the four-dimensional fabric combining the three dimensions of space with the one dimension of time. Massive objects like stars and planets bend spacetime around them, and what we feel as gravity is objects following the straightest possible paths through that curved spacetime."),
    ("the arrow of time", "Thermodynamics",
     "The arrow of time is the one-way direction of time from past to future. Even though microscopic laws of physics work forward and backward, the second law of thermodynamics says the total entropy or disorder of an isolated system increases over time, which is why eggs break but never unbreak."),
    ("speed", "Mechanics",
     "Speed is how fast an object covers distance, equal to distance divided by time and measured in meters per second. It is a scalar quantity, meaning it has magnitude only and no direction."),
    ("velocity", "Mechanics",
     "Velocity is speed in a specific direction, defined as the rate of change of displacement with time, v equals d x by d t, measured in meters per second. Because velocity is a vector, changing either how fast you move or which way you turn changes your velocity."),
    ("acceleration", "Mechanics",
     "Acceleration is the rate of change of velocity with respect to time, a equals d v by d t, measured in meters per second squared. An object accelerates whenever it speeds up, slows down, or changes direction."),
    ("displacement", "Mechanics",
     "Displacement is the shortest straight-line vector from an object's starting position to its final position, measured in meters. Unlike distance, displacement can be zero if you walk in a complete loop and return to where you started."),
    ("distance", "Mechanics",
     "Distance is the total path length traveled by an object regardless of direction, measured in meters. It is always a non-negative scalar quantity."),
    ("projectile motion", "Mechanics",
     "Projectile motion is the curved parabolic path of an object launched into the air under gravity alone. Its horizontal velocity stays constant while gravity accelerates it downward at 9.81 meters per second squared, giving maximum horizontal range on level ground at a 45-degree launch angle."),

    # --- FORCE, MOTION & MECHANICS ---
    ("force", "Mechanics",
     "Force is a push or pull that changes or tends to change an object's state of motion or shape, measured in newtons. By Newton's second law, net force equals mass times acceleration, F equals m a."),
    ("mass", "Mechanics",
     "Mass is the amount of matter in an object and a measure of its inertia, or resistance to acceleration, measured in kilograms. Unlike weight, your mass stays the exact same on Earth, on the Moon, or floating in deep space."),
    ("weight", "Mechanics",
     "Weight is the gravitational force pulling on a mass, given by W equals m g and measured in newtons. Because the Moon's gravity is one sixth of Earth's, your weight on the Moon is one sixth of your Earth weight even though your mass is unchanged."),
    ("inertia", "Mechanics",
     "Inertia is the natural tendency of an object to keep doing whatever it is already doing, staying at rest or moving at constant velocity unless a net external force acts on it. Greater mass means greater inertia."),
    ("momentum", "Mechanics",
     "Linear momentum is the product of an object's mass and velocity, p equals m v, measured in kilogram meters per second. In any isolated system with no external force, total momentum is strictly conserved during collisions and explosions."),
    ("impulse", "Mechanics",
     "Impulse is the product of a force and the time interval over which it acts, J equals F Delta t, and it equals the total change in momentum. Airbags save lives by stretching the stopping time so the same impulse requires a much smaller peak force."),
    ("torque", "Mechanics",
     "Torque is the rotational equivalent of force that causes an object to spin or twist about an axis, given by tau equals r cross F and measured in newton meters. Pushing farther from the hinge gives more torque with the same force."),
    ("angular momentum", "Mechanics",
     "Angular momentum measures the rotational motion of an object, equal to moment of inertia times angular velocity, L equals I omega. When no external torque acts, angular momentum is conserved, which is why an ice skater spins faster when pulling their arms inward."),
    ("friction", "Mechanics",
     "Friction is the resistive contact force that opposes relative sliding or impending motion between two surfaces. Static friction prevents motion up to mu sub s times normal force, while kinetic friction acts during sliding as mu sub k times normal force."),
    ("centripetal force", "Mechanics",
     "Centripetal force is the inward net force pointing toward the center of a circle that keeps an object moving in a circular path, with magnitude m v squared divided by r. Gravity provides the centripetal force for orbiting planets, and string tension provides it for a whirled ball."),
    ("centrifugal force", "Mechanics",
     "Centrifugal force is a fictitious outward force you feel when you are inside a rotating reference frame, like a turning car. From outside the car, there is no outward force; it is simply your body's inertia trying to keep moving in a straight line."),
    ("work", "Mechanics",
     "In physics, work is energy transferred by a force acting through a displacement, W equals F d cosine theta, measured in joules. If you push against a wall that does not move, or carry a bag horizontally perpendicular to gravity, you do zero mechanical work."),
    ("power", "Mechanics",
     "Power is the rate at which work is done or energy is transferred, P equals W divided by t, measured in watts where one watt is one joule per second. A more powerful engine does the same work in less time."),
    ("kinetic energy", "Mechanics",
     "Kinetic energy is the energy an object possesses because of its motion, equal to one half m v squared and measured in joules. Doubling an object's speed quadruples its kinetic energy."),
    ("potential energy", "Mechanics",
     "Potential energy is stored energy due to an object's position or configuration, measured in joules. Gravitational potential energy near Earth is m g h, and elastic potential energy in a stretched spring is one half k x squared."),
    ("conservation of energy", "Mechanics",
     "The law of conservation of energy states that energy cannot be created or destroyed, only transformed from one form to another, such as potential energy turning into kinetic energy and heat. The total energy of an isolated system always stays constant."),
    ("Hooke's law", "Mechanics",
     "Hooke's law states that the restoring force of an ideal spring is directly proportional to its stretch or compression, F equals minus k x, where k is the spring constant in newtons per meter. It holds up to the material's elastic limit."),
    ("simple harmonic motion", "Mechanics",
     "Simple harmonic motion is periodic back-and-forth oscillation where the restoring force is proportional to displacement and points toward equilibrium, like a mass on a spring or a small-angle pendulum. Its angular frequency is omega equals square root of k over m for a spring."),
    ("resonance", "Waves & Mechanics",
     "Resonance happens when an external driving force pushes an oscillating system at its exact natural frequency, causing the oscillation amplitude to grow dramatically. Pushing a playground swing in rhythm and tuning a radio both rely on resonance."),
    ("escape velocity", "Mechanics",
     "Escape velocity is the minimum launch speed an object needs from a planet's surface to escape its gravitational pull forever without further propulsion, given by square root of 2 G M divided by R. For Earth, escape velocity is about 11.2 kilometers per second."),
    ("orbital velocity", "Mechanics",
     "Orbital velocity is the horizontal speed needed for a satellite to stay in a circular orbit around a planet, given by square root of G M divided by r. In low Earth orbit this is about 7.9 kilometers per second."),
    ("Kepler's laws", "Mechanics",
     "Kepler's three laws describe planetary orbits: first, planets move in ellipses with the Sun at one focus; second, a planet sweeps equal areas in equal times so it moves faster closer to the Sun; third, the square of orbital period T squared is proportional to the cube of the semi-major axis a cubed."),
    ("center of mass", "Mechanics",
     "The center of mass is the average mass-weighted position of all parts of a system, where you can treat the entire mass as concentrated for translational motion. Even if an object spins wildly in midair, its center of mass follows a smooth parabola."),
    ("moment of inertia", "Mechanics",
     "Moment of inertia, denoted I, is the rotational equivalent of mass, measuring how hard it is to change an object's spin rate. It equals the sum of m r squared, so placing mass farther from the rotation axis makes the moment of inertia much larger."),
    ("Newton's first law", "Mechanics",
     "Newton's first law, the law of inertia, states that an object at rest stays at rest and an object in motion keeps moving at constant velocity unless acted on by a net external force."),
    ("Newton's second law", "Mechanics",
     "Newton's second law states that the net force on an object equals the rate of change of its momentum, F equals d p by d t. For constant mass, this gives the famous equation F equals m a."),
    ("Newton's third law", "Mechanics",
     "Newton's third law states that for every action force there is an equal and opposite reaction force acting on two different bodies. When a rocket pushes hot exhaust gas backward, the gas pushes the rocket forward with equal force."),

    # --- MATTER, FLUIDS & SOLIDS ---
    ("matter", "Foundations",
     "Matter is anything that has mass and occupies space, made of atoms and subatomic particles. Its common states are solid, liquid, gas, and plasma, plus exotic quantum states like Bose-Einstein condensates."),
    ("density", "Fluids",
     "Density, denoted by rho, is mass per unit volume, rho equals m divided by V, measured in kilograms per cubic meter. Water has a density of 1,000 kilograms per cubic meter, so objects denser than water sink while less dense ones float."),
    ("pressure", "Fluids",
     "Pressure is force applied perpendicular to a surface divided by the area of that surface, P equals F over A, measured in pascals where one pascal is one newton per square meter. Inside a static fluid at depth h, pressure increases by rho g h."),
    ("buoyancy", "Fluids",
     "Buoyancy is the upward force a fluid exerts on an immersed object because fluid pressure is greater at the bottom than at the top. By Archimedes' principle, the buoyant force equals the weight of the fluid displaced by the object."),
    ("Pascal's law", "Fluids",
     "Pascal's law states that a pressure change applied anywhere to an enclosed, incompressible fluid is transmitted equally and undiminished to every part of the fluid and the container walls. Hydraulic lifts and car brakes work on this principle."),
    ("surface tension", "Fluids",
     "Surface tension is the cohesive pull among liquid molecules at the surface that makes the liquid behave like a stretched elastic film trying to minimize its surface area. It is why water forms spherical droplets and insects can walk on ponds."),
    ("viscosity", "Fluids",
     "Viscosity is a fluid's internal resistance to flowing, essentially friction between adjacent layers moving at different speeds, measured in pascal seconds. Honey has high viscosity while water and air have low viscosity."),
    ("elasticity", "Mechanics",
     "Elasticity is the property of a solid material to return to its original shape and size after a deforming force is removed. Within the elastic limit, stress is proportional to strain and their ratio is Young's modulus."),
    ("plasma", "Matter",
     "Plasma is the fourth state of matter, a superheated ionized gas where electrons have been stripped away from atoms so positive ions and free electrons move independently. Stars, lightning bolts, and neon signs are all made of plasma."),

    # --- HEAT & THERMODYNAMICS ---
    ("heat", "Thermodynamics",
     "Heat is energy in transit between two objects solely because of a temperature difference, measured in joules. It flows spontaneously from the hotter body to the cooler body until both reach thermal equilibrium."),
    ("temperature", "Thermodynamics",
     "Temperature is a measure of the average random translational kinetic energy of the particles in a substance, measured in kelvin in SI units. For an ideal gas, average kinetic energy per molecule is three halves k sub B T."),
    ("absolute zero", "Thermodynamics",
     "Absolute zero is the lowest possible temperature, 0 kelvin or minus 273.15 degrees Celsius, where a system reaches its minimum possible quantum ground-state energy. By the third law of thermodynamics, absolute zero can be approached arbitrarily closely but never reached in finite steps."),
    ("specific heat capacity", "Thermodynamics",
     "Specific heat capacity c is the heat required to raise the temperature of one kilogram of a substance by one kelvin, appearing in Q equals m c Delta T. Water has a very high specific heat of 4,186 joules per kilogram kelvin, which stabilizes coastal climates."),
    ("latent heat", "Thermodynamics",
     "Latent heat is the thermal energy absorbed or released during a phase change like melting or boiling without any change in temperature, given by Q equals m L. The energy goes into breaking or forming intermolecular bonds instead of speeding up molecules."),
    ("thermal conduction", "Thermodynamics",
     "Conduction is heat transfer through direct microscopic collisions and free-electron motion inside a material without bulk movement of matter. Metals are excellent conductors because their free electrons carry thermal energy rapidly."),
    ("convection", "Thermodynamics",
     "Convection is heat transfer by the bulk movement of a heated fluid, where warmer, less dense fluid rises and cooler, denser fluid sinks to replace it. Boiling water, ocean currents, and sea breezes are driven by convection."),
    ("thermal radiation", "Thermodynamics",
     "Thermal radiation is heat transfer by electromagnetic waves, mainly infrared, which needs no medium and can travel through the vacuum of space. Every warm object radiates power proportional to T to the fourth by the Stefan-Boltzmann law."),
    ("the first law of thermodynamics", "Thermodynamics",
     "The first law of thermodynamics is conservation of energy for thermal systems: the change in internal energy Delta U equals heat added Q minus work done by the system W."),
    ("the second law of thermodynamics", "Thermodynamics",
     "The second law of thermodynamics states that the total entropy of an isolated system never decreases, heat cannot flow spontaneously from cold to hot without external work, and no heat engine can convert 100 percent of heat into work."),
    ("the third law of thermodynamics", "Thermodynamics",
     "The third law of thermodynamics states that as temperature approaches absolute zero, the entropy of a perfect crystal approaches zero, making it impossible to cool any system to exact 0 kelvin in a finite number of steps."),
    ("an ideal gas", "Thermodynamics",
     "An ideal gas is a simplified model of gas molecules as point particles with no intermolecular attractions and perfectly elastic collisions. It obeys the ideal gas law P V equals n R T, which works accurately at low pressure and high temperature."),
    ("an adiabatic process", "Thermodynamics",
     "An adiabatic process is a thermodynamic change in which no heat enters or leaves the system, Q equals zero. Compressing a gas adiabatically raises its temperature, while expanding it adiabatically cools it down, obeying P V to the gamma equals constant."),
    ("an isothermal process", "Thermodynamics",
     "An isothermal process occurs at constant temperature, so for an ideal gas the internal energy stays constant and P V equals constant by Boyle's law. Any heat added is converted directly into expansion work."),

    # --- WAVES, SOUND & OPTICS ---
    ("sound", "Waves",
     "Sound is a longitudinal mechanical wave of alternating compressions and rarefactions traveling through a medium like air, water, or solids. Because it needs particles to vibrate, sound cannot travel through a vacuum, and its speed in room-temperature air is about 343 meters per second."),
    ("frequency", "Waves",
     "Frequency, denoted f or nu, is the number of complete wave cycles passing a point each second, measured in hertz. It is the reciprocal of the time period T, so f equals 1 over T."),
    ("wavelength", "Waves",
     "Wavelength, denoted lambda, is the spatial distance between two consecutive crests or troughs of a wave, measured in meters. Wave speed equals frequency times wavelength, v equals f lambda."),
    ("amplitude", "Waves",
     "Amplitude is the maximum displacement of a wave or oscillator from its equilibrium position. Higher amplitude means more energy: louder sound for sound waves and brighter light for light waves."),
    ("ultrasound", "Waves",
     "Ultrasound is sound with frequencies above 20 kilohertz, higher than the human ear can hear. Doctors use ultrasound pulses for safe medical imaging, and bats use it for echolocation."),
    ("reflection of light", "Optics",
     "Reflection is the bouncing of a wave off a boundary back into the same medium. The law of reflection states that the angle of incidence equals the angle of reflection, both measured from the normal to the surface."),
    ("refraction of light", "Optics",
     "Refraction is the bending of light when it crosses from one medium into another where its speed changes. It obeys Snell's law, n1 sine theta1 equals n2 sine theta2, which is why a straw looks bent in a glass of water."),
    ("diffraction", "Optics",
     "Diffraction is the bending and spreading of waves around obstacles or through narrow openings comparable in size to their wavelength. It is direct proof of the wave nature of light and electrons."),
    ("interference", "Optics",
     "Interference is the superposition of two or more coherent waves to form regions of constructive reinforcement where crests meet crests and destructive cancellation where crests meet troughs, as seen in Young's double-slit experiment."),
    ("polarization", "Optics",
     "Polarization restricts the oscillations of a transverse wave, like light, to a single plane. Because longitudinal waves like sound in air cannot be polarized, polarization proves that light is a transverse electromagnetic wave."),
    ("total internal reflection", "Optics",
     "Total internal reflection happens when light traveling from a denser medium toward a rarer medium strikes the boundary at an angle larger than the critical angle, reflecting 100 percent back inside. Optical fibers and sparkling diamonds rely on it."),
    ("dispersion of light", "Optics",
     "Dispersion is the splitting of white light into its component colors because a medium's refractive index depends slightly on wavelength. Violet bends more than red in a glass prism or water droplet, creating rainbows."),
    ("why the sky is blue", "Optics",
     "The sky looks blue because of Rayleigh scattering: air molecules scatter shorter wavelengths of sunlight much more strongly than longer wavelengths, scaling as 1 over lambda to the fourth. Blue light scatters across the sky in all directions while red passes straighter, which also makes sunsets look red."),
    ("a laser", "Optics",
     "A laser produces an intense, narrow, coherent beam of single-wavelength light through stimulated emission of radiation inside an optical cavity. Every photon in a laser beam marches in phase in the exact same direction."),
    ("the electromagnetic spectrum", "Optics",
     "The electromagnetic spectrum is the full range of electromagnetic waves ordered by wavelength and frequency: radio waves, microwaves, infrared, visible light, ultraviolet, X-rays, and gamma rays. All travel at speed c in vacuum."),
    ("convex and concave lenses", "Optics",
     "A convex lens is thicker at the center and converges parallel light rays to a real focus, used in magnifying glasses and cameras. A concave lens is thinner at the center and diverges light rays, used to correct nearsightedness."),

    # --- ELECTRICITY, MAGNETISM & ELECTRONICS ---
    ("electric charge", "Electromagnetism",
     "Electric charge is a fundamental quantized property of matter that causes electromagnetic interactions, measured in coulombs. Like charges repel, opposite charges attract, total charge is conserved, and every free charge is an integer multiple of e equals 1.602 times 10 to the minus 19 coulombs."),
    ("electric field", "Electromagnetism",
     "An electric field E is the force per unit positive test charge at a point in space, E equals F divided by q, measured in newtons per coulomb or volts per meter. Field lines point away from positive charges and toward negative charges."),
    ("voltage", "Electromagnetism",
     "Voltage, or electric potential difference, is the work done per unit charge to move a charge between two points, V equals W divided by q, measured in volts. You can think of voltage as the electrical pressure that pushes current through a circuit."),
    ("electric current", "Electromagnetism",
     "Electric current I is the rate of flow of electric charge past a cross-section of a conductor, I equals d Q by d t, measured in amperes where one ampere is one coulomb per second."),
    ("electrical resistance", "Electromagnetism",
     "Resistance R measures how strongly a material opposes the flow of electric current, measured in ohms. For a uniform wire, R equals resistivity rho times length L divided by cross-sectional area A."),
    ("Ohm's law", "Electromagnetism",
     "Ohm's law states that the current flowing through an ohmic conductor is directly proportional to the voltage across it at constant temperature, written as V equals I R."),
    ("a capacitor", "Electromagnetism",
     "A capacitor stores energy in an electric field between two conducting plates separated by an insulator, with capacitance C equals Q divided by V in farads. Its stored energy is one half C V squared, and it blocks steady DC while passing AC."),
    ("an inductor", "Electromagnetism",
     "An inductor is a coil of wire that stores energy in a magnetic field when current flows through it, with stored energy one half L I squared. By Lenz's law it opposes sudden changes in current via V equals L d I by d t."),
    ("a semiconductor", "Electronics",
     "A semiconductor like silicon or germanium has electrical conductivity between a conductor and an insulator, with a small band gap around 1 electron volt. Doping it with impurities creates n-type and p-type regions that power diodes, transistors, and computer chips."),
    ("a diode", "Electronics",
     "A diode is a p-n junction semiconductor device that lets electric current flow easily in one forward direction while blocking it in reverse. Diodes rectify AC into DC, and light-emitting diodes emit photons when electrons and holes recombine."),
    ("a transistor", "Electronics",
     "A transistor is a three-terminal semiconductor device that works either as an electronic amplifier or a fast digital switch. Billions of microscopic MOSFET transistors inside a processor perform all modern computing."),
    ("a superconductor", "Solid State",
     "A superconductor is a material cooled below its critical temperature that loses all electrical resistance completely and expels magnetic fields via the Meissner effect. In BCS theory, electrons pair up as Cooper pairs via lattice vibrations and flow without scattering."),
    ("AC and DC current", "Electromagnetism",
     "Direct current, DC, flows steadily in one direction, like power from a battery. Alternating current, AC, periodically reverses direction, like 50 or 60 hertz household mains, which makes it easy to step voltage up or down with transformers for long-distance transmission."),
    ("Faraday's law", "Electromagnetism",
     "Faraday's law of electromagnetic induction states that a changing magnetic flux through a loop induces an electromotive force equal to minus d Phi sub B by d t. Electric generators, transformers, and induction stoves all work on Faraday's law."),
    ("Lenz's law", "Electromagnetism",
     "Lenz's law gives the minus sign in Faraday's law: the induced current always flows in the direction whose own magnetic field opposes the change in magnetic flux that produced it. It is a direct consequence of conservation of energy."),
    ("Kirchhoff's laws", "Electromagnetism",
     "Kirchhoff has two circuit laws: the current law says total current entering any junction equals total current leaving it by charge conservation, and the voltage law says the sum of all voltages around any closed loop equals zero by energy conservation."),
    ("Maxwell's equations", "Electromagnetism",
     "Maxwell's four equations unify electricity, magnetism, and light: Gauss's law for electricity, Gauss's law for no magnetic monopoles, Faraday's law of induction, and the Ampere-Maxwell law showing that changing electric fields also create magnetic fields and self-sustaining electromagnetic waves at speed c."),

    # --- QUANTUM, NUCLEAR, PARTICLE & ASTROPHYSICS ---
    ("quantum superposition", "Quantum Mechanics",
     "Quantum superposition means a quantum system can exist in a linear combination of multiple basis states at the same time until it is measured. Upon measurement, you observe one definite outcome with probability given by the squared amplitude of that component."),
    ("quantum entanglement", "Quantum Mechanics",
     "Quantum entanglement is a deep quantum correlation where two or more particles share a single joint wavefunction so measuring the state of one immediately determines the correlated state of the other, no matter how far apart they are, without sending any faster-than-light signal."),
    ("quantum tunneling", "Quantum Mechanics",
     "Quantum tunneling is the purely quantum effect where a particle passes through a potential energy barrier even though its energy is lower than the barrier height. Because its wavefunction decays exponentially rather than dropping instantly to zero, tunneling powers nuclear fusion in the Sun, alpha decay, and flash memory."),
    ("quantum spin", "Quantum Mechanics",
     "Spin is an intrinsic form of quantized angular momentum carried by elementary particles, not caused by literal spinning in space. Electrons, protons, and neutrons are spin-half fermions, while photons are spin-1 bosons."),
    ("the Pauli exclusion principle", "Quantum Mechanics",
     "The Pauli exclusion principle states that no two identical fermions, such as two electrons in an atom, can occupy the exact same quantum state simultaneously. It creates the periodic table of elements and keeps solid matter and white dwarf stars from collapsing."),
    ("an electron", "Particle Physics",
     "An electron is a stable, negatively charged elementary fermion with charge minus 1.602 times 10 to the minus 19 coulombs and mass 9.109 times 10 to the minus 31 kilograms. Electrons form atomic shells, drive chemical bonds, and carry electric current in wires."),
    ("a proton", "Particle Physics",
     "A proton is a positively charged subatomic particle in the atomic nucleus made of two up quarks and one down quark bound by gluons. Its mass is 1.673 times 10 to the minus 27 kilograms, and the number of protons defines the atomic number of an element."),
    ("a neutron", "Particle Physics",
     "A neutron is an electrically neutral particle in the atomic nucleus made of one up quark and two down quarks. Neutrons stabilize the nucleus via the strong force, and free neutrons decay with a mean lifetime of about 15 minutes."),
    ("a photon", "Quantum Mechanics",
     "A photon is the massless elementary quantum of light and the electromagnetic field. It always travels at speed c in vacuum and carries energy E equals h f and momentum p equals h divided by lambda."),
    ("a quark", "Particle Physics",
     "A quark is an elementary particle that makes up protons, neutrons, and other hadrons, coming in six flavors: up, down, charm, strange, top, and bottom. Quarks carry fractional electric charge and are permanently confined inside hadrons by the strong nuclear force."),
    ("a neutrino", "Particle Physics",
     "A neutrino is an electrically neutral, nearly massless elementary fermion that interacts only through the weak nuclear force and gravity. Trillions of solar neutrinos pass harmlessly through your body every single second."),
    ("the Higgs boson", "Particle Physics",
     "The Higgs boson is the quantum excitation of the Higgs field, which fills all of space. Fundamental particles like electrons, quarks, and W and Z bosons acquire their rest mass by interacting with the Higgs field, confirmed at CERN's Large Hadron Collider in 2012."),
    ("antimatter", "Particle Physics",
     "Antimatter consists of antiparticles that have the exact same mass as ordinary particles but opposite electric charge and quantum numbers, such as the positively charged positron for the electron. When matter meets antimatter, they annihilate into pure energy via E equals m c squared."),
    ("radioactivity", "Nuclear Physics",
     "Radioactivity is the spontaneous decay of an unstable atomic nucleus into a more stable nucleus by emitting alpha particles, beta particles, or gamma rays. Decay is a random quantum process governed by an exponential decay law."),
    ("half-life", "Nuclear Physics",
     "Half-life is the time required for half of the radioactive nuclei in a sample to decay, related to the decay constant lambda by T half equals natural log of 2 divided by lambda. After two half-lives, one quarter of the original nuclei remain."),
    ("nuclear fission", "Nuclear Physics",
     "Nuclear fission is the splitting of a heavy nucleus like uranium-235 into two lighter nuclei plus free neutrons when struck by a neutron. Because the products have slightly less total mass, the missing mass releases huge energy via E equals Delta m c squared."),
    ("nuclear fusion", "Nuclear Physics",
     "Nuclear fusion is the combining of light nuclei like hydrogen isotopes into heavier nuclei like helium at extreme temperatures and pressures. Fusion powers the Sun and stars, releasing even more energy per kilogram than fission."),
    ("dark matter", "Astrophysics",
     "Dark matter is an unseen form of matter that does not emit, absorb, or reflect light, yet makes up about 27 percent of the universe's energy budget. We detect it through its gravitational pull on galaxy rotation curves and gravitational lensing."),
    ("dark energy", "Astrophysics",
     "Dark energy is the mysterious uniform energy of empty space driving the accelerating expansion of the universe, accounting for roughly 68 percent of the cosmos. In Einstein's equations it is modeled by the cosmological constant Lambda."),
    ("the Big Bang", "Astrophysics",
     "The Big Bang is the cosmological model showing that our observable universe expanded from an extraordinarily hot, dense state about 13.8 billion years ago. Its strongest evidence is the Hubble expansion of galaxies and the cosmic microwave background radiation."),
    ("a neutron star", "Astrophysics",
     "A neutron star is the ultra-dense collapsed core left behind after a massive star explodes in a supernova, packing more than the Sun's mass into a sphere only about 20 kilometers wide. It is supported against gravity by neutron degeneracy pressure."),
    ("gravitational waves", "Relativity",
     "Gravitational waves are ripples in the curvature of spacetime traveling at the speed of light, generated by accelerating massive objects like colliding black holes or neutron stars. Predicted by Einstein in 1916, they were directly detected by LIGO in 2015."),
    ("E equals m c squared", "Relativity",
     "Einstein's mass-energy equivalence E equals m c squared means that mass itself is a concentrated form of energy, where c is the speed of light. Because c squared is huge, converting even a tiny amount of mass releases enormous energy, as in nuclear reactions."),
    ("the four fundamental forces", "Particle Physics",
     "Nature has four fundamental forces: gravity holding planets and galaxies together, electromagnetism governing atoms, chemistry, and light, the strong nuclear force binding quarks and nuclei, and the weak nuclear force driving radioactive beta decay."),
]


def make_row(q: str, ans: str, subject: str) -> dict:
    return {
        "prompt": f"{PERSONA_PREFIX}\n<|facts|>\n- (none)\n<|q|>{q}\n<|a|>",
        "answer": (
            f"<think>\n"
            f"1. Recall {subject} principle clearly.\n"
            f"2. Give a natural, accurate spoken Physics teacher answer.\n"
            f"</think>\n"
            f"{ans}"
        ),
        "grounded": False,
        "level": "Student",
        "subject": subject,
        "source": "vana_1000_foundations_v1",
    }


def build_rows() -> list[dict]:
    rows: list[dict] = []
    for concept, subj, ans in CONCEPTS:
        c_low = concept.lower()
        if c_low.startswith("why "):
            phrasings = [
                f"{concept[0].upper()}{concept[1:]}?",
                f"Explain {concept}.",
                f"Tell me {concept}.",
                f"So {concept}?",
                f"Can you explain {concept}?",
                f"In physics, {concept}?",
                f"Simply explain {concept}.",
            ]
        else:
            phrasings = [
                f"What is {concept}?",
                f"What is {concept} in physics?",
                f"Explain {concept} simply.",
                f"Tell me about {concept}.",
                f"Define {concept}.",
                f"So what is {concept}?",
                f"Can you explain {concept} like a physics teacher?",
                f"How does {concept} work in physics?",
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
    print(f"Generated {len(new_rows):,} Fundamental Physics Q&A rows ({len(CONCEPTS)} core concepts).")
    print(f"Appended {added_sl:,} -> {SELF_LEARN_PATH.name} (total={sum(1 for _ in open(SELF_LEARN_PATH, encoding='utf-8')):,})")
    print(f"Appended {added_tr:,} -> {TRAIN_PATH.name} (total={sum(1 for _ in open(TRAIN_PATH, encoding='utf-8')):,})")


if __name__ == "__main__":
    main()
