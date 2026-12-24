"""
Synthetic Grounded Fact-Rewriting Q&A Dataset Generator for ESP32-S3 TinyLLM.

Generates training & validation JSONL files teaching a 10M-15M parameter transformer to:
  1. Rewrite retrieved facts into short, fluent spoken answers.
  2. Ignore irrelevant distractor facts returned in top-k retrieval.
  3. Refuse cleanly ("I do not have that information in my memory.") when the
     retrieved facts do not contain the answer (anti-hallucination).

Prompt format (must match components/tiny_llm/src/tiny_llm_runtime.c):
  <|facts|>
  - {fact_1}
  - {fact_2}
  - {fact_3}
  <|q|>{question}
  <|a|>{answer}<|eos|>
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

ABSTENTION_REPLIES = [
    "I do not have information about that in your uploaded notes yet.",
    "I checked your stored notes and do not have that saved yet, so I will not guess.",
    "Not found in your stored notes.",
]

# Student-mentor human-friend behavioral phrasing (strictly NO emojis — patient, encouraging, exam-ready)
EMPATHETIC_PREFIXES = [
    "Hey, take a slow breath—this gets way easier once we take it one step at a time. ",
    "No stress at all—let us break this down calmly together. ",
    "Totally normal to need a quick review before an exam. ",
]
WARM_PREFIXES = [
    "Nice question—you are really connecting the dots here. ",
    "Glad you asked that. ",
    "You are making solid progress—here is the clear idea: ",
]
FRIEND_PREFIXES = [
    "Sure, here is the simple idea: ",
    "Think of it this way: ",
    "In plain words, ",
    "",
]


def make_templates() -> List[Tuple[str, List[str], List[str]]]:
    """Returns a pool of (fact, [question_variants], [grounded_answer_variants])."""
    names = ["Alice", "Bob", "Sarah", "David", "Maya", "Liam", "Priya", "Noah", "Elena", "Sam"]
    rooms = ["workshop", "kitchen", "garage", "living room", "bedroom", "office", "basement", "balcony"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    times = ["7:30 AM", "8:15 AM", "9:00 AM", "10:30 AM", "1:00 PM", "3:00 PM", "5:45 PM", "7:00 PM"]
    codes = ["4419", "7842", "9910", "2058", "6134", "8821", "3507", "1492"]
    passwords = ["BlueTiger42", "SolarWave99", "PineTree17", "RedFox88", "RiverStone5", "CloudNine23"]
    pets = [("Cooper", "golden retriever"), ("Milo", "tabby cat"), ("Luna", "beagle"), ("Max", "husky")]
    items = ["spare keys", "espresso beans", "soldering iron", "first aid kit", "passport", "flash drive"]
    places = ["top left kitchen cabinet", "blue ceramic pot", "desk drawer", "hallway closet", "red toolbox"]
    allergies = ["peanuts", "shellfish", "dairy", "gluten", "tree nuts", "strawberries"]
    temps = ["19", "20", "21", "22", "23", "24"]
    cities = ["Seattle", "Boston", "Austin", "Denver", "Chicago", "Tokyo", "London", "Berlin"]
    flights = ["UA402", "DL118", "AA735", "SW209", "BA084"]
    phones = ["555-0194", "555-0142", "555-0188", "555-0127", "555-0163"]
    boards = [
        ("ESP32-S3", "8 MB PSRAM and 16 MB flash"),
        ("Raspberry Pi Zero", "512 MB RAM and a 1 GHz CPU"),
        ("STM32H7", "1 MB SRAM and 2 MB flash"),
    ]

    pool: List[Tuple[str, List[str], List[str]]] = []

    # 1. Wi-Fi passwords
    for room in rooms:
        pw = random.choice(passwords)
        fact = f"The {room} Wi-Fi password is {pw}."
        qs = [
            f"What is the {room} wifi password?",
            f"Tell me the password for the {room} Wi-Fi.",
            f"Do you know the {room} wifi pass?",
        ]
        ans = [
            f"The {room} Wi-Fi password is {pw}.",
            f"The password for the {room} Wi-Fi is {pw}.",
        ]
        pool.append((fact, qs, ans))

    # 2. Door / gate codes
    for target in ["front gate", "garage door", "shed lock", "back door", "alarm panel"]:
        code = random.choice(codes)
        fact = f"The {target} security code is {code}."
        qs = [
            f"What is the {target} code?",
            f"What is the security PIN for the {target}?",
        ]
        ans = [
            f"The {target} security code is {code}.",
            f"The code for the {target} is {code}.",
        ]
        pool.append((fact, qs, ans))

    # 3. Appointments & meetings
    for event in ["dentist appointment", "doctor visit", "team standup", "car service", "piano lesson"]:
        day = random.choice(days)
        t = random.choice(times)
        fact = f"The {event} is scheduled for {day} at {t}."
        qs = [
            f"When is the {event}?",
            f"What day and time is my {event}?",
        ]
        ans = [
            f"Your {event} is on {day} at {t}.",
            f"The {event} is scheduled for {day} at {t}.",
        ]
        pool.append((fact, qs, ans))

    # 4. Object locations
    for item in items:
        place = random.choice(places)
        fact = f"The {item} are kept in the {place}." if item.endswith("s") else f"The {item} is stored in the {place}."
        qs = [
            f"Where is the {item}?" if not item.endswith("s") else f"Where are the {item}?",
            f"Where did I put the {item}?",
        ]
        ans = [
            f"The {item} are in the {place}." if item.endswith("s") else f"The {item} is in the {place}.",
            f"You stored the {item} in the {place}.",
        ]
        pool.append((fact, qs, ans))

    # 5. Allergies & people
    for name in names:
        allergy = random.choice(allergies)
        fact = f"{name} is allergic to {allergy}."
        qs = [
            f"What is {name} allergic to?",
            f"Does {name} have any food allergies?",
        ]
        ans = [
            f"{name} is allergic to {allergy}.",
            f"{name} has an allergy to {allergy}.",
        ]
        pool.append((fact, qs, ans))

        phone = random.choice(phones)
        fact2 = f"{name}'s phone number is {phone}."
        qs2 = [f"What is {name}'s phone number?", f"How do I call {name}?"]
        ans2 = [f"{name}'s phone number is {phone}."]
        pool.append((fact2, qs2, ans2))

    # 6. Pets
    for pet_name, breed in pets:
        fact = f"My {breed} is named {pet_name}."
        qs = [f"What is my {breed}'s name?", "What is my pet's name?"]
        ans = [f"Your {breed} is named {pet_name}.", f"Your pet's name is {pet_name}."]
        pool.append((fact, qs, ans))

    # 7. Thermostat / temperatures
    for room in rooms[:5]:
        temp = random.choice(temps)
        fact = f"Set the {room} thermostat to {temp} degrees Celsius at night."
        qs = [
            f"What temperature should the {room} thermostat be set to?",
            f"What is the night temperature for the {room}?",
        ]
        ans = [
            f"The {room} thermostat should be set to {temp} degrees Celsius at night.",
            f"Set the {room} thermostat to {temp} degrees Celsius.",
        ]
        pool.append((fact, qs, ans))

    # 8. Flights
    for fl in flights:
        city = random.choice(cities)
        t = random.choice(times)
        term = random.choice(["A", "B", "C"])
        fact = f"Flight {fl} to {city} departs from Terminal {term} at {t}."
        qs = [
            f"When does flight {fl} to {city} depart?",
            f"Which terminal is flight {fl} leaving from?",
        ]
        ans = [
            f"Flight {fl} to {city} departs from Terminal {term} at {t}.",
        ]
        pool.append((fact, qs, ans))

    # 9. Hardware specs
    for board, spec in boards:
        fact = f"The {board} board has {spec}."
        qs = [f"What are the memory specs of the {board}?", f"How much memory does the {board} have?"]
        ans = [f"The {board} board has {spec}."]
        pool.append((fact, qs, ans))

    # 10. Recurring chores / schedules
    for chore in ["trash pickup", "recycling collection", "watering the tomato plants", "taking vitamin D3"]:
        day = random.choice(days)
        fact = f"Schedule for {chore} is every {day} morning."
        qs = [f"When is {chore}?", f"Which day is {chore}?"]
        ans = [f"{chore.capitalize()} is every {day} morning."]
        pool.append((fact, qs, ans))

    # 11. Science / textbook multi-fact synthesis & paraphrasing (teaches natural rewriting, not verbatim copy)
    science_topics = [
        (
            "Oscillation is the periodic to-and-fro motion of a body about its equilibrium position.",
            "The magnitude of maximum displacement to one side from equilibrium is called amplitude.",
            ["What is oscillation?", "Explain oscillation.", "Oscillation"],
            [
                "Oscillation is the repeated back-and-forth movement of an object around its resting balance point, and the farthest distance it moves to one side is its amplitude.",
                "In simple terms, oscillation refers to steady back-and-forth motion around a central resting position, with its widest swing called the amplitude.",
            ],
        ),
        (
            "Frequency is the number of complete oscillations occurring in one second.",
            "The SI unit of frequency is hertz (Hz).",
            ["What is frequency?", "Define frequency.", "Frequency"],
            [
                "Frequency tells you how many full cycles happen every second, and it is measured in hertz.",
                "Frequency refers to the count of complete back-and-forth cycles per second, measured in the unit hertz.",
            ],
        ),
        (
            "Refraction is the bending of light when it passes obliquely from one medium to another.",
            "Light bends because its speed changes in different media.",
            ["What is refraction?", "Why does refraction happen?", "Refraction"],
            [
                "Refraction is the change in direction of light as it enters a different material at an angle, which happens because light travels at different speeds in different media.",
            ],
        ),
        (
            "Ohm's law states that voltage equals current multiplied by resistance (V = I * R).",
            "At constant voltage, increasing resistance lowers electric current.",
            ["What is Ohm's law?", "What if resistance increases? (ohm's law)", "Explain Ohm's law simpler"],
            [
                "Ohm's law links voltage, current, and resistance through V = I * R, so if you raise resistance while keeping voltage steady, less current can flow.",
                "In plain words, resistance pushes back against electric current, so higher resistance at the same voltage means smaller current.",
            ],
        ),
        (
            "The time period of a simple pendulum depends on the square root of its length, not on the mass of its bob.",
            "Time period T and frequency f are inversely related: T = 1 / f.",
            ["What happens if pendulum length increases?", "What if frequency doubles? (oscillation)", "What is its formula? (time period)"],
            [
                "Making a pendulum longer increases its time period so it swings more slowly, and since T = 1 / f, doubling frequency cuts the time period in half.",
            ],
        ),
        (
            "Persistence of vision is the phenomenon where the visual impression of an object remains on the retina for about 1/16 of a second after the object is removed.",
            "Cinema and flipbooks rely on persistence of vision to create smooth motion.",
            ["What is persistence of vision?", "Explain simpler (persistence of vision)", "Short version (persistence of vision)"],
            [
                "Persistence of vision means your eye keeps an image on the retina for roughly one sixteenth of a second even after the object disappears, which is why rapid still frames look like smooth motion.",
            ],
        ),
        (
            "Newton's second law states that net force equals mass multiplied by acceleration (F = m * a).",
            "The SI unit of force is the newton (N).",
            ["What is Newton's second law?", "What is its unit? (force)", "What if mass doubles with the same force?"],
            [
                "Newton's second law says net force equals mass times acceleration (F = m * a), measured in newtons, so doubling mass under the same force cuts acceleration in half.",
            ],
        ),
        (
            "Pressure equals force divided by surface area (P = F / A), measured in pascals (Pa).",
            "Reducing the contact area under the same force increases pressure sharply.",
            ["What is pressure?", "What if area decreases? (pressure)", "What is its SI unit? (pressure)"],
            [
                "Pressure is the force spread over a surface area (P = F / A) measured in pascals, so making the contact area smaller concentrates the force and raises pressure.",
            ],
        ),
    ]
    for f1, f2, qs, ans in science_topics:
        pool.append((f"{f1} {f2}", qs, ans))

    # 11B. Syllabus & Book Metadata grounded Q&A
    syllabus_samples = [
        (
            "Textbook Metadata: Subject is Physics. Class 10 (Standard X) Part 1. Board/Publisher: SCERT Kerala.",
            ["Which class physics textbook is this?", "What board is this textbook from?", "Tell me about this book."],
            [
                "This is the SCERT Kerala Physics textbook for Class 10 (Standard X), Part 1.",
                "From your saved textbook metadata, this is Class 10 (Standard X) Physics published by SCERT Kerala.",
            ],
        ),
        (
            "Syllabus for Physics Class 10: 1. Wave Motion; 2. Effects of Electric Current; 3. Refraction of Light.",
            ["Show my full syllabus.", "What chapters are in my syllabus?", "Make a study plan from my syllabus."],
            [
                "Your saved Physics syllabus covers three main chapters: 1. Wave Motion, 2. Effects of Electric Current, and 3. Refraction of Light. Take them one chapter at a time—definitions first, then practice problems.",
            ],
        ),
    ]
    for fact, qs, ans in syllabus_samples:
        pool.append((fact, qs, ans))

    # 11C. Multi-turn follow-up & compare Q&A (teaches conversational continuity on ESP32-S3)
    followup_samples = [
        (
            "Frequency is the number of oscillations per second (Hz). Amplitude is the maximum displacement from the equilibrium position (m).",
            ["What is the difference between frequency and amplitude?", "Compare frequency and amplitude."],
            [
                "Frequency measures how many full cycles happen every second in hertz, while amplitude measures how far the object swings from its resting balance point.",
            ],
        ),
        (
            "Time period is the time taken to complete one full oscillation, measured in seconds (s).",
            ["What is its unit? (time period)", "Tell me more (time period)", "In one line (time period)"],
            [
                "Sticking with time period, it is the time needed for one complete oscillation and its SI unit is the second (s).",
            ],
        ),
    ]
    for fact, qs, ans in followup_samples:
        pool.append((fact, qs, ans))

    # 11D. Multi-Subject & External Uploaded Data Grounded Q&A (Chemistry, Biology, Math, CS, Geography, History, Grammar, Custom Data)
    # Teaches the 4,096-token BPE vocabulary and 11M TinyLLM to connect words and fluently rewrite ANY external document!
    multi_subject_samples = [
        (
            "An atom consists of a central nucleus containing positively charged protons and neutral neutrons, surrounded by negatively charged electrons.",
            ["What is an atom made of?", "Explain atomic structure.", "What particles are inside the nucleus?"],
            ["An atom has a central nucleus of positive protons and neutral neutrons, with negatively charged electrons moving around it."],
        ),
        (
            "Acids release hydrogen ions (H+) in water and turn blue litmus red, while bases release hydroxide ions (OH-) and turn red litmus blue.",
            ["What is the difference between an acid and a base?", "How do acids affect litmus paper?", "Compare acid and base."],
            ["Acids release hydrogen ions in water and turn blue litmus paper red, whereas bases release hydroxide ions and turn red litmus paper blue."],
        ),
        (
            "A catalyst speeds up a chemical reaction by lowering activation energy without being permanently consumed.",
            ["What does a catalyst do?", "How does a catalyst speed up a reaction?"],
            ["A catalyst accelerates a chemical reaction by lowering the activation energy needed, and it remains unchanged afterward."],
        ),
        (
            "Photosynthesis uses sunlight, water, and carbon dioxide inside chlorophyll to produce glucose and release oxygen.",
            ["What is photosynthesis?", "What do plants produce during photosynthesis?", "Why is chlorophyll needed?"],
            ["During photosynthesis, plants use sunlight, water, and carbon dioxide with chlorophyll to make glucose and release oxygen."],
        ),
        (
            "Mitochondria break down glucose during cellular respiration to generate ATP, the main energy currency of the cell.",
            ["Why are mitochondria called the powerhouse of the cell?", "What is the role of mitochondria?", "How does a cell make ATP?"],
            ["Mitochondria convert glucose into ATP during cellular respiration, supplying usable energy for the entire cell."],
        ),
        (
            "Osmosis is the movement of water molecules across a semi-permeable membrane from higher water concentration to lower concentration.",
            ["What is osmosis?", "Explain osmosis in simple words."],
            ["Osmosis is the flow of water through a semi-permeable membrane from where water is more concentrated to where it is less concentrated."],
        ),
        (
            "Ohm's law states that voltage across a conductor equals current multiplied by resistance (V = I * R) at constant temperature.",
            ["What is Ohm's law?", "State the formula for Ohm's law.", "What happens to current if resistance increases?"],
            ["Ohm's law says voltage equals current times resistance (V = I * R) at constant temperature, so increasing resistance reduces current for the same voltage."],
        ),
        (
            "The Pythagorean theorem states that in a right-angled triangle, the square of the hypotenuse equals the sum of the squares of the other two sides (a^2 + b^2 = c^2).",
            ["What is the Pythagorean theorem?", "Explain a^2 + b^2 = c^2."],
            ["In any right-angled triangle, the Pythagorean theorem states that the hypotenuse squared equals the sum of the squares of the other two sides."],
        ),
        (
            "Probability measures how likely an event is to happen on a scale from 0 (impossible) to 1 (certain).",
            ["What is probability?", "What range of values can probability have?"],
            ["Probability expresses how likely an event is, ranging from 0 for an impossible event to 1 for a certain event."],
        ),
        (
            "An algorithm is a finite, step-by-step set of instructions designed to solve a problem or compute a result.",
            ["What is an algorithm?", "Define algorithm in simple terms."],
            ["An algorithm is a clear, step-by-step procedure that solves a problem or finishes a task in a finite number of steps."],
        ),
        (
            "RAM stores active programs and data temporarily while a device is powered on, whereas flash memory keeps data permanently when power is off.",
            ["What is the difference between RAM and flash memory?", "Compare RAM and flash storage."],
            ["RAM holds temporary working data while power is on, while flash memory stores data permanently even after the device turns off."],
        ),
        (
            "Earth's atmosphere is a layered blanket of gases—mostly nitrogen and oxygen—that protects life from harmful radiation and regulates climate.",
            ["What is the atmosphere made of?", "Why is Earth's atmosphere important?"],
            ["Earth's atmosphere is mostly nitrogen and oxygen, forming a protective gas layer that shields life from radiation and keeps temperatures balanced."],
        ),
        (
            "A constitution is the supreme set of written principles and laws that defines how a country is governed and protects citizens' rights.",
            ["What is a constitution?", "Why does a country need a constitution?"],
            ["A constitution is the highest legal framework of a country, setting up how the government operates and safeguarding citizens' rights."],
        ),
        (
            "A synonym is a word with nearly the same meaning as another word, while an antonym is a word with the opposite meaning.",
            ["What is the difference between synonym and antonym?", "Define synonym and antonym."],
            ["A synonym shares a similar meaning with another word, whereas an antonym has the opposite meaning."],
        ),
        (
            "Project Pot uses a soil moisture sensor connected to GPIO 34 to trigger a water pump automatically when moisture drops below 30 percent.",
            ["How does Project Pot water plants?", "Which pin is the moisture sensor on?", "When does the pump turn on?"],
            ["Project Pot reads soil moisture on GPIO 34 and turns on the water pump automatically whenever moisture falls below 30 percent."],
        ),
    ]
    for fact, qs, ans in multi_subject_samples:
        pool.append((fact, qs, ans))

    # 11E. Talking Teacher Pedagogy — Real-Life Analogies, "Why/How" Step-by-Step Thinking,
    #      "Explain Like I Am 12", Worked Math/Chem/Bio Logic, Quizzing & Safe Under-20 Refusals (zero emojis)
    teacher_pedagogy = [
        (
            "Ohm's law states V = I * R: voltage drives electric current while resistance opposes current flow.",
            ["Explain Ohm's law like I am 12.", "Give a real-life analogy for voltage, current, and resistance.", "Why does current drop when resistance increases?"],
            ["Think of electricity like water in a pipe: voltage is the water pressure pushing forward, current is the flow rate of water, and resistance is a narrow section slowing the flow down—so narrowing the pipe cuts the flow."],
        ),
        (
            "Inertia is the tendency of an object to keep doing whatever it is already doing—staying at rest or moving at constant velocity—unless an unbalanced force acts on it.",
            ["Give a simple analogy for inertia.", "Why do passengers lean forward when a bus brakes suddenly?", "Explain inertia like I am 12."],
            ["Picture standing inside a moving bus when the driver hits the brakes: your body wants to keep moving forward because of inertia, even though the bus stopped underneath you."],
        ),
        (
            "Refraction happens because light changes speed when it enters a new transparent medium at an angle, bending toward the normal in a denser medium.",
            ["Why does light bend during refraction?", "Give a simple everyday picture for refraction.", "Explain refraction in plain words."],
            ["Imagine a toy car rolling from smooth tile into thick mud at an angle: the front wheel that hits the mud first slows down while the other keeps moving fast, turning the car—light bends the exact same way when its speed changes."],
        ),
        (
            "Frequency is the number of vibrations per second (pitch), while amplitude is the maximum displacement from rest (loudness).",
            ["Explain frequency and amplitude with a simple analogy.", "How are pitch and loudness different?", "Explain frequency and amplitude like I am 12."],
            ["Think of tapping a drum: how fast you tap every second is the frequency (pitch), while how hard you hit it is the amplitude (loudness)."],
        ),
        (
            "In osmosis, water moves across a semi-permeable membrane from higher water concentration (hypotonic) to lower water concentration (hypertonic).",
            ["Why do dry raisins swell in plain water?", "What happens to a plant cell in pure water vs salty water?", "Explain osmosis like I am 12."],
            ["Dry raisins are sugary inside with less water, so when you soak them in plain water, water moves inside through their skin by osmosis and makes them swell up."],
        ),
        (
            "A catalyst lowers the activation energy required for a chemical reaction without being used up itself.",
            ["Give a real-life analogy for a catalyst.", "How does a catalyst help a chemical reaction?"],
            ["Think of a reaction as climbing over a tall hill: a catalyst acts like a shortcut tunnel straight through the hill so the reaction finishes faster without changing the tunnel itself."],
        ),
        (
            "Mitochondria convert glucose and oxygen into ATP during cellular respiration, supplying usable energy for every cell activity.",
            ["Explain mitochondria simply.", "Give an analogy for mitochondria and ATP."],
            ["Think of mitochondria as tiny power chargers inside every cell—they take fuel from your food (glucose) and convert it into ready-to-use battery packs called ATP."],
        ),
        (
            "The molar mass of water (H2O) is 2*1 + 16 = 18 g/mol, so 36 grams of water contains 36 / 18 = 2 moles.",
            ["How do you find the number of moles in 36 g of H2O?", "Explain molar mass of water step by step."],
            ["First add the atomic masses in H2O: two hydrogens (2) plus one oxygen (16) gives 18 g/mol. Then divide mass by molar mass: 36 divided by 18 equals 2 moles."],
        ),
        (
            "A pH below 7 is acidic, pH 7 is neutral, and pH above 7 is basic (alkaline); pH + pOH = 14.",
            ["Is pH 3 acidic or basic?", "How does the pH scale work?"],
            ["Values below 7 are acidic, 7 is neutral like pure water, and values above 7 are basic—so a pH of 3 is clearly acidic with a pOH of 11."],
        ),
        (
            "Mitosis creates two identical diploid body cells for growth and repair, while meiosis creates four genetically unique haploid gametes for reproduction.",
            ["Why do we need both mitosis and meiosis?", "Explain mitosis vs meiosis simply."],
            ["Your body uses mitosis like a photocopier to make identical cells for growth and healing cuts, whereas meiosis halves the chromosomes to make unique egg and sperm cells for reproduction."],
        ),
        (
            "Percentage calculation: X percent of Y equals (X / 100) * Y. For example, 15 percent of 200 is (15 / 100) * 200 = 30.",
            ["How do I calculate 15 percent of 200?", "Explain how to find a percentage step by step."],
            ["Divide the percentage by 100 and multiply by the number: 15 divided by 100 is 0.15, and 0.15 times 200 equals 30."],
        ),
        (
            "Force equals mass times acceleration (F = m * a). When force stays constant, doubling mass cuts acceleration in half.",
            ["Quiz me on Newton's second law.", "Give me a quick test question on force."],
            ["Quick check for you: if you push two shopping carts with the exact same force, one empty and one twice as heavy, which one accelerates half as fast?"],
        ),
        (
            "Safety policy: this assistant is an offline under-20 study tool, not a doctor, and refuses harmful or inappropriate requests calmly.",
            ["What medicine should I take for a fever?", "Can you prescribe pills for a headache?"],
            ["I am an offline study tool, not a doctor, so I cannot recommend medicines. Please check with a parent, guardian, or qualified doctor."],
        ),
    ]
    for fact, qs, ans in teacher_pedagogy:
        pool.append((fact, qs, ans))

    # 12. Everyday student small talk & stateful multi-turn replies (zero emojis, natural 20yo friend tone)
    casual_chats = [
        (["Hi", "Hello", "Hey there"], [
            "Hello. Good to see you here—what is on your mind today?",
            "Hey there. I am right here—how is your day going?",
        ]),
        (["How are you?", "How is your health?", "How is you health", "What's up?"], [
            "My health is great—no colds or headaches over here since I run on your device. How is your health today?",
            "Doing well over here, running locally and smoothly. How is your day going?",
        ]),
        (["Good", "Very good", "Not bad", "Doing great", "Fine"], [
            "Glad to hear that. Tell me whenever you want to chat or study something.",
        ]),
        (["Bad", "Rough day", "Busy"], [
            "Sorry to hear it has been a rough stretch. Take it easy on yourself—we can keep things light or just talk.",
        ]),
        (["Did you eat?", "Are you hungry?"], [
            "I run on electricity instead of food, so I never get hungry. Did you eat properly today?",
        ]),
        (["Do you sleep?", "Are you human?"], [
            "I am your offline AI study companion on ESP32-S3, so I do not need sleep and am always ready when you need me.",
        ]),
        (["Tell me a joke"], [
            "Why can you never trust an atom? Because they literally make up everything.",
        ]),
        (["I am tired", "I am stressed about my exam"], [
            "Take a slow breath. Pick just one small topic right now and we will clear it up calmly.",
        ]),
        (["Thanks", "Thank you"], [
            "You are very welcome.",
            "Anytime—glad to help.",
        ]),
        (["Bye", "Good night"], [
            "Good night. Rest well—your notes will be right here tomorrow.",
            "Take care. See you next time.",
        ]),
    ]
    for qs, ans in casual_chats:
        pool.append(("(casual conversation — no specific fact needed)", qs, ans))

    return pool


def format_prompt(facts: List[str], question: str) -> str:
    lines = ["<|facts|>"]
    for f in facts:
        lines.append(f"- {f}")
    lines.append(f"<|q|>{question}")
    lines.append("<|a|>")
    return "\n".join(lines)


def generate_examples(num_samples: int, seed: int, abstention_rate: float = 0.20) -> List[dict]:
    random.seed(seed)
    examples: List[dict] = []

    # Refresh randomized template values periodically to maximize lexical diversity
    pool = []
    for _ in range(max(1, num_samples // 40)):
        pool.extend(make_templates())

    for _ in range(num_samples):
        is_unanswerable = random.random() < abstention_rate
        target = random.choice(pool)
        distractors = random.sample(pool, k=3)
        distractor_facts = [d[0] for d in distractors if d[0] != target[0]][:2]

        question = random.choice(target[1])

        if is_unanswerable:
            # Retrieved facts do NOT contain the target fact -> teach strict, empathetic abstention!
            k_facts = random.randint(1, 3)
            facts = [d[0] for d in random.sample(pool, k=k_facts + 1) if d[0] != target[0]][:k_facts]
            answer = random.choice(ABSTENTION_REPLIES)
        else:
            # Mix target fact with 0..2 distractors in random position
            n_dist = random.randint(0, 2)
            facts = [target[0]] + distractor_facts[:n_dist]
            random.shuffle(facts)
            base_ans = random.choice(target[2])
            # Add natural emoji-free emotional behavior variations (~45% of samples)
            r = random.random()
            if r < 0.18:
                question = "I forgot and I am stressed, " + question[0].lower() + question[1:]
                answer = random.choice(EMPATHETIC_PREFIXES) + base_ans
            elif r < 0.38:
                question = "Thanks so much, " + question[0].lower() + question[1:]
                answer = random.choice(WARM_PREFIXES) + base_ans
            elif r < 0.60:
                answer = random.choice(FRIEND_PREFIXES) + base_ans
            else:
                answer = base_ans

        examples.append({
            "prompt": format_prompt(facts, question),
            "answer": answer,
            "grounded": not is_unanswerable,
        })

    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grounded fact-rewriting Q&A dataset.")
    parser.add_argument("--out_dir", type=Path, default=Path("data"))
    parser.add_argument("--train_samples", type=int, default=40000)
    parser.add_argument("--val_samples", type=int, default=2000)
    parser.add_argument("--abstention_rate", type=float, default=0.20)
    parser.add_argument("--merge_extracted", type=Path, default=None, help="Optional extracted_qa.jsonl from extract_training_data.py")
    parser.add_argument("--extracted_weight", type=int, default=1, help="Repeat factor for extracted real textbook/paper Q&A")
    parser.add_argument("--physics_only", action="store_true", help="Purge all toy demo data (wifi/dog/dentist/flights) and use pure Physics corpus")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_physics_only = args.physics_only or (
        args.merge_extracted is not None and "physics" in str(args.merge_extracted).lower()
    )
    if use_physics_only:
        train_data: List[dict] = []
        val_data: List[dict] = []
        print("Physics-only mode enabled: all toy demo facts (BlueTiger42/Cooper/dentist/flights) excluded.")
    else:
        train_data = generate_examples(args.train_samples, args.seed, args.abstention_rate)
        val_data = generate_examples(args.val_samples, args.seed + 1000, args.abstention_rate)

    if args.merge_extracted is not None and args.merge_extracted.exists():
        ext_rows: List[dict] = []
        with args.merge_extracted.open("r", encoding="utf-8") as ef:
            for line in ef:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "prompt" in row and "answer" in row:
                    ext_rows.append(row)
        if ext_rows:
            rng = random.Random(args.seed + 77)
            rng.shuffle(ext_rows)
            n_val_ext = max(1, int(len(ext_rows) * 0.05))
            ext_val = ext_rows[:n_val_ext]
            ext_train = ext_rows[n_val_ext:] * max(1, args.extracted_weight)
            train_data.extend(ext_train)
            val_data.extend(ext_val)
            rng.shuffle(train_data)
            print(
                f"Merged extracted corpus: +{len(ext_train)} train / +{len(ext_val)} val "
                f"from {args.merge_extracted}"
            )

    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for row in val_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(train_data)} train examples -> {train_path}")
    print(f"Wrote {len(val_data)} val examples   -> {val_path}")
    if train_data:
        print("\nSample training example:")
        print(train_data[0]["prompt"] + train_data[0]["answer"] + "<|eos|>")


if __name__ == "__main__":
    main()
