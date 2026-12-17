#pragma once

#include "emotion_behavior.hpp"
#include "hdc_types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace webui {

struct WhatIfRule {
    const char* topic;
    const char* kw1;
    const char* kw2;
    const char* statement;
    const char* if_increase;
    const char* if_decrease;
    const char* if_zero;
};

// Verified core student physics/science causal laws (stored in Flash .rodata, 0 KB PSRAM)
inline constexpr WhatIfRule kWhatIfRules[] = {
    {
        "Oscillation: Frequency and Time Period",
        "frequency", "oscillat",
        "Time period (T) and frequency (f) are inversely related: T = 1 / f.",
        "If frequency increases (or doubles), the time period decreases (halves), meaning each back-and-forth cycle happens faster.",
        "If frequency decreases (or halves), the time period increases (doubles), meaning each cycle takes longer.",
        "If frequency drops to zero, the object stops oscillating and remains at rest."
    },
    {
        "Oscillation: Time Period and Frequency",
        "time period", "period",
        "Frequency (f) is the reciprocal of time period (T): f = 1 / T.",
        "If the time period increases, frequency decreases because fewer complete cycles fit into one second.",
        "If the time period decreases, frequency increases because more cycles happen every second.",
        "Time period cannot be zero for real physical motion, as that would imply infinite frequency."
    },
    {
        "Amplitude, Loudness and Energy",
        "amplitude", "loud",
        "Amplitude is the maximum displacement from the resting equilibrium position, and wave energy increases with amplitude squared.",
        "If amplitude increases, the oscillation swings farther from equilibrium, carrying more energy and producing a louder sound.",
        "If amplitude decreases, the swing gets smaller, energy drops, and a sound wave becomes quieter.",
        "If amplitude becomes zero, the oscillation stops completely and there is silence."
    },
    {
        "Simple Pendulum Length",
        "pendulum", "length",
        "The time period of a simple pendulum depends on the square root of its length (T proportional to sqrt(L)), not its bob mass.",
        "If the pendulum length increases, its time period increases, so it swings more slowly (lower frequency).",
        "If the pendulum length decreases, its time period decreases, so it swings faster (higher frequency).",
        "If length is zero, no pendulum swing can exist."
    },
    {
        "Wave Speed, Frequency and Wavelength",
        "wavelength", "wave",
        "Wave speed equals frequency multiplied by wavelength: v = f * lambda.",
        "At constant wave speed in the same medium, if frequency increases, wavelength decreases; if wavelength increases, frequency decreases.",
        "At constant wave speed, if frequency decreases, wavelength becomes longer.",
        "If wave speed or frequency is zero, no travelling wave propagates."
    },
    {
        "Newton's Second Law (Force, Mass, Acceleration)",
        "force", "mass",
        "Force equals mass multiplied by acceleration: F = m * a (so a = F / m).",
        "For the same mass, increasing force increases acceleration proportionally. For the same force, increasing mass decreases acceleration.",
        "Decreasing net force reduces acceleration proportionally; decreasing mass makes the same force produce greater acceleration.",
        "If net force becomes zero, acceleration is zero, so the object stays at rest or keeps moving at constant velocity."
    },
    {
        "Ohm's Law (Voltage, Current, Resistance)",
        "resistance", "current",
        "Ohm's law states that voltage equals current times resistance: V = I * R (so I = V / R).",
        "At constant voltage, if resistance increases, electric current decreases proportionally. If voltage increases, current increases.",
        "At constant voltage, if resistance decreases, electric current increases.",
        "If voltage becomes zero, current drops to zero. If resistance approaches zero at nonzero voltage, current spikes dangerously (short circuit)."
    },
    {
        "Pressure, Force and Area",
        "pressure", "area",
        "Pressure equals force divided by surface area: P = F / A.",
        "If area increases for the same force, pressure decreases. If force increases over the same area, pressure increases.",
        "If area decreases for the same force, pressure increases sharply (which is why sharp edges cut easily).",
        "If force is zero, pressure applied is zero."
    }
};

/// Check if a student's question is a "What if..." causal question and build a structured
/// Topic + Statement + What-If answer grounded in verified laws + any matching HDC memory notes.
inline std::string try_what_if_answer(const std::string& raw_question,
                                      const std::vector<hdc::QueryResult>& hits,
                                      const ToneProfile& tone) {
    const std::string q = to_lower_copy(raw_question);
    const bool is_what_if = (q.find("what if") != std::string::npos) ||
                            (q.find("what happens if") != std::string::npos) ||
                            (q.find("what will happen if") != std::string::npos) ||
                            (q.find("if we increase") != std::string::npos) ||
                            (q.find("if we decrease") != std::string::npos) ||
                            (q.find("if it doubles") != std::string::npos);
    if (!is_what_if) return "";

    const bool asks_zero = (q.find("zero") != std::string::npos || q.find("stop") != std::string::npos || q.find("no ") != std::string::npos);
    const bool asks_dec  = (q.find("decreas") != std::string::npos || q.find("reduc") != std::string::npos ||
                            q.find("halv") != std::string::npos || q.find("half") != std::string::npos ||
                            q.find("less") != std::string::npos || q.find("small") != std::string::npos ||
                            q.find("short") != std::string::npos || q.find("lower") != std::string::npos);
    const bool asks_inc  = (q.find("increas") != std::string::npos || q.find("doubl") != std::string::npos ||
                            q.find("more") != std::string::npos || q.find("larg") != std::string::npos ||
                            q.find("long") != std::string::npos || q.find("higher") != std::string::npos ||
                            q.find("big") != std::string::npos);

    for (const auto& r : kWhatIfRules) {
        if (q.find(r.kw1) != std::string::npos || q.find(r.kw2) != std::string::npos) {
            std::string effect;
            if (asks_zero)     effect = r.if_zero;
            else if (asks_dec) effect = r.if_decrease;
            else if (asks_inc) effect = r.if_increase;
            else               effect = std::string(r.if_increase) + " " + r.if_decrease;

            std::string lead;
            if (tone.tone == BehaviorTone::Empathetic) {
                lead = "Take a slow breath—what-if questions are easy once we look at the rule behind them.\n";
            } else if (tone.tone == BehaviorTone::Warm) {
                lead = "Great what-if question—thinking this way really builds strong understanding.\n";
            } else if (tone.tone == BehaviorTone::Calm) {
                lead = "Let us trace this cause and effect clearly.\n";
            }

            std::string out = lead +
                              "Topic: " + r.topic + "\n" +
                              "Statement: " + r.statement + "\n" +
                              "What-If Analysis: " + effect;
            if (!hits.empty() && hits[0].similarity >= 0.14f) {
                out += "\nFrom Your Study Notes: " + hits[0].text;
            }
            return out;
        }
    }
    return "";
}

/// Answer on-device syllabus queries ("What is my syllabus?", "What is in chapter 1?",
/// "Make a study plan") directly from persisted `syllabus_overview` / `syllabus_ch_XX` HDC facts.
/// Uses 0 KB extra PSRAM (reads directly from existing HdcMemoryStore records).
inline std::string try_syllabus_answer(const std::string& raw_question,
                                       const std::vector<hdc::FactInfo>& all_facts,
                                       const ToneProfile& tone) {
    const std::string q = to_lower_copy(raw_question);

    const bool asks_syllabus =
        (q.find("syllabus") != std::string::npos) ||
        (q.find("all chapters") != std::string::npos) ||
        (q.find("list chapters") != std::string::npos) ||
        (q.find("what chapters") != std::string::npos) ||
        (q.find("table of contents") != std::string::npos);

    const bool asks_plan =
        (q.find("plan") != std::string::npos && q.find("plan an activity") == std::string::npos) ||
        (q.find("schedule") != std::string::npos) ||
        (q.find("timetable") != std::string::npos) ||
        (q.find("how should i study") != std::string::npos) ||
        (q.find("how to study") != std::string::npos) ||
        (q.find("how to prepare") != std::string::npos) ||
        (q.find("how do i start") != std::string::npos) ||
        (q.find("study tips") != std::string::npos);

    // Check if asking about a specific chapter number ("chapter 1", "unit 2")
    int target_ch = -1;
    const char* ch_keys[] = {"chapter ", "unit ", "lesson "};
    for (const char* ck : ch_keys) {
        size_t pos = q.find(ck);
        if (pos != std::string::npos) {
            const char* num_ptr = q.c_str() + pos + std::strlen(ck);
            while (*num_ptr == ' ') ++num_ptr;
            if (*num_ptr >= '0' && *num_ptr <= '9') {
                target_ch = std::atoi(num_ptr);
                break;
            }
        }
    }

    if (!asks_syllabus && !asks_plan && target_ch < 0) return "";

    std::string overview;
    std::vector<hdc::FactInfo> chapters;
    for (const auto& f : all_facts) {
        if (f.id == "syllabus_overview") {
            overview = f.text;
        } else if (f.id.rfind("syllabus_ch_", 0) == 0) {
            chapters.push_back(f);
        }
    }
    std::sort(chapters.begin(), chapters.end(),
              [](const hdc::FactInfo& a, const hdc::FactInfo& b) { return a.id < b.id; });

    if (overview.empty() && chapters.empty()) {
        return "No syllabus is loaded on the device yet. Upload your textbook or syllabus PDF in the Web View and I will index every chapter for offline revision.";
    }

    // Specific chapter query
    if (target_ch > 0) {
        char wanted[24];
        std::snprintf(wanted, sizeof(wanted), "syllabus_ch_%02d", target_ch);
        for (const auto& ch : chapters) {
            if (ch.id == wanted) {
                return "Here is what your syllabus covers for that chapter:\n" + ch.text +
                       "\nAsk me any specific topic, formula, or what-if question from this chapter.";
            }
        }
        return "I could not find Chapter " + std::to_string(target_ch) +
               " in your saved syllabus. Ask 'Show my syllabus' to hear all available chapters.";
    }

    // Study plan query
    if (asks_plan) {
        std::string lead = (tone.tone == BehaviorTone::Empathetic)
            ? "Take a calm breath—working chapter by chapter makes revision manageable.\n"
            : "Here is a step-by-step study plan based on your saved syllabus:\n";
        std::string out = lead;
        size_t step = 1;
        for (const auto& ch : chapters) {
            out += "Step " + std::to_string(step++) + ": Revise " + ch.text + "\n";
            if (step > 8) break;
        }
        if (chapters.empty() && !overview.empty()) {
            out += overview + "\n";
        }
        out += "Focus on core definitions first, then practice problems and what-if questions.";
        return out;
    }

    // Full syllabus overview
    if (!overview.empty()) {
        return "Here is your saved syllabus:\n" + overview +
               "\nAsk 'Explain Chapter 1' or ask about any topic to dive deeper.";
    }
    std::string out = "Here are the chapters saved in your syllabus:\n";
    for (const auto& ch : chapters) {
        out += "- " + ch.text + "\n";
    }
    return out;
}

/// Answer natural questions about WHICH book/class/standard/board/subject is loaded
/// ("Which class physics textbook is this?") directly from saved `book_metadata` + `syllabus_overview`.
inline std::string try_book_meta_answer(const std::string& raw_question,
                                        const std::vector<hdc::FactInfo>& all_facts,
                                        const ToneProfile& /*tone*/) {
    const std::string q = to_lower_copy(raw_question);
    const bool has_which = (q.find("which") != std::string::npos) ||
                           (q.find("what") != std::string::npos) ||
                           (q.find("about this book") != std::string::npos) ||
                           (q.find("about this textbook") != std::string::npos);
    const bool has_book_or_class =
        (q.find("class") != std::string::npos) ||
        (q.find("standard") != std::string::npos) ||
        (q.find("grade") != std::string::npos) ||
        (q.find("textbook") != std::string::npos) ||
        (q.find("text book") != std::string::npos) ||
        (q.find("board") != std::string::npos);
    const bool has_scope =
        (q.find("book") != std::string::npos) ||
        (q.find("this") != std::string::npos) ||
        (q.find("loaded") != std::string::npos) ||
        (q.find("uploaded") != std::string::npos);

    if (!(has_which && has_book_or_class && has_scope)) return "";

    std::string meta_text;
    std::string overview;
    for (const auto& f : all_facts) {
        if (f.id == "book_metadata") meta_text = f.text;
        else if (f.id == "syllabus_overview") overview = f.text;
    }

    if (!meta_text.empty()) {
        std::string out = "Here are the details of your uploaded textbook:\n" + meta_text;
        if (!overview.empty()) out += "\n" + overview;
        return out;
    }
    if (!overview.empty()) {
        return "Here is the textbook information saved in memory:\n" + overview;
    }
    return "No textbook metadata is saved yet. Upload your textbook PDF in the Web View and I will automatically store the subject, class/standard, board, and full syllabus.";
}

/// Lightweight unit-aware number extractor (0 KB PSRAM, no std::regex bloat).
/// Finds the float immediately preceding any unit string in `units`.
inline bool extract_number_before_units(const std::string& q,
                                        const char* const* units,
                                        size_t n_units,
                                        double& out_val) {
    for (size_t u = 0; u < n_units; ++u) {
        const char* unit = units[u];
        const size_t ulen = std::strlen(unit);
        size_t pos = 0;
        while ((pos = q.find(unit, pos)) != std::string::npos) {
            // Ensure unit ends on a non-alphabetic boundary so "s" doesn't match "speed"
            const size_t after = pos + ulen;
            if (after < q.size() && std::isalpha(static_cast<unsigned char>(q[after]))) {
                pos += 1;
                continue;
            }
            // Scan backwards skipping spaces (and optional "complete ")
            size_t end = pos;
            while (end > 0 && q[end - 1] == ' ') --end;
            if (end >= 9 && q.compare(end - 9, 9, "complete ") == 0) {
                end -= 9;
                while (end > 0 && q[end - 1] == ' ') --end;
            }
            if (end == 0 || !std::isdigit(static_cast<unsigned char>(q[end - 1]))) {
                pos += 1;
                continue;
            }
            size_t start = end;
            bool seen_dot = false;
            while (start > 0) {
                const char ch = q[start - 1];
                if (std::isdigit(static_cast<unsigned char>(ch))) {
                    --start;
                } else if (ch == '.' && !seen_dot) {
                    seen_dot = true;
                    --start;
                } else {
                    break;
                }
            }
            // Ensure the number isn't glued to a word like "m2"
            if (start > 0 && std::isalpha(static_cast<unsigned char>(q[start - 1]))) {
                pos += 1;
                continue;
            }
            out_val = std::atof(q.substr(start, end - start).c_str());
            return true;
        }
    }
    return false;
}

/// On-device C++ Step-by-Step Numerical Physics Micro-Solver (0 KB PSRAM, ~6 KB Flash).
/// Solves Oscillations/Frequency, Force=ma, Wave Speed v=f*lambda, Speed=d/t,
/// Ohm's Law V=IR, Pressure P=F/A, and Kinetic Energy KE=0.5*m*v^2 over voice/serial/Wi-Fi.
inline std::string try_solve_numerical_problem(const std::string& raw_question,
                                               const ToneProfile& tone) {
    const std::string q = to_lower_copy(raw_question);

    // Quick guard: must contain at least one digit
    bool has_digit = false;
    for (char c : q) {
        if (std::isdigit(static_cast<unsigned char>(c))) { has_digit = true; break; }
    }
    if (!has_digit) return "";

    auto fmt_num = [](double v) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4g", v);
        return std::string(buf);
    };

    const std::string lead = (tone.tone == BehaviorTone::Empathetic)
        ? "Take it step by step—let us solve this problem cleanly together.\n"
        : (tone.tone == BehaviorTone::Warm
            ? "Nice practice problem. Here is the clean solution:\n"
            : "Let us work through this step by step.\n");

    double N = 0, t_sec = 0, t_min = 0, m = 0, a = 0, d = 0, v = 0, V = 0, R = 0, I = 0, f = 0, F = 0, A = 0;

    static constexpr const char* kOscUnits[]  = {"oscillations", "oscillation", "vibrations", "vibration", "cycles", "cycle"};
    static constexpr const char* kSecUnits[]  = {"seconds", "second", "secs", "sec", " s"};
    static constexpr const char* kMinUnits[]  = {"minutes", "minute", "mins", "min"};
    static constexpr const char* kKgUnits[]   = {"kg", "kilograms", "kilogram"};
    static constexpr const char* kAccUnits[]  = {"m/s^2", "m/s2", "m s-2"};
    static constexpr const char* kVelUnits[]  = {"m/s", "m s-1"};
    static constexpr const char* kAreaUnits[] = {"m^2", "m2", "sq m"};
    static constexpr const char* kDistUnits[] = {"meters", "meter", "metres", "metre", " m"};
    static constexpr const char* kVoltUnits[] = {"volts", "volt", " v"};
    static constexpr const char* kOhmUnits[]  = {"ohms", "ohm"};
    static constexpr const char* kAmpUnits[]  = {"amperes", "ampere", "amps", "amp", " a"};
    static constexpr const char* kHzUnits[]   = {"hertz", "hz"};
    static constexpr const char* kNUnits[]    = {"newtons", "newton", " n"};

    const bool has_osc  = extract_number_before_units(q, kOscUnits, 6, N);
    const bool has_sec  = extract_number_before_units(q, kSecUnits, 5, t_sec);
    const bool has_min  = extract_number_before_units(q, kMinUnits, 4, t_min);
    const bool has_time = has_sec || has_min;
    const double t = has_sec ? t_sec : (t_min * 60.0);

    // 1. Oscillations & Time -> Frequency & Time Period
    if (has_osc && has_time && N > 0.0 && t > 0.0) {
        const double freq = N / t;
        const double T = t / N;
        return lead +
               "Topic: Oscillation (Frequency and Time Period)\n"
               "Core Statement: Frequency f = N / t, and Time Period T = t / N = 1 / f.\n"
               "Given: N = " + fmt_num(N) + " oscillations, time t = " + fmt_num(t) + " s.\n"
               "Step-by-step: f = " + fmt_num(N) + " / " + fmt_num(t) + " = " + fmt_num(freq) + " Hz; "
               "Time Period T = " + fmt_num(t) + " / " + fmt_num(N) + " = " + fmt_num(T) + " s.\n"
               "What-If Insight: If frequency doubles, the time period becomes half.";
    }

    // 2. Force = mass * acceleration
    const bool has_m = extract_number_before_units(q, kKgUnits, 3, m);
    const bool has_a = extract_number_before_units(q, kAccUnits, 3, a);
    if (has_m && has_a) {
        return lead +
               "Topic: Newton's Second Law (Force, Mass, Acceleration)\n"
               "Core Statement: Net force equals mass multiplied by acceleration: F = m * a.\n"
               "Given: mass m = " + fmt_num(m) + " kg, acceleration a = " + fmt_num(a) + " m/s^2.\n"
               "Step-by-step: F = " + fmt_num(m) + " * " + fmt_num(a) + " = " + fmt_num(m * a) + " N.\n"
               "What-If Insight: Doubling net force on the same mass doubles acceleration.";
    }

    // 3. Kinetic Energy: KE = 0.5 * m * v^2
    const bool has_v = extract_number_before_units(q, kVelUnits, 2, v);
    if (has_m && has_v && !has_a) {
        const double ke = 0.5 * m * v * v;
        return lead +
               "Topic: Kinetic Energy\n"
               "Core Statement: Kinetic energy equals half of mass times velocity squared: KE = 0.5 * m * v^2.\n"
               "Given: mass m = " + fmt_num(m) + " kg, velocity v = " + fmt_num(v) + " m/s.\n"
               "Step-by-step: KE = 0.5 * " + fmt_num(m) + " * " + fmt_num(v) + "^2 = " + fmt_num(ke) + " J.\n"
               "What-If Insight: If velocity doubles, kinetic energy becomes four times larger.";
    }

    // 4. Pressure: P = F / A
    const bool has_F = extract_number_before_units(q, kNUnits, 3, F);
    const bool has_A = extract_number_before_units(q, kAreaUnits, 3, A);
    if (has_F && has_A && A > 0.0) {
        return lead +
               "Topic: Pressure, Force and Area\n"
               "Core Statement: Pressure equals force divided by surface area: P = F / A.\n"
               "Given: force F = " + fmt_num(F) + " N, area A = " + fmt_num(A) + " m^2.\n"
               "Step-by-step: P = " + fmt_num(F) + " / " + fmt_num(A) + " = " + fmt_num(F / A) + " Pa.\n"
               "What-If Insight: Halving the contact area under the same force doubles pressure.";
    }

    // 5. Wave equation: v = f * lambda
    const bool has_hz   = extract_number_before_units(q, kHzUnits, 2, f);
    const bool has_dist = extract_number_before_units(q, kDistUnits, 5, d);
    if (has_hz && has_dist) {
        return lead +
               "Topic: Wave Speed, Frequency and Wavelength\n"
               "Core Statement: Wave speed equals frequency times wavelength: v = f * lambda.\n"
               "Given: frequency f = " + fmt_num(f) + " Hz, wavelength lambda = " + fmt_num(d) + " m.\n"
               "Step-by-step: v = " + fmt_num(f) + " * " + fmt_num(d) + " = " + fmt_num(f * d) + " m/s.\n"
               "What-If Insight: In the same medium (constant speed), doubling frequency halves wavelength.";
    }

    // 6. Speed = distance / time
    if (has_dist && has_time && t > 0.0 && !has_osc && !has_hz) {
        return lead +
               "Topic: Speed, Distance and Time\n"
               "Core Statement: Speed equals distance travelled divided by time taken: v = d / t.\n"
               "Given: distance d = " + fmt_num(d) + " m, time t = " + fmt_num(t) + " s.\n"
               "Step-by-step: v = " + fmt_num(d) + " / " + fmt_num(t) + " = " + fmt_num(d / t) + " m/s.";
    }

    // 7. Ohm's Law: I = V / R or V = I * R
    const bool has_V = extract_number_before_units(q, kVoltUnits, 3, V);
    const bool has_R = extract_number_before_units(q, kOhmUnits, 2, R);
    const bool has_I = extract_number_before_units(q, kAmpUnits, 5, I);
    if (has_V && has_R && R > 0.0) {
        return lead +
               "Topic: Ohm's Law (Voltage, Current, Resistance)\n"
               "Core Statement: V = I * R, so electric current I = V / R.\n"
               "Given: voltage V = " + fmt_num(V) + " V, resistance R = " + fmt_num(R) + " ohms.\n"
               "Step-by-step: I = " + fmt_num(V) + " / " + fmt_num(R) + " = " + fmt_num(V / R) + " A.\n"
               "What-If Insight: At constant voltage, doubling resistance cuts current in half.";
    }
    if (has_I && has_R) {
        return lead +
               "Topic: Ohm's Law (Voltage, Current, Resistance)\n"
               "Core Statement: Voltage equals current multiplied by resistance: V = I * R.\n"
               "Given: current I = " + fmt_num(I) + " A, resistance R = " + fmt_num(R) + " ohms.\n"
               "Step-by-step: V = " + fmt_num(I) + " * " + fmt_num(R) + " = " + fmt_num(I * R) + " V.\n"
               "What-If Insight: Doubling resistance for the same current requires double the voltage.";
    }

    return "";
}

/// Answer questions from the AI's own distilled internal PDF evaluation notes
/// (`ai_note_important`, `ai_note_examples`, `ai_note_figures`, `ai_note_start`, `ai_note_not_important`)
/// stored in 2,048-bit HDC memory (0 KB extra PSRAM).
inline std::string try_ai_notes_answer(const std::string& raw_question,
                                       const std::vector<hdc::FactInfo>& all_facts) {
    const std::string q = to_lower_copy(raw_question);

    auto get_note = [&](const char* id) -> std::string {
        for (const auto& f : all_facts) {
            if (f.id == id) return f.text;
        }
        return "";
    };

    const bool asks_figs = (q.find("picture") != std::string::npos) ||
                           (q.find("figure") != std::string::npos) ||
                           (q.find("fig.") != std::string::npos) ||
                           (q.find("diagram") != std::string::npos);
    if (asks_figs) {
        const std::string figs = get_note("ai_note_figures");
        if (!figs.empty()) {
            return "Here is what I analyzed from the pictures and figures inside your PDF:\n" + figs;
        }
    }

    const bool asks_start = (q.find("how it started") != std::string::npos) ||
                            (q.find("how did it start") != std::string::npos) ||
                            (q.find("how the pdf started") != std::string::npos) ||
                            (q.find("how the chapter start") != std::string::npos);
    if (asks_start) {
        const std::string st = get_note("ai_note_start");
        if (!st.empty()) return st;
    }

    const bool asks_imp = (q.find("what is important") != std::string::npos) ||
                          (q.find("important topics") != std::string::npos) ||
                          (q.find("not important") != std::string::npos) ||
                          (q.find("your own notes") != std::string::npos) ||
                          (q.find("evaluate") != std::string::npos);
    if (asks_imp) {
        const std::string imp  = get_note("ai_note_important");
        const std::string nimp = get_note("ai_note_not_important");
        const std::string ex   = get_note("ai_note_examples");
        if (!imp.empty() || !ex.empty()) {
            std::string out = "Here is my structured evaluation of your uploaded PDF:\n";
            if (!imp.empty())  out += "\nImportant Exam Concepts:\n" + imp;
            if (!ex.empty())   out += "\nKey Examples:\n" + ex;
            if (!nimp.empty()) out += "\nLow-Priority / Skipped Filler:\n" + nimp;
            return out;
        }
    }

    return "";
}

/// Dynamic Specialist Micro-Agent Mesh reader for ESP32-S3 (0 KB extra PSRAM).
/// Reads `agent_data_*` AI-readable cards persisted in HdcMemoryStore so the board knows
/// every spawned specialist agent and answers "List all active agents" offline!
inline std::string try_agent_mesh_answer(const std::string& raw_question,
                                         const std::vector<hdc::FactInfo>& all_facts) {
    const std::string q = to_lower_copy(raw_question);
    const bool asks_list = (q.find("list agents") != std::string::npos) ||
                           (q.find("list all agents") != std::string::npos) ||
                           (q.find("active agents") != std::string::npos) ||
                           (q.find("what agents") != std::string::npos) ||
                           (q.find("show agents") != std::string::npos) ||
                           (q.find("agent mesh") != std::string::npos);
    if (!asks_list) return "";

    std::string out =
        "Active Multi-Agent Mentor Mesh (unified 20-year-old female voice, 0 KB extra weights):\n"
        "Core Agents:\n"
        "1. Daily Friend Agent (casual talks & emotional support)\n"
        "2. Syllabus Strategist Agent (syllabus, chapters, important vs. not important, study plan)\n"
        "3. Topic Mentor Agent (concepts, examples, comparisons)\n"
        "4. Problem & What-If Agent (numerical micro-solver & causal laws)\n"
        "5. Visual & Diagram Agent (images & PDF figures)\n";

    size_t dyn_count = 0;
    std::string dyn_list;
    for (const auto& f : all_facts) {
        if (f.id.rfind("agent_data_", 0) == 0) {
            ++dyn_count;
            dyn_list += std::to_string(5 + dyn_count) + ". [" + f.id + "] " +
                        (f.text.size() > 140 ? f.text.substr(0, 140) + "..." : f.text) + "\n";
        }
    }
    if (dyn_count > 0) {
        out += "\nAuto-Spawned PDF Specialist Agents (" + std::to_string(dyn_count) + "):\n" + dyn_list;
    } else {
        out += "\nUpload any textbook PDF in the Web View to auto-spawn domain Specialist Agents.";
    }
    return out;
}

struct ExamPitfall {
    const char* kw1;
    const char* kw2;
    const char* tip;
};

inline constexpr ExamPitfall kExamPitfalls[] = {
    {"frequency", "oscillat", "Do not mix up frequency (cycles per second, Hz) and time period (seconds per cycle, s) — they are reciprocals (f = 1 / T)."},
    {"pendulum",  "bob",      "Common exam trap: bob mass does NOT change a simple pendulum's time period — only string length does."},
    {"amplitude", "loud",     "Amplitude controls loudness and wave energy, while frequency controls pitch."},
    {"refraction","normal",   "When light strikes straight along the normal (0 degrees), its speed changes in the new medium without bending."},
    {"resistance","ohm",      "At constant voltage, higher resistance lowers current (I = V / R)."},
    {"force",     "mass",     "Net force changes velocity (acceleration), rather than maintaining constant velocity without friction."},
    {"pressure",  "area",     "Same force over a smaller area creates much higher pressure (P = F / A)."},
    {"vision",    "persist",  "Persistence of vision lasts about 1/16 of a second on the retina, blending rapid frames into smooth motion."}
};

/// Multi-Perspective Deliberative Reasoning Synthesis for ESP32-S3 (0 KB extra PSRAM).
/// Evaluates 4 perspectives: (1) Core grounded fact, (2) Supporting note/example,
/// (3) Verified law/What-If + Exam Watch-Out, and (4) Anti-hallucination grounding check.
inline std::string synthesize_multi_perspective(const std::string& raw_question,
                                                const std::vector<hdc::QueryResult>& hits,
                                                const ToneProfile& tone) {
    const bool found = (!hits.empty() && hits[0].similarity >= 0.08f);
    if (!found) {
        return apply_behavioral_phrasing("", false, tone);
    }

    const std::string q_only = to_lower_copy(raw_question);
    const std::string q_low  = to_lower_copy(raw_question + " " + hits[0].text);
    std::string out = apply_behavioral_phrasing(hits[0].text, true, tone);

    const bool asked_what_if = (q_only.find("what if") != std::string::npos ||
                                q_only.find("effect") != std::string::npos ||
                                q_only.find("happens") != std::string::npos);
    const bool asked_trap    = (q_only.find("mistake") != std::string::npos ||
                                q_only.find("trap") != std::string::npos ||
                                q_only.find("watch out") != std::string::npos ||
                                q_only.find("exam tip") != std::string::npos);

    // Only append What-If or Exam Watch-Out when the student specifically asks for them (answer-only default)
    if (asked_what_if) {
        for (const auto& r : kWhatIfRules) {
            if (q_low.find(r.kw1) != std::string::npos || q_low.find(r.kw2) != std::string::npos) {
                out += "\nWhat-If: " + std::string(r.if_increase);
                break;
            }
        }
    }
    if (asked_trap) {
        for (const auto& p : kExamPitfalls) {
            if (q_low.find(p.kw1) != std::string::npos || q_low.find(p.kw2) != std::string::npos) {
                out += "\nExam Watch-Out: " + std::string(p.tip);
                break;
            }
        }
    }
    return out;
}

/// 2-Pass "Think Twice" Page-Location & Direct Lookup for ESP32-S3 (0 KB extra PSRAM).
/// Directly answers "Which page has oscillation defined?" using `[p.N]` tags stored in HDC memory.
inline std::string try_page_location_answer(const std::string& raw_question,
                                            const std::vector<hdc::FactInfo>& all_facts) {
    const std::string q = to_lower_copy(raw_question);
    const bool asks_page = (q.find("which page") != std::string::npos) ||
                           (q.find("what page") != std::string::npos) ||
                           (q.find("page number") != std::string::npos) ||
                           (q.find("on which page") != std::string::npos);
    if (!asks_page) return "";

    // Extract target keyword (longest non-meta word >= 4 chars)
    static constexpr const char* kIgnore[] = {
        "which","what","page","number","know","defined","definition","mentioned","found",
        "located","about","where","book","textbook","does","have","this","that","with","from"
    };
    std::string target;
    std::string cur;
    auto check_word = [&]() {
        if (cur.size() >= 4) {
            bool skip = false;
            for (const char* w : kIgnore) {
                if (cur == w) { skip = true; break; }
            }
            if (!skip && cur.size() > target.size()) target = cur;
        }
        cur.clear();
    };
    for (char c : q) {
        if (std::isalnum(static_cast<unsigned char>(c))) cur.push_back(c);
        else check_word();
    }
    check_word();
    if (target.empty()) {
        return "Tell me which topic you want to find a page number for (for example, 'Which page has oscillation defined?').";
    }

    for (const auto& f : all_facts) {
        if (f.id.rfind("agent_data_", 0) == 0 || f.id.rfind("syllabus_", 0) == 0 || f.id.rfind("ai_note_", 0) == 0) {
            continue;
        }
        const std::string low = to_lower_copy(f.text);
        if (low.find(target) != std::string::npos) {
            // Check for `[p.N]` page tag at start of stored fact
            if (f.text.rfind("[p.", 0) == 0) {
                size_t rb = f.text.find(']');
                if (rb != std::string::npos && rb > 3) {
                    const std::string pnum = f.text.substr(3, rb - 3);
                    return "\"" + target + "\" appears on Page " + pnum + " (note [" + f.id + "]): " +
                           f.text.substr(rb + 1);
                }
            }
            return "I found \"" + target + "\" in note [" + f.id + "]: " + f.text +
                   " (Re-upload the PDF via Web View to tag exact [p.N] page numbers.)";
        }
    }
    return "I checked all stored study notes and could not find \"" + target + "\" on any page.";
}

/// Safe recursive-descent BODMAS math evaluator (+, -, *, /, ^, parentheses) for ESP32-S3 (0 KB PSRAM).
struct SafeMathParser {
    const char* p = nullptr;
    bool ok       = true;
    bool div_zero = false;

    void skip_ws() {
        while (p && *p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    }

    double parse_expr() {
        double v = parse_term();
        while (ok) {
            skip_ws();
            if (*p == '+') { ++p; v += parse_term(); }
            else if (*p == '-') { ++p; v -= parse_term(); }
            else break;
        }
        return v;
    }

    double parse_term() {
        double v = parse_power();
        while (ok) {
            skip_ws();
            if (*p == '*') { ++p; v *= parse_power(); }
            else if (*p == '/') {
                ++p;
                double d = parse_power();
                if (std::fabs(d) < 1e-12) { ok = false; div_zero = true; return 0.0; }
                v /= d;
            } else break;
        }
        return v;
    }

    double parse_power() {
        double b = parse_unary();
        skip_ws();
        if (ok && *p == '^') {
            ++p;
            b = std::pow(b, parse_power());
        }
        return b;
    }

    double parse_unary() {
        skip_ws();
        if (*p == '+') { ++p; return parse_unary(); }
        if (*p == '-') { ++p; return -parse_unary(); }
        return parse_primary();
    }

    double parse_primary() {
        skip_ws();
        if (*p == '(') {
            ++p;
            double v = parse_expr();
            skip_ws();
            if (*p == ')') ++p;
            else ok = false;
            return v;
        }
        char* end = nullptr;
        double v = std::strtod(p, &end);
        if (end == p) { ok = false; return 0.0; }
        p = end;
        return v;
    }
};

inline std::string fmt_math_val(double v) {
    char buf[48];
    if (std::fabs(v - std::round(v)) < 1e-9) {
        std::snprintf(buf, sizeof(buf), "%.0f", std::round(v));
    } else {
        std::snprintf(buf, sizeof(buf), "%.4g", v);
    }
    return std::string(buf);
}

/// General Arithmetic & Everyday Math Solver for ESP32-S3 (+, -, *, /, ^, %, sqrt, natural language).
inline std::string try_solve_general_math(const std::string& raw_question) {
    const std::string low = to_lower_copy(raw_question);
    // Defer physics-unit & chemistry-unit problems to their dedicated scientific solvers
    if (low.find("kg") != std::string::npos || low.find("ohm") != std::string::npos ||
        low.find("volt") != std::string::npos || low.find("ampere") != std::string::npos ||
        low.find("hertz") != std::string::npos || low.find("oscillation") != std::string::npos ||
        low.find("m/s") != std::string::npos || low.find("mole") != std::string::npos ||
        low.find("molar") != std::string::npos) {
        return "";
    }

    // Collect numbers in query for verbal math ("add 25 and 37", "subtract 15 from 80", "15% of 240", "square root of 144")
    std::vector<double> nums;
    const char* s = low.c_str();
    while (*s) {
        if (std::isdigit(static_cast<unsigned char>(*s)) ||
            (*s == '-' && std::isdigit(static_cast<unsigned char>(s[1])))) {
            char* end = nullptr;
            double v = std::strtod(s, &end);
            if (end != s) { nums.push_back(v); s = end; continue; }
        }
        ++s;
    }

    if ((low.find("percent of") != std::string::npos || low.find("% of") != std::string::npos) && nums.size() >= 2) {
        const double ans = (nums[0] / 100.0) * nums[1];
        return fmt_math_val(nums[0]) + "% of " + fmt_math_val(nums[1]) + " is " + fmt_math_val(ans) + ".";
    }
    if ((low.find("square root") != std::string::npos || low.find("sqrt") != std::string::npos) && !nums.empty()) {
        if (nums[0] < 0.0) return "A real square root does not exist for a negative number.";
        return "The square root of " + fmt_math_val(nums[0]) + " is " + fmt_math_val(std::sqrt(nums[0])) + ".";
    }
    if (low.find("subtract") != std::string::npos && low.find("from") != std::string::npos && nums.size() >= 2) {
        return fmt_math_val(nums[1]) + " - " + fmt_math_val(nums[0]) + " = " + fmt_math_val(nums[1] - nums[0]) + ".";
    }
    if (low.find("add ") != std::string::npos && nums.size() >= 2) {
        return fmt_math_val(nums[0]) + " + " + fmt_math_val(nums[1]) + " = " + fmt_math_val(nums[0] + nums[1]) + ".";
    }
    if (low.find("multiply") != std::string::npos && nums.size() >= 2) {
        return fmt_math_val(nums[0]) + " * " + fmt_math_val(nums[1]) + " = " + fmt_math_val(nums[0] * nums[1]) + ".";
    }
    if (low.find("divide") != std::string::npos && nums.size() >= 2) {
        if (std::fabs(nums[1]) < 1e-12) return "Division by zero is undefined in mathematics.";
        return fmt_math_val(nums[0]) + " / " + fmt_math_val(nums[1]) + " = " + fmt_math_val(nums[0] / nums[1]) + ".";
    }

    // Translate verbal operators ("plus", "minus", "times", "divided by") into an arithmetic expression
    std::string expr = low;
    auto replace_all = [](std::string& str, const char* from, const char* to) {
        const size_t flen = std::strlen(from);
        const size_t tlen = std::strlen(to);
        size_t pos = str.find(from);
        while (pos != std::string::npos) {
            str.replace(pos, flen, to);
            pos = str.find(from, pos + tlen);
        }
    };
    replace_all(expr, "plus", "+");
    replace_all(expr, "minus", "-");
    replace_all(expr, "multiplied by", "*");
    replace_all(expr, "times", "*");
    replace_all(expr, "divided by", "/");

    // Extract clean math substring if expression contains at least one operator and two digits
    std::string clean_expr;
    bool has_op = false;
    int digit_cnt = 0;
    for (char c : expr) {
        if (std::isdigit(static_cast<unsigned char>(c)) || c == '.' || c == '(' || c == ')') {
            if (std::isdigit(static_cast<unsigned char>(c))) ++digit_cnt;
            clean_expr.push_back(c);
        } else if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^') {
            has_op = true;
            clean_expr.push_back(c);
        } else if (c == 'x' && !clean_expr.empty() && std::isdigit(static_cast<unsigned char>(clean_expr.back()))) {
            has_op = true;
            clean_expr.push_back('*');
        }
    }
    if (!has_op || digit_cnt < 2) return "";

    SafeMathParser parser{clean_expr.c_str(), true, false};
    const double res = parser.parse_expr();
    parser.skip_ws();
    if (parser.div_zero) return "Division by zero is undefined in mathematics.";
    if (!parser.ok || *parser.p != '\0' || !std::isfinite(res)) return "";
    return clean_expr + " = " + fmt_math_val(res) + ".";
}

/// Chemistry & Biology Logical & Scientific Engine for ESP32-S3 (0 KB PSRAM).
inline std::string try_chem_bio_answer(const std::string& raw_question,
                                       const std::vector<hdc::FactInfo>& all_facts) {
    const std::string q = to_lower_copy(raw_question);

    auto attach_if_same_domain = [&](const std::string& ans, const char* kw1, const char* kw2) -> std::string {
        for (const auto& f : all_facts) {
            if (f.id.rfind("agent_data_", 0) == 0 || f.id.rfind("syllabus_", 0) == 0 || f.id.rfind("ai_note_", 0) == 0) continue;
            const std::string fl = to_lower_copy(f.text);
            if (fl.find(kw1) != std::string::npos && fl.find(kw2) != std::string::npos) {
                return ans + "\nConnected to your uploaded notes: " + f.text;
            }
        }
        return ans;
    };

    // Chemistry core logic
    if (q.find("acid") != std::string::npos && q.find("base") != std::string::npos) {
        return attach_if_same_domain(
            "When an acid reacts with a base, they undergo neutralization: H+ ions from the acid combine with OH- ions from the base to form water (H2O) and a salt.",
            "acid", "base");
    }
    if (q.find("ionic") != std::string::npos || q.find("covalent") != std::string::npos) {
        return attach_if_same_domain(
            "Ionic bonds form by transferring electrons between atoms (creating opposite ions), whereas covalent bonds form when atoms share pairs of electrons.",
            "bond", "electron");
    }
    if (q.find("exothermic") != std::string::npos || q.find("endothermic") != std::string::npos) {
        return attach_if_same_domain(
            "Exothermic reactions release heat to the surroundings so temperature rises, while endothermic reactions absorb heat from the surroundings so temperature drops.",
            "heat", "reaction");
    }
    if (q.find("oxidation") != std::string::npos || q.find("reduction") != std::string::npos || q.find("redox") != std::string::npos) {
        return attach_if_same_domain(
            "Oxidation is the loss of electrons (or gain of oxygen), while reduction is the gain of electrons (or loss of oxygen). Both occur together in redox reactions.",
            "oxidation", "electron");
    }
    // Biology core logic
    if (q.find("osmosis") != std::string::npos || q.find("hypotonic") != std::string::npos || q.find("hypertonic") != std::string::npos) {
        if (q.find("hypotonic") != std::string::npos) {
            return attach_if_same_domain(
                "In a hypotonic solution, water enters the cell by osmosis: animal cells swell and may burst, while plant cells become firm and turgid.",
                "osmosis", "cell");
        }
        if (q.find("hypertonic") != std::string::npos) {
            return attach_if_same_domain(
                "In a hypertonic solution, water leaves the cell by osmosis so the cell shrinks (plasmolysis in plant cells).",
                "osmosis", "cell");
        }
        return attach_if_same_domain(
            "Osmosis is the movement of water molecules through a semi-permeable membrane from higher water concentration to lower water concentration.",
            "osmosis", "water");
    }
    if (q.find("photosynthesis") != std::string::npos || q.find("chlorophyll") != std::string::npos) {
        return attach_if_same_domain(
            "In photosynthesis, chloroplasts use sunlight captured by chlorophyll to combine carbon dioxide and water into glucose and oxygen: 6CO2 + 6H2O + light -> C6H12O6 + 6O2.",
            "photosynthesis", "glucose");
    }
    if (q.find("mitochondria") != std::string::npos || q.find("cellular respiration") != std::string::npos) {
        return attach_if_same_domain(
            "Cellular respiration in the mitochondria breaks down glucose with oxygen to release usable energy (ATP), producing carbon dioxide and water.",
            "mitochondria", "atp");
    }
    if (q.find("mitosis") != std::string::npos || q.find("meiosis") != std::string::npos) {
        return attach_if_same_domain(
            "Mitosis makes two identical diploid body cells for growth and repair, while meiosis makes four genetically varied haploid gametes for reproduction.",
            "mitosis", "cell");
    }
    return "";
}

}  // namespace webui
