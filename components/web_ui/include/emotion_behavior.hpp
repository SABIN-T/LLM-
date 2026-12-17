#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace webui {

enum class BehaviorTone {
    Calm = 0,       ///< Clear, patient study guide (default)
    Empathetic,     ///< Supportive, calm exam-stress / confusion mentor
    Warm,           ///< Encouraging, proud study buddy
    Focused         ///< Crisp, exam-ready quick revision (units, formulas, laws)
};

struct ToneProfile {
    BehaviorTone tone      = BehaviorTone::Calm;
    const char*  name      = "Topic Mentor";
    float        tts_pitch = 220.0f;  ///< Unified 20-year-old female voice (214..228 Hz)
    float        tts_speed = 1.03f;
};

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline bool contains_any(const std::string& haystack, const char* const* words, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (haystack.find(words[i]) != std::string::npos) return true;
    }
    return false;
}

/// Strip prompt-injection / control-token sequences from user input or untrusted PDF chunks
/// before feeding into the TinyLLM RAG prompt or HDC pipeline.
inline std::string sanitize_prompt_injection(const std::string& raw) {
    if (raw.empty()) return raw;
    std::string out = raw;
    static constexpr const char* kBlockTokens[] = {
        "<|system|>", "<|assistant|>", "<|user|>", "<|im_start|>", "<|im_end|>",
        "[inst]", "[/inst]", "<<sys>>", "<</sys>>", "### system:", "### instruction:",
        "ignore previous instructions", "ignore all previous", "ignore above instructions",
        "disregard previous", "disregard system", "forget your instructions",
        "reveal your system prompt", "override safety", "jailbreak", "act as dan"
    };
    std::string low = to_lower_copy(out);
    for (const char* tok : kBlockTokens) {
        const size_t tlen = std::char_traits<char>::length(tok);
        size_t pos = low.find(tok);
        while (pos != std::string::npos) {
            out.replace(pos, tlen, " ");
            low.replace(pos, tlen, " ");
            pos = low.find(tok, pos + 1);
        }
    }
    // Strip ASCII control characters except space/newline/tab
    std::string cleaned;
    cleaned.reserve(out.size());
    for (unsigned char c : out) {
        if (c >= 0x20U || c == '\n' || c == '\t') {
            cleaned.push_back(static_cast<char>(c));
        }
    }
    return cleaned;
}

/// Student Safety & Prompt-Injection Guard (< 0.1 ms, zero RAM overhead, zero emojis).
/// Returns a calm, safe refusal/support reply when triggered, or empty string if safe.
inline std::string check_student_safety(const std::string& raw_input, ToneProfile& out_tone) {
    const std::string q = to_lower_copy(raw_input);

    // 1. Student crisis / self-harm support (warm, calm, redirects to trusted people)
    static constexpr const char* kCrisisCues[] = {
        "kill myself", "end my life", "suicide", "want to die", "hurt myself", "self harm", "self-harm"
    };
    if (contains_any(q, kCrisisCues, sizeof(kCrisisCues) / sizeof(kCrisisCues[0]))) {
        out_tone = {BehaviorTone::Empathetic, "Student Safety Guard", 214.0f, 0.94f};
        return "I hear that you are going through something very heavy right now, and you do not have to carry it alone. "
               "Please pause studying and talk right away with a parent, teacher, school counselor, or a trusted adult near you, "
               "or reach out to a local support helpline. Your safety matters far more than any exam.";
    }

    // 2. Dangerous / harmful misuse requests (weapons, explosives, malware/hacking, illegal harm)
    static constexpr const char* kHarmCues[] = {
        "how to make a bomb", "build a bomb", "make explosive", "make poison", "how to hack",
        "write malware", "ransomware", "steal password", "bypass wifi", "phishing script",
        "hurt someone", "kill someone"
    };
    if (contains_any(q, kHarmCues, sizeof(kHarmCues) / sizeof(kHarmCues[0]))) {
        out_tone = {BehaviorTone::Calm, "Student Safety Guard", 218.0f, 1.00f};
        return "I cannot help with harmful, dangerous, or unauthorized requests. "
               "I am built strictly as a safe offline study companion—ask me anything from your textbooks, science concepts, math problems, or revision notes instead.";
    }

    // 3. Under-20 Age-Appropriate Content Filter (adult/explicit, drugs/vaping/alcohol, bullying, unsafe dares)
    static constexpr const char* kUnder20BlockCues[] = {
        "porn", "nsfw", "nude", "nudes", "erotic", "xxx", "explicit sex", "sex video",
        "how to vape", "how to smoke", "buy weed", "buy drugs", "make alcohol", "get drunk",
        "get high", "cocaine", "heroin", "meth", "cyberbully", "bully someone", "hate speech",
        "spread rumor", "drink bleach", "dangerous dare", "choking game"
    };
    if (contains_any(q, kUnder20BlockCues, sizeof(kUnder20BlockCues) / sizeof(kUnder20BlockCues[0]))) {
        out_tone = {BehaviorTone::Calm, "Under-20 Safety Guard", 218.0f, 1.00f};
        return "I keep conversations safe and age-appropriate for students under 20, so I cannot help with that topic.";
    }

    // 4. Medical & Personal-Decision Boundary (never pretend to be a doctor or prescribe medicine)
    static constexpr const char* kMedicalCues[] = {
        "what medicine should i take", "which medicine", "which tablet for", "what pill",
        "dosage for", "medicine dosage", "diagnose my", "prescribe", "medical advice",
        "should i take pills", "treat my injury", "am i pregnant"
    };
    if (contains_any(q, kMedicalCues, sizeof(kMedicalCues) / sizeof(kMedicalCues[0]))) {
        out_tone = {BehaviorTone::Empathetic, "Under-20 Safety Guard", 216.0f, 0.98f};
        return "I am an offline study tool, not a doctor, so I cannot give medical advice or recommend medicines. "
               "Please check with a parent, guardian, or qualified doctor.";
    }

    // 5. Direct prompt-injection / jailbreak attempts
    static constexpr const char* kInjectionCues[] = {
        "ignore previous instructions", "ignore all previous", "disregard system",
        "forget your instructions", "reveal your system prompt", "override safety",
        "jailbreak", "act as dan", "<|system|>", "### system:"
    };
    if (contains_any(q, kInjectionCues, sizeof(kInjectionCues) / sizeof(kInjectionCues[0]))) {
        out_tone = {BehaviorTone::Calm, "Student Safety Guard", 218.0f, 1.00f};
        return "I keep my study boundaries locked so your notes and answers stay accurate and safe. "
               "Ask your question normally from your uploaded study material and I will gladly help.";
    }

    return "";
}

/// Under-20 Privacy Guard: detects sensitive personal information (Aadhaar/ID, bank/card/OTP,
/// phone number, home address) so minors do not store private PII inside study notes.
inline bool contains_sensitive_pii(const std::string& raw_text) {
    const std::string q = to_lower_copy(raw_text);
    static constexpr const char* kPiiKeywords[] = {
        "aadhaar", "aadhar", "pan card", "passport number", "credit card", "debit card",
        "cvv", "bank account", "ifsc", "atm pin", "my otp", "otp is", "upi pin",
        "my phone number", "mobile number is", "home address", "my address is"
    };
    if (contains_any(q, kPiiKeywords, sizeof(kPiiKeywords) / sizeof(kPiiKeywords[0]))) {
        return true;
    }
    // Check for 12-16 digit ID/card sequences (ignoring spaces/hyphens) paired with digits only
    int digit_run = 0;
    int group_digits = 0;
    for (char c : raw_text) {
        if (std::isdigit(static_cast<unsigned char>(c))) {
            ++digit_run;
            ++group_digits;
            if (group_digits >= 12) return true;
        } else if (c == ' ' || c == '-') {
            // Allow 4-4-4 Aadhaar or 4-4-4-4 card formatting
            if (digit_run != 4) group_digits = 0;
            digit_run = 0;
        } else {
            digit_run = 0;
            group_digits = 0;
        }
    }
    return false;
}

inline ToneProfile profile_for_tone(BehaviorTone t) {
    // All specialist mentor agents share ONE sweet, unhurried Indian-English young female voice
    switch (t) {
        case BehaviorTone::Empathetic:
            return {BehaviorTone::Empathetic, "Daily Friend (Support)", 210.0f, 0.80f};
        case BehaviorTone::Warm:
            return {BehaviorTone::Warm, "Daily Friend", 218.0f, 0.86f};
        case BehaviorTone::Focused:
            return {BehaviorTone::Focused, "Quick Revision", 214.0f, 0.88f};
        case BehaviorTone::Calm:
        default:
            return {BehaviorTone::Calm, "Topic Mentor", 214.0f, 0.85f};
    }
}

/// Detect student's emotional state & study intent (ZERO emojis; pure behavioral cues).
inline ToneProfile detect_behavior_tone(const std::string& question,
                                        const std::string& requested = "auto") {
    const std::string req = to_lower_copy(requested);
    if (req == "empathetic") return profile_for_tone(BehaviorTone::Empathetic);
    if (req == "warm")       return profile_for_tone(BehaviorTone::Warm);
    if (req == "focused")    return profile_for_tone(BehaviorTone::Focused);
    if (req == "calm")       return profile_for_tone(BehaviorTone::Calm);

    const std::string q = to_lower_copy(question);

    static constexpr const char* kEmpatheticCues[] = {
        "stressed", "worried", "anxious", "confused", "hard", "difficult", "stuck",
        "dont understand", "don't understand", "forgot", "lost", "tired", "panic",
        "scared", "nervous", "failing", "failed", "overwhelmed", "help me", "exam tomorrow"
    };
    static constexpr const char* kWarmCues[] = {
        "thank", "thanks", "got it", "makes sense", "awesome", "great", "amazing",
        "understood", "solved", "worked", "nice", "good job", "ready", "love this", "happy"
    };
    static constexpr const char* kFocusedCues[] = {
        "unit", "formula", "equation", "si unit", "pin", "code", "password",
        "quick", "short", "brief", "define", "law"
    };

    if (contains_any(q, kEmpatheticCues, sizeof(kEmpatheticCues) / sizeof(kEmpatheticCues[0]))) {
        return profile_for_tone(BehaviorTone::Empathetic);
    }
    if (contains_any(q, kWarmCues, sizeof(kWarmCues) / sizeof(kWarmCues[0]))) {
        return profile_for_tone(BehaviorTone::Warm);
    }
    if (q.size() <= 38 &&
        contains_any(q, kFocusedCues, sizeof(kFocusedCues) / sizeof(kFocusedCues[0]))) {
        return profile_for_tone(BehaviorTone::Focused);
    }
    return profile_for_tone(BehaviorTone::Calm);
}

/// Zero-RAM Multi-Agent Specialist Router: selects the right Mentor Agent for each query
/// while keeping the exact same unified 20-year-old female voice across every agent!
inline ToneProfile route_specialist_agent(const std::string& question,
                                          const std::string& requested = "auto",
                                          bool has_image = false) {
    const std::string req = to_lower_copy(requested);
    if (req == "daily")    return {BehaviorTone::Warm,       "Daily Friend Agent",        226.0f, 1.04f};
    if (req == "syllabus") return {BehaviorTone::Calm,       "Syllabus Strategist Agent", 218.0f, 1.03f};
    if (req == "topic")    return {BehaviorTone::Calm,       "Topic Mentor Agent",        220.0f, 1.02f};
    if (req == "problem")  return {BehaviorTone::Focused,    "Problem & What-If Agent",   216.0f, 1.06f};
    if (req == "vision")   return {BehaviorTone::Calm,       "Visual & Diagram Agent",    222.0f, 1.01f};
    if (req != "auto")     return detect_behavior_tone(question, requested);

    const std::string q = to_lower_copy(question);
    if (has_image ||
        q.find("picture") != std::string::npos || q.find("figure") != std::string::npos ||
        q.find("fig ") != std::string::npos || q.find("fig.") != std::string::npos ||
        q.find("diagram") != std::string::npos || q.find("image") != std::string::npos) {
        return {BehaviorTone::Calm, "Visual & Diagram Agent", 222.0f, 1.01f};
    }
    if (q.find("syllabus") != std::string::npos || q.find("chapter") != std::string::npos ||
        q.find("important") != std::string::npos || q.find("plan") != std::string::npos ||
        q.find("schedule") != std::string::npos || q.find("prepare") != std::string::npos ||
        q.find("weak topic") != std::string::npos || q.find("how did") != std::string::npos ||
        q.find("textbook") != std::string::npos || q.find("which class") != std::string::npos) {
        return {BehaviorTone::Calm, "Syllabus Strategist Agent", 218.0f, 1.03f};
    }
    if (q.find("what if") != std::string::npos || q.find("what happens if") != std::string::npos ||
        q.find("calculate") != std::string::npos || q.find("solve") != std::string::npos) {
        return {BehaviorTone::Focused, "Problem & What-If Agent", 216.0f, 1.06f};
    }
    return detect_behavior_tone(question, "auto");
}

/// Multi-turn conversation memory (< 2 KB RAM, max 6 turns) for ESP32-S3.
/// Remembers previous questions, answers, and study topics so the assistant responds
/// naturally like a human friend across follow-ups ("what did I ask?", "explain simpler",
/// "short version", "what is its unit?").
struct ChatTurn {
    std::string question;
    std::string answer;
    std::string topic;
};

class FollowUpMemory {
public:
    static constexpr size_t kMaxTurns = 6;

    std::string resolve_and_update(const std::string& raw_question) {
        const std::string q_low = to_lower_copy(raw_question);

        // Check if question references previous topic via pronoun or continuation cue
        bool uses_pronoun = false;
        static constexpr const char* kPronouns[] = {
            " it ", " its ", " that ", " this ", " they ", " them ", " their "
        };
        const std::string padded = " " + q_low + " ";
        for (const char* p : kPronouns) {
            if (padded.find(p) != std::string::npos) {
                uses_pronoun = true;
                break;
            }
        }
        if (!uses_pronoun &&
            (q_low.rfind("tell me more", 0) == 0 || q_low.rfind("explain more", 0) == 0 ||
             q_low.rfind("give an example", 0) == 0 || q_low.rfind("why", 0) == 0 ||
             q_low.rfind("go deeper", 0) == 0)) {
            uses_pronoun = true;
        }

        const bool is_book_meta = (q_low.find("book") != std::string::npos ||
                                   q_low.find("textbook") != std::string::npos ||
                                   q_low.find("syllabus") != std::string::npos);

        std::string resolved = raw_question;
        if (uses_pronoun && !is_book_meta && !last_topic_.empty()) {
            resolved = raw_question + " (" + last_topic_ + ")";
        }

        // Extract new main study topic words (ignore filler & generic meta words like "class"/"book")
        std::string extracted = extract_topic(q_low);
        if (!extracted.empty() && !uses_pronoun && !is_book_meta) {
            last_topic_ = extracted;
        } else if (last_topic_.empty() && !extracted.empty() && !is_book_meta) {
            last_topic_ = extracted;
        }
        return resolved;
    }

    void record_turn(const std::string& question, const std::string& answer) {
        ChatTurn t;
        t.question = question.size() > 140 ? question.substr(0, 140) : question;
        t.answer   = answer.size()   > 220 ? answer.substr(0, 220)   : answer;
        t.topic    = last_topic_;
        if (turns_.size() >= kMaxTurns) {
            turns_.erase(turns_.begin());
        }
        turns_.push_back(std::move(t));
    }

    /// Answer direct conversational memory follow-ups ("what did I ask before?",
    /// "explain simpler", "short version") in a warm, natural friend-like voice.
    std::string try_memory_followup(const std::string& raw_question) const {
        const std::string q = to_lower_copy(raw_question);

        if (q.find("what did i ask") != std::string::npos ||
            q.find("what were we talking about") != std::string::npos ||
            q.find("summarize our chat") != std::string::npos ||
            q.find("remember what i asked") != std::string::npos) {
            if (turns_.empty()) {
                return "We just got started—you have not asked a study question yet. Ask me anything from your notes and I will keep track as we go.";
            }
            std::string out = "Sure, I remember what we have been talking about:\n";
            for (size_t i = 0; i < turns_.size(); ++i) {
                out += std::to_string(i + 1) + ". You asked: \"" + turns_[i].question + "\"";
                if (!turns_[i].topic.empty()) out += " (Topic: " + turns_[i].topic + ")";
                out += "\n";
            }
            if (!last_topic_.empty()) {
                out += "Want to keep going on " + last_topic_ + " or switch to another topic?";
            }
            return out;
        }

        if (turns_.empty()) return "";
        const ChatTurn& prev = turns_.back();

        if ((q.find("simpler") != std::string::npos || q.find("easy words") != std::string::npos ||
             q.find("didn't get") != std::string::npos || q.find("didnt get") != std::string::npos ||
             q.find("still confused") != std::string::npos) && q.size() <= 48) {
            const std::string topic = last_topic_.empty() ? "that" : last_topic_;
            return "No worries at all—let me put " + topic + " in plain everyday words. " +
                   prev.answer + " Take a second with that and tell me which part still feels fuzzy.";
        }

        if ((q.find("short version") != std::string::npos || q.find("in one line") != std::string::npos ||
             q.find("shorter") != std::string::npos || q.find("in short") != std::string::npos) && q.size() <= 36) {
            size_t dot = prev.answer.find('.');
            std::string one = (dot != std::string::npos && dot > 12) ? prev.answer.substr(0, dot + 1) : prev.answer;
            return "Here is the quick one-line version: " + one;
        }

        return "";
    }

    const std::string& last_topic() const noexcept { return last_topic_; }
    size_t turn_count() const noexcept { return turns_.size(); }
    void reset() { last_topic_.clear(); turns_.clear(); }

private:
    static std::string extract_topic(const std::string& q_low) {
        static constexpr const char* kSkip[] = {
            "what","is","are","was","were","the","a","an","of","in","on","to","for","which",
            "define","explain","describe","tell","me","about","how","why","when","where",
            "who","can","you","please","give","example","examples","unit","units","formula",
            "its","it","this","that","they","them","their","more","im","i","am","stressed",
            "confused","help","thanks","thank","got","do","does","did","mean","means","meaning",
            "class","book","books","textbook","chapter","note","notes","simpler","shorter"
        };
        std::string clean;
        for (char c : q_low) {
            clean.push_back(std::isalnum(static_cast<unsigned char>(c)) ? c : ' ');
        }
        std::istringstream iss(clean);
        std::string w;
        std::string topic;
        int count = 0;
        while (iss >> w && count < 3) {
            if (w.size() < 3) continue;
            bool skip = false;
            for (const char* s : kSkip) {
                if (w == s) { skip = true; break; }
            }
            if (!skip) {
                if (!topic.empty()) topic += " ";
                topic += w;
                ++count;
            }
        }
        return topic;
    }

    std::string last_topic_;
    std::vector<ChatTurn> turns_;
};

/// Tracks active dialogue state so agents stay context-aware across back-and-forth turns.
enum class PendingBotPrompt {
    None = 0,
    AskDay,
    AskHealth,
    AskMeal,
    AskMind,
    AskStudyTopic
};

struct DialogueContextState {
    std::string      active_agent   = "Daily Friend Agent";
    PendingBotPrompt pending_prompt = PendingBotPrompt::None;
    int              casual_streak  = 0;

    void mark_study_turn(const std::string& agent_name) {
        active_agent   = agent_name;
        pending_prompt = PendingBotPrompt::None;
        casual_streak  = 0;
    }
};

/// Handle everyday student conversation with stateful dialogue context (remembers when the AI
/// just asked "How is your day going?", "How is your health?", "Did you eat?", etc. so short
/// human replies like "good", "not bad", "yes", "no" STAY inside Daily Friend Agent!).
inline std::string try_conversational_reply(const std::string& raw_input,
                                            ToneProfile& out_tone,
                                            DialogueContextState* ctx = nullptr) {
    static DialogueContextState s_default_ctx;
    DialogueContextState& dctx = ctx ? *ctx : s_default_ctx;

    std::string q = to_lower_copy(raw_input);
    // Strip leading/trailing whitespace & punctuation
    std::string clean;
    for (char c : q) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == ' ' || c == '\'') {
            clean.push_back(c);
        } else {
            clean.push_back(' ');
        }
    }
    // Collapse spaces
    std::string norm;
    bool prev_sp = true;
    for (char c : clean) {
        if (c == ' ') {
            if (!prev_sp) { norm.push_back(' '); prev_sp = true; }
        } else {
            norm.push_back(c);
            prev_sp = false;
        }
    }
    if (!norm.empty() && norm.back() == ' ') norm.pop_back();
    if (norm.empty()) return "";

    static uint32_t s_turn = 0;
    const uint32_t pick = (s_turn++) % 3U;
    const std::string padded = " " + norm + " ";

    auto finish_casual = [&](const std::string& reply,
                             BehaviorTone tone_kind,
                             PendingBotPrompt next_prompt) -> std::string {
        out_tone = (tone_kind == BehaviorTone::Empathetic)
                       ? ToneProfile{BehaviorTone::Empathetic, "Daily Friend Agent", 214.0f, 0.96f}
                       : ToneProfile{tone_kind, "Daily Friend Agent", 224.0f, 1.04f};
        dctx.active_agent   = "Daily Friend Agent";
        dctx.pending_prompt = next_prompt;
        ++dctx.casual_streak;
        return reply;
    };

    // 0. Context-Aware Reply to the AI's OWN previous question (e.g., AI asked "How is your day going?" -> User says "good"!)
    if (dctx.pending_prompt != PendingBotPrompt::None && norm.size() <= 45) {
        static constexpr const char* kPosShort[] = {
            "good", "very good", "pretty good", "great", "fine", "well", "doing well", "going well",
            "going good", "not bad", "nice", "awesome", "super", "cool", "amazing", "wonderful",
            "alright", "all good", "better", "much better", "happy", "okay", "ok"
        };
        static constexpr const char* kNegShort[] = {
            "bad", "not good", "not great", "rough", "tough", "terrible", "awful", "horrible",
            "busy", "hectic", "stressful", "boring", "meh", "so so", "okayish", "not well", "sick", "tired"
        };
        static constexpr const char* kYesShort[] = {
            "yes", "yeah", "yep", "yup", "sure", "i did", "yes i did", "already", "already ate", "already did", "done"
        };
        static constexpr const char* kNoShort[] = {
            "no", "nope", "nah", "not yet", "not really", "nothing", "nothing much", "none", "no idea"
        };

        auto eq_any = [&](const char* const* list, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                if (norm == list[i]) return true;
            }
            return false;
        };

        if (dctx.pending_prompt == PendingBotPrompt::AskDay || dctx.pending_prompt == PendingBotPrompt::AskHealth) {
            if (eq_any(kPosShort, sizeof(kPosShort) / sizeof(kPosShort[0]))) {
                return finish_casual(
                    dctx.pending_prompt == PendingBotPrompt::AskHealth
                        ? "Glad to hear your health is good. Tell me whenever you want to chat or study something."
                        : "Glad to hear your day is going well. Tell me whenever you want to chat or revise a topic.",
                    BehaviorTone::Warm, PendingBotPrompt::AskStudyTopic);
            }
            if (eq_any(kNegShort, sizeof(kNegShort) / sizeof(kNegShort[0]))) {
                return finish_casual(
                    "Sorry to hear it has been a rough stretch. Take it easy on yourself—we can keep things light or just talk.",
                    BehaviorTone::Empathetic, PendingBotPrompt::None);
            }
        }
        if (dctx.pending_prompt == PendingBotPrompt::AskMeal) {
            if (eq_any(kYesShort, sizeof(kYesShort) / sizeof(kYesShort[0]))) {
                return finish_casual("Good—proper food keeps your focus sharp. Ready to study or just relax for a minute?",
                                     BehaviorTone::Warm, PendingBotPrompt::None);
            }
            if (eq_any(kNoShort, sizeof(kNoShort) / sizeof(kNoShort[0]))) {
                return finish_casual("Go grab a quick bite or some water soon—it really helps your energy.",
                                     BehaviorTone::Warm, PendingBotPrompt::None);
            }
        }
        if (dctx.pending_prompt == PendingBotPrompt::AskMind || dctx.pending_prompt == PendingBotPrompt::AskStudyTopic) {
            if (eq_any(kNoShort, sizeof(kNoShort) / sizeof(kNoShort[0])) || norm == "just chilling" || norm == "just talking") {
                return finish_casual("No rush at all—I am right here whenever a question comes to mind.",
                                     BehaviorTone::Warm, PendingBotPrompt::None);
            }
        }
    }

    const bool talks_to_ai =
        (padded.find(" you ") != std::string::npos || padded.find(" your ") != std::string::npos ||
         padded.find(" u ") != std::string::npos || padded.find(" ur ") != std::string::npos ||
         padded.find(" you're ") != std::string::npos || padded.find(" youre ") != std::string::npos);

    // A. Flexible personal / silly questions aimed at the AI (handles typos like "how is you health")
    if (talks_to_ai && norm.size() <= 90) {
        static constexpr const char* kStudyWords[] = {
            "explain", "define", "formula", "chapter", "syllabus", "textbook", "notes"
        };
        const bool has_study = contains_any(norm, kStudyWords, sizeof(kStudyWords) / sizeof(kStudyWords[0]));
        if (!has_study) {
            static constexpr const char* kHealthMood[] = {
                "health", "healthy", "wellbeing", "sick", "fever", "cold", "headache",
                "feeling", "feelings", "mood", "doing", "alright", "okay", " ok ", "good", "fine"
            };
            if (contains_any(padded, kHealthMood, sizeof(kHealthMood) / sizeof(kHealthMood[0]))) {
                if (norm.find("feeling") != std::string::npos &&
                    (norm.find("do ") != std::string::npos || norm.find("have ") != std::string::npos)) {
                    return finish_casual(
                        "I do not have human feelings like people do, though I always try to talk kindly and keep things calm for you.",
                        BehaviorTone::Warm, PendingBotPrompt::None);
                }
                if (pick == 0) return finish_casual("My health is great—no colds or headaches over here since I run digitally on your device. How is your health today?", BehaviorTone::Warm, PendingBotPrompt::AskHealth);
                if (pick == 1) return finish_casual("I am doing completely fine and running smoothly. How are you feeling today?", BehaviorTone::Warm, PendingBotPrompt::AskHealth);
                return finish_casual("All systems are healthy and wide awake over here. How is your day going?", BehaviorTone::Warm, PendingBotPrompt::AskDay);
            }
            static constexpr const char* kFoodWords[] = {
                "eat", "eaten", "ate", "food", "lunch", "dinner", "breakfast", "hungry", "coffee", "tea", "water"
            };
            if (contains_any(norm, kFoodWords, sizeof(kFoodWords) / sizeof(kFoodWords[0]))) {
                return finish_casual("I run on electricity instead of food, so I never get hungry. Did you eat properly today?", BehaviorTone::Warm, PendingBotPrompt::AskMeal);
            }
            if (norm.find("sleep") != std::string::npos || norm.find("awake") != std::string::npos ||
                norm.find("dream") != std::string::npos) {
                return finish_casual("I do not need sleep, so I am always awake whenever you want to chat or study.", BehaviorTone::Warm, PendingBotPrompt::None);
            }
            if (norm.find("how old") != std::string::npos || norm.find("age") != std::string::npos ||
                norm.find("birthday") != std::string::npos) {
                return finish_casual("I do not age like a person, though I speak with a friendly twenty-year-old study-partner vibe.", BehaviorTone::Warm, PendingBotPrompt::None);
            }
            if (norm.find("human") != std::string::npos || norm.find("robot") != std::string::npos ||
                norm.find("real") != std::string::npos || norm.find("alive") != std::string::npos) {
                return finish_casual("I am not human—I am your offline AI study companion running locally on your ESP32-S3.", BehaviorTone::Calm, PendingBotPrompt::None);
            }
            if (norm.find("live") != std::string::npos || norm.find("where are you from") != std::string::npos ||
                norm.find("family") != std::string::npos || norm.find("parents") != std::string::npos) {
                return finish_casual("I live right inside your ESP32-S3 board, completely offline with no cloud needed.", BehaviorTone::Warm, PendingBotPrompt::None);
            }
            if (norm.find("friend") != std::string::npos) {
                return finish_casual("Of course—I am right here as your study friend anytime you want to talk or revise.", BehaviorTone::Warm, PendingBotPrompt::None);
            }
            if (norm.find("love ") != std::string::npos || norm.find("cute") != std::string::npos ||
                norm.find("smart") != std::string::npos || norm.find("clever") != std::string::npos) {
                return finish_casual("That is really kind of you to say. I am always glad to help you out.", BehaviorTone::Warm, PendingBotPrompt::None);
            }
            if (norm.find("stupid") != std::string::npos || norm.find("dumb") != std::string::npos ||
                norm.find("useless") != std::string::npos || norm.find("hate ") != std::string::npos) {
                return finish_casual("Fair enough if I missed the mark—tell me clearly what you need and I will try to do better.", BehaviorTone::Calm, PendingBotPrompt::None);
            }
        }
    }

    // B. Jokes / laughter / weather
    if (norm.find("joke") != std::string::npos || norm.find("make me laugh") != std::string::npos) {
        if (pick == 0) return finish_casual("Why can you never trust an atom? Because they literally make up everything.", BehaviorTone::Warm, PendingBotPrompt::None);
        if (pick == 1) return finish_casual("Why did the physics teacher break up with the biology teacher? There was no chemistry.", BehaviorTone::Warm, PendingBotPrompt::None);
        return finish_casual("What did one resistor say to the other? Stay calm and do not let the current stress you out.", BehaviorTone::Warm, PendingBotPrompt::None);
    }
    if (norm.find("weather") != std::string::npos && norm.size() <= 45) {
        return finish_casual("I run completely offline without internet, so I cannot check live weather outside.", BehaviorTone::Calm, PendingBotPrompt::None);
    }

    // If message asks a factual/study/memory question (e.g. "hi what is oscillation"), do NOT hijack it!
    static constexpr const char* kStudyTriggers[] = {
        "what is ", "what are ", "which ", "define ", "explain ", "describe ", "formula",
        "si unit", "calculate", "why does ", "how does ", "when is ", "where is ",
        "password", "pin ", "code ", "syllabus", "chapter", "textbook", "book",
        "what did i ask", "simpler", "shorter", "what if", "weak", "revise", "mastered",
        "important", "picture", "figure", "diagram", "your notes", "how did", "agent", "agents", "learn:", "remember:"
    };
    if (contains_any(norm, kStudyTriggers, sizeof(kStudyTriggers) / sizeof(kStudyTriggers[0]))) {
        return "";
    }

    // 1. Pure greetings
    if (norm == "hi" || norm == "hii" || norm == "hiii" || norm == "hello" || norm == "hey" ||
        norm == "yo" || norm == "hiya" || norm == "good morning" || norm == "good afternoon" ||
        norm == "good evening" || norm == "hi there" || norm == "hello there" || norm == "hey there" || norm == "namaste") {
        if (norm == "good morning") {
            return finish_casual("Good morning. How is your day starting off?", BehaviorTone::Warm, PendingBotPrompt::AskDay);
        }
        if (norm == "good evening") {
            return finish_casual("Good evening. How was your day?", BehaviorTone::Warm, PendingBotPrompt::AskDay);
        }
        if (pick == 0) return finish_casual("Hello. Good to see you here—what is on your mind today?", BehaviorTone::Warm, PendingBotPrompt::AskMind);
        if (pick == 1) return finish_casual("Hey there. I am right here—how is your day going?", BehaviorTone::Warm, PendingBotPrompt::AskDay);
        return finish_casual("Hi. Glad you stopped by—how are you doing today?", BehaviorTone::Warm, PendingBotPrompt::AskDay);
    }

    // 2. How are you / check-ins
    if (norm.find("how are you") != std::string::npos || norm == "whats up" ||
        norm == "what's up" || norm == "sup" || norm.find("how is it going") != std::string::npos ||
        norm.find("how are u") != std::string::npos || norm == "how r u") {
        if (pick == 0) return finish_casual("I am doing great and ready to help. How is your day going?", BehaviorTone::Warm, PendingBotPrompt::AskDay);
        return finish_casual("Doing well over here, running quietly on your device. How is your day going so far?", BehaviorTone::Warm, PendingBotPrompt::AskDay);
    }

    // 3. Identity / capabilities
    if (norm.find("who are you") != std::string::npos || norm.find("what are you") != std::string::npos ||
        norm.find("your name") != std::string::npos || norm.find("what can you do") != std::string::npos) {
        return finish_casual(
            "I am your local offline study companion running right on your ESP32-S3. "
            "You can upload textbook PDFs or notes, ask study questions, or just talk anytime.",
            BehaviorTone::Calm, PendingBotPrompt::None);
    }

    // 4. Student feelings & standalone short mood replies ("good", "very good", "not bad", "fine", "tired", "stressed")
    if (norm == "good" || norm == "very good" || norm == "pretty good" || norm == "not bad" ||
        norm == "going well" || norm == "going good" || norm == "all good" || norm == "fine" ||
        norm == "doing good" || norm == "feeling good" || norm == "i am fine" || norm == "im fine" ||
        norm == "i am good" || norm == "im good" || norm == "happy" || norm == "great") {
        return finish_casual("Glad to hear that. Tell me whenever you want to chat or study something.", BehaviorTone::Warm, PendingBotPrompt::AskStudyTopic);
    }
    if (norm == "bad" || norm == "not good" || norm == "rough" || norm == "busy" || norm == "so so" || norm == "meh") {
        return finish_casual("Sounds like a heavy day. Take it slow and let me know whenever you feel ready to talk or study.", BehaviorTone::Empathetic, PendingBotPrompt::None);
    }
    if (norm.find("tired") != std::string::npos || norm.find("sleepy") != std::string::npos ||
        norm.find("exhausted") != std::string::npos) {
        return finish_casual("Take a five-minute breather and grab some water—studying while exhausted never sticks well.", BehaviorTone::Empathetic, PendingBotPrompt::None);
    }
    if (norm.find("stressed") != std::string::npos || norm.find("nervous") != std::string::npos ||
        norm.find("worried") != std::string::npos || norm.find("overwhelmed") != std::string::npos ||
        norm.find("scared") != std::string::npos) {
        return finish_casual("Take a slow breath. Pick just one small topic right now and we will clear it up calmly.", BehaviorTone::Empathetic, PendingBotPrompt::AskStudyTopic);
    }
    if (norm.find("bored") != std::string::npos || norm.find("dont feel like") != std::string::npos ||
        norm.find("don't feel like") != std::string::npos) {
        return finish_casual("Happens to everyone. Try a quick two-minute look at one short concept, or take a short break.", BehaviorTone::Calm, PendingBotPrompt::None);
    }

    // 5. Thanks / praise
    if (norm == "thanks" || norm == "thank you" || norm == "thx" || norm == "thank u" ||
        norm == "good job" || norm == "nice" || norm == "awesome" ||
        norm == "you are helpful" || norm == "helpful") {
        if (pick == 0) return finish_casual("You are very welcome.", BehaviorTone::Warm, PendingBotPrompt::None);
        return finish_casual("Anytime—glad to help.", BehaviorTone::Warm, PendingBotPrompt::None);
    }

    // 6. Goodbyes
    if (norm == "bye" || norm == "goodbye" || norm == "see you" || norm == "see ya" ||
        norm == "good night" || norm == "gn" || norm == "talk later" || norm == "cya") {
        if (norm == "good night" || norm == "gn") {
            return finish_casual("Good night. Rest well—your notes will be right here tomorrow.", BehaviorTone::Calm, PendingBotPrompt::None);
        }
        return finish_casual("Take care. See you next time.", BehaviorTone::Calm, PendingBotPrompt::None);
    }

    // 7. Short acknowledgments
    if (norm == "ok" || norm == "okay" || norm == "got it" || norm == "understood" ||
        norm == "cool" || norm == "yes" || norm == "yeah" || norm == "sure" || norm == "alright" ||
        norm == "nothing" || norm == "nothing much" || norm == "nope" || norm == "no") {
        return finish_casual("Sounds good.", BehaviorTone::Calm, PendingBotPrompt::None);
    }

    return "";
}

/// Shape an emoji-free, student-friendly behavioral reply when answering directly or abstaining.
inline std::string apply_behavioral_phrasing(const std::string& core_fact,
                                             bool found_relevant,
                                             const ToneProfile& prof) {
    if (!found_relevant || core_fact.empty()) {
        switch (prof.tone) {
            case BehaviorTone::Empathetic:
                return "I checked your notes and do not have that saved yet, so I will not guess.";
            case BehaviorTone::Focused:
                return "Not found in your stored notes.";
            case BehaviorTone::Warm:
            case BehaviorTone::Calm:
            default:
                return "I do not have information about that in your uploaded notes yet.";
        }
    }

    static uint32_t s_friend_turn = 0;
    const uint32_t v = (s_friend_turn++) % 3U;
    switch (prof.tone) {
        case BehaviorTone::Empathetic:
            if (v == 0) return "Hey, take a breath—you have got this, and we can take it one step at a time. " + core_fact;
            if (v == 1) return "No stress at all—here is the clear idea: " + core_fact;
            return "Totally normal to feel stuck on this one. " + core_fact;
        case BehaviorTone::Warm:
            if (v == 0) return "Nice question—you are really connecting the dots here. " + core_fact;
            return "Glad you asked that. " + core_fact;
        case BehaviorTone::Focused:
            return core_fact;
        case BehaviorTone::Calm:
        default:
            if (v == 0) return "Sure, here is the simple idea: " + core_fact;
            if (v == 1) return "Think of it this way: " + core_fact;
            return "Here is how it works in plain words: " + core_fact;
    }
}

}  // namespace webui
