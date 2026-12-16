#pragma once

#include "emotion_behavior.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace webui {

struct WeakTopicEntry {
    std::string topic;
    int         struggle_count = 0;  ///< Incremented on "confused", "simpler", "stuck", "forgot"
    int         mastery_level  = 0;  ///< 0 = needs review, 1 = improving, 2+ = mastered
};

/// Compact Spaced-Repetition Weak-Topic Tracker (~4 KB RAM, ~2 KB LittleFS).
/// Automatically remembers which topics the student struggled with and surfaces them
/// during revision ("What are my weak topics?", "What should I revise?", "I mastered oscillation").
class WeakTopicTracker {
public:
    static constexpr size_t kMaxEntries = 32;

    void init(const std::string& file_path = "/littlefs/weak_topics.txt") {
        path_ = file_path;
        load();
    }

    /// Observe student cues and update struggle / mastery counts automatically.
    void observe_interaction(const std::string& raw_question, const std::string& active_topic) {
        if (active_topic.size() < 3) return;
        const std::string q = to_lower_copy(raw_question);

        const bool struggled =
            (q.find("didn't get") != std::string::npos) ||
            (q.find("didnt get") != std::string::npos) ||
            (q.find("dont understand") != std::string::npos) ||
            (q.find("don't understand") != std::string::npos) ||
            (q.find("confused") != std::string::npos) ||
            (q.find("simpler") != std::string::npos) ||
            (q.find("stuck") != std::string::npos) ||
            (q.find("forgot") != std::string::npos) ||
            (q.find("hard") != std::string::npos) ||
            (q.find("difficult") != std::string::npos);

        const bool understood =
            (q.find("got it") != std::string::npos) ||
            (q.find("makes sense") != std::string::npos) ||
            (q.find("understood") != std::string::npos) ||
            (q.find("clear now") != std::string::npos) ||
            (q.find("mastered") != std::string::npos);

        if (struggled) {
            auto& e = upsert(active_topic);
            e.struggle_count += 1;
            e.mastery_level = 0;
            save();
        } else if (understood) {
            auto* e = find(active_topic);
            if (e) {
                e->mastery_level += 1;
                if (e->struggle_count > 0) e->struggle_count -= 1;
                save();
            }
        }
    }

    void mark_mastered(const std::string& topic) {
        auto* e = find(topic);
        if (e) {
            e->mastery_level = 3;
            e->struggle_count = 0;
            save();
        }
    }

    /// Answer student questions about their weak topics or mastery status (zero emojis).
    std::string try_weak_topic_reply(const std::string& raw_question,
                                     const std::string& active_topic) {
        const std::string q = to_lower_copy(raw_question);

        // 1. "I mastered [topic]" / "Mark [topic] as mastered"
        if (q.find("mastered") != std::string::npos) {
            std::string target = active_topic;
            size_t pos = q.find("mastered ");
            if (pos != std::string::npos) {
                std::string tail = q.substr(pos + 9);
                if (tail.size() >= 3) target = tail;
            }
            if (!target.empty()) {
                mark_mastered(target);
                return "Nice work—I have marked " + target +
                       " as mastered in your revision tracker. Ready to tackle the next topic whenever you are.";
            }
        }

        // 2. "What are my weak topics?" / "What should I revise?"
        const bool asks_weak =
            (q.find("weak topic") != std::string::npos) ||
            (q.find("weak area") != std::string::npos) ||
            (q.find("what should i revise") != std::string::npos) ||
            (q.find("struggling with") != std::string::npos) ||
            (q.find("revision list") != std::string::npos);
        if (!asks_weak) return "";

        std::vector<WeakTopicEntry> due;
        for (const auto& e : entries_) {
            if (e.struggle_count > 0 && e.mastery_level < 2) {
                due.push_back(e);
            }
        }
        std::sort(due.begin(), due.end(),
                  [](const WeakTopicEntry& a, const WeakTopicEntry& b) {
                      return a.struggle_count > b.struggle_count;
                  });

        if (due.empty()) {
            return "You do not have any flagged weak topics right now—great job keeping up. "
                   "Whenever you tell me a concept feels confusing or ask me to explain it simpler, "
                   "I will quietly track it here so we can revise it together before exams.";
        }

        std::string out = "Here are the topics that felt tricky earlier, ordered by priority:\n";
        for (size_t i = 0; i < due.size() && i < 6; ++i) {
            out += std::to_string(i + 1) + ". " + due[i].topic +
                   " (flagged " + std::to_string(due[i].struggle_count) + "x)\n";
        }
        out += "Want to start with \"" + due[0].topic +
               "\"? Just ask me to explain it or say \"Quiz me on " + due[0].topic + "\".";
        return out;
    }

    size_t weak_count() const noexcept {
        size_t n = 0;
        for (const auto& e : entries_) {
            if (e.struggle_count > 0 && e.mastery_level < 2) ++n;
        }
        return n;
    }

    void clear() {
        entries_.clear();
        save();
    }

private:
    WeakTopicEntry* find(const std::string& topic) {
        const std::string key = to_lower_copy(topic);
        for (auto& e : entries_) {
            if (to_lower_copy(e.topic) == key) return &e;
        }
        return nullptr;
    }

    WeakTopicEntry& upsert(const std::string& topic) {
        if (auto* e = find(topic)) return *e;
        if (entries_.size() >= kMaxEntries) {
            entries_.erase(entries_.begin());
        }
        entries_.push_back(WeakTopicEntry{topic, 0, 0});
        return entries_.back();
    }

    void load() {
        entries_.clear();
        if (path_.empty()) return;
        FILE* f = std::fopen(path_.c_str(), "r");
        if (!f) return;
        char line[160];
        while (std::fgets(line, sizeof(line), f)) {
            char topic_buf[96] = {};
            int sc = 0, ml = 0;
            if (std::sscanf(line, "%95[^|]|%d|%d", topic_buf, &sc, &ml) == 3) {
                if (entries_.size() < kMaxEntries) {
                    entries_.push_back(WeakTopicEntry{topic_buf, sc, ml});
                }
            }
        }
        std::fclose(f);
    }

    void save() const {
        if (path_.empty()) return;
        FILE* f = std::fopen(path_.c_str(), "w");
        if (!f) return;
        for (const auto& e : entries_) {
            std::fprintf(f, "%s|%d|%d\n", e.topic.c_str(), e.struggle_count, e.mastery_level);
        }
        std::fclose(f);
    }

    std::string path_;
    std::vector<WeakTopicEntry> entries_;
};

}  // namespace webui
