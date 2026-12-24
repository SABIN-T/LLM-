#include "hdc_cognitive.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace hdc {

namespace {

inline std::string to_lower_trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start &&
           (std::isspace(static_cast<unsigned char>(s[end - 1])) ||
            s[end - 1] == '.' || s[end - 1] == ',' || s[end - 1] == ';' || s[end - 1] == ':')) {
        --end;
    }
    std::string out;
    out.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

inline std::string strip_page_tag(const std::string& text) {
    if (text.size() > 4 && text.compare(0, 3, "[p.") == 0) {
        const size_t rb = text.find(']');
        if (rb != std::string::npos && rb + 1 < text.size()) {
            return text.substr(rb + 1);
        }
    }
    return text;
}

inline std::string trim_words_limit(const std::string& s, size_t max_chars) {
    std::string out = to_lower_trim(s);
    if (out.size() > max_chars) {
        size_t cut = out.rfind(' ', max_chars);
        out = out.substr(0, (cut != std::string::npos && cut > 8) ? cut : max_chars);
    }
    return out;
}

inline bool is_meta_fact_id(const std::string& id) {
    return id.rfind("agent_data_", 0) == 0 ||
           id.rfind("syllabus_", 0) == 0 ||
           id.rfind("ai_note_", 0) == 0 ||
           id == "book_metadata";
}

inline bool is_bloom_stopword(const char* w, size_t len) noexcept {
    static constexpr const char* kSkip[] = {
        "the", "and", "for", "with", "that", "this", "from", "what", "which", "who",
        "how", "why", "when", "where", "are", "was", "were", "have", "has", "had",
        "can", "will", "does", "did", "about", "into", "your", "you", "they", "them",
        "their", "its", "not", "but", "all", "any", "define", "explain", "describe",
        "tell", "give", "show", "please", "mean", "means"
    };
    for (const char* s : kSkip) {
        if (std::strlen(s) == len && std::memcmp(w, s, len) == 0) return true;
    }
    return false;
}

struct RelationPattern {
    const char* phrase;
    const char* canonical;
};

constexpr RelationPattern kRelationPatterns[] = {
    {" is defined as ",   "is_defined_as"},
    {" is called ",       "is_called"},
    {" is known as ",     "is_called"},
    {" is measured in ",  "measured_in"},
    {" has si unit ",     "measured_in"},
    {" si unit is ",      "measured_in"},
    {" depends on ",      "depends_on"},
    {" is caused by ",    "caused_by"},
    {" causes ",          "causes"},
    {" increases ",       "increases"},
    {" decreases ",       "decreases"},
    {" equals ",          "equals"},
    {" contains ",        "contains"},
    {" consists of ",     "contains"},
    {" uses ",            "uses"},
    {" is a ",            "is_a"},
    {" is the ",          "is_a"}
};

void encode_triple_hv(const VsaTriple& t,
                      const HybridBscEncoder& encoder,
                      Hypervector2048& out) noexcept {
    Hypervector2048 hs, hr, ho, pr, po;
    encoder.encode_word_hv(t.subject.c_str(), t.subject.size(), hs);
    encoder.encode_word_hv(t.relation.c_str(), t.relation.size(), hr);
    encoder.encode_word_hv(t.object.c_str(), t.object.size(), ho);
    permute_rotl(hr, 1U, pr);
    permute_rotl(ho, 2U, po);
    bind_xor(hs, pr, out);
    bind_xor_inplace(out, po);
}

}  // namespace

/* ---------------- VsaKnowledgeGraph ---------------- */

VsaKnowledgeGraph::VsaKnowledgeGraph() noexcept {
    rematerialize_hv(0x47A53F119C0FFEE1ULL, tie_breaker_);
    graph_hv_.zero();
}

void VsaKnowledgeGraph::clear() noexcept {
    triples_.clear();
    entities_.clear();
    entity_hvs_.clear();
    acc_.reset();
    graph_hv_.zero();
}

void VsaKnowledgeGraph::register_entity(const std::string& entity,
                                        const HybridBscEncoder& encoder) {
    if (entity.empty() || entities_.size() >= kMaxEntities) return;
    if (std::find(entities_.begin(), entities_.end(), entity) != entities_.end()) return;
    Hypervector2048 hv;
    encoder.encode_word_hv(entity.c_str(), entity.size(), hv);
    entities_.push_back(entity);
    entity_hvs_.push_back(hv);
}

void VsaKnowledgeGraph::rebuild_graph_hv() {
    if (triples_.empty()) {
        graph_hv_.zero();
        return;
    }
    acc_.finalize(graph_hv_, tie_breaker_);
}

size_t VsaKnowledgeGraph::extract_and_add(const std::string& fact_id,
                                          const std::string& text,
                                          const HybridBscEncoder& encoder) {
    if (is_meta_fact_id(fact_id) || triples_.size() >= kMaxTriples) return 0;

    const std::string body = strip_page_tag(text);
    size_t added = 0;

    // Split on sentence delimiters '.', '!'
    size_t pos = 0;
    while (pos < body.size() && triples_.size() < kMaxTriples) {
        size_t end = body.find_first_of(".!;\n", pos);
        if (end == std::string::npos) end = body.size();
        const std::string sent = to_lower_trim(body.substr(pos, end - pos));
        pos = end + 1;
        if (sent.size() < 10) continue;

        for (const auto& pat : kRelationPatterns) {
            const size_t hit = sent.find(pat.phrase);
            if (hit == std::string::npos) continue;

            std::string subj = trim_words_limit(sent.substr(0, hit), 42);
            std::string obj  = trim_words_limit(sent.substr(hit + std::strlen(pat.phrase)), 72);
            // Strip trailing clauses that blur the object phrase
            const size_t comma = obj.find(',');
            if (comma != std::string::npos && comma >= 6) obj = to_lower_trim(obj.substr(0, comma));
            if (subj.size() < 2 || obj.size() < 2) continue;

            // Keep subject concise (last <= 4 words before relation phrase)
            size_t spaces = 0;
            size_t cut = subj.size();
            while (cut > 0) {
                if (subj[cut - 1] == ' ') {
                    ++spaces;
                    if (spaces >= 4) {
                        subj = subj.substr(cut);
                        break;
                    }
                }
                --cut;
            }

            // Avoid duplicate triples
            bool dup = false;
            for (const auto& ex : triples_) {
                if (ex.subject == subj && ex.relation == pat.canonical && ex.object == obj) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            VsaTriple t{subj, pat.canonical, obj, fact_id};
            Hypervector2048 thv;
            encode_triple_hv(t, encoder, thv);
            acc_.add(thv, 1);
            triples_.push_back(std::move(t));
            register_entity(subj, encoder);
            register_entity(obj, encoder);
            ++added;
            break;  // At most one primary triple per sentence to keep graph clean
        }
    }

    if (added > 0) {
        rebuild_graph_hv();
    }
    return added;
}

std::vector<VsaTriple> VsaKnowledgeGraph::query_relation(const std::string& subject,
                                                         const std::string& relation) const {
    const std::string s_low = to_lower_trim(subject);
    const std::string r_low = to_lower_trim(relation);
    std::vector<VsaTriple> out;
    if (s_low.empty()) return out;

    for (const auto& t : triples_) {
        const bool subj_match = (t.subject.find(s_low) != std::string::npos) ||
                                (s_low.find(t.subject) != std::string::npos);
        const bool rel_match  = r_low.empty() || (t.relation == r_low) ||
                                (t.relation.find(r_low) != std::string::npos);
        if (subj_match && rel_match) {
            out.push_back(t);
        }
    }
    return out;
}

VsaAnswer VsaKnowledgeGraph::multi_hop_reason(const std::string& topic, size_t max_hops) const {
    VsaAnswer res;
    const std::string q = to_lower_trim(topic);
    if (q.empty() || triples_.empty() || max_hops == 0) return res;

    // Hop 1: direct triples matching topic in subject
    for (const auto& t1 : triples_) {
        if (t1.subject.find(q) != std::string::npos || q.find(t1.subject) != std::string::npos) {
            res.chain.push_back(t1);
            if (max_hops >= 2) {
                // Hop 2: follow object tokens into another triple's subject
                for (const auto& t2 : triples_) {
                    if (&t1 == &t2) continue;
                    if (t2.subject.size() >= 3 &&
                        t1.object.find(t2.subject) != std::string::npos) {
                        res.chain.push_back(t2);
                        break;
                    }
                }
            }
            if (res.chain.size() >= 3) break;
        }
    }

    if (res.chain.empty()) return res;

    res.found = true;
    res.confidence = (res.chain.size() >= 2) ? 0.90f : 0.78f;
    std::string ans;
    for (size_t i = 0; i < res.chain.size(); ++i) {
        const auto& tr = res.chain[i];
        std::string rel_pretty = tr.relation;
        for (char& ch : rel_pretty) {
            if (ch == '_') ch = ' ';
        }
        if (i > 0) ans += " -> ";
        ans += tr.subject + " " + rel_pretty + " " + tr.object;
    }
    ans += ".";
    res.answer = std::move(ans);
    return res;
}

VsaAnswer VsaKnowledgeGraph::solve_analogy(const std::string& a,
                                           const std::string& b,
                                           const std::string& c,
                                           const HybridBscEncoder& encoder) const {
    VsaAnswer res;
    const std::string na = to_lower_trim(a);
    const std::string nb = to_lower_trim(b);
    const std::string nc = to_lower_trim(c);
    if (na.empty() || nb.empty() || nc.empty()) return res;

    // 1. Structural relational transfer: if (a, rel, b) exists, look for (c, rel, ?).
    for (const auto& t1 : triples_) {
        const bool match_a = (t1.subject.find(na) != std::string::npos);
        const bool match_b = (t1.object.find(nb) != std::string::npos);
        if (match_a && match_b) {
            for (const auto& t2 : triples_) {
                if (t2.relation == t1.relation && t2.subject.find(nc) != std::string::npos) {
                    res.found = true;
                    res.confidence = 0.95f;
                    res.chain = {t1, t2};
                    res.answer = nc + " relates to " + t2.object +
                                 " (same relation as " + na + " -> " + nb + ").";
                    return res;
                }
            }
        }
    }

    // 2. Algebraic BSC vector analogy: D_hat = B XOR A XOR C (clean-up in entity memory).
    if (entities_.empty()) return res;

    Hypervector2048 ha, hb, hc, rel_ab, query_d;
    encoder.encode_word_hv(na.c_str(), na.size(), ha);
    encoder.encode_word_hv(nb.c_str(), nb.size(), hb);
    encoder.encode_word_hv(nc.c_str(), nc.size(), hc);
    bind_xor(hb, ha, rel_ab);
    bind_xor(rel_ab, hc, query_d);

    float best_sim = -1.0f;
    size_t best_idx = 0;
    bool any = false;
    for (size_t i = 0; i < entities_.size(); ++i) {
        if (entities_[i] == na || entities_[i] == nb || entities_[i] == nc) continue;
        const float sim = hamming_to_similarity(hamming_distance(query_d, entity_hvs_[i]));
        if (!any || sim > best_sim) {
            best_sim = sim;
            best_idx = i;
            any = true;
        }
    }

    if (any && best_sim >= 0.05f) {
        res.found = true;
        res.confidence = best_sim;
        res.answer = "By VSA analogy, " + na + " : " + nb + " :: " + nc + " : " + entities_[best_idx] + ".";
    }
    return res;
}

/* ---------------- EpisodicContextHv ---------------- */

EpisodicContextHv::EpisodicContextHv() noexcept {
    rematerialize_hv(0xC097E711B5A02048ULL, tie_breaker_);
    reset();
}

void EpisodicContextHv::reset() noexcept {
    for (auto& slot : ring_) slot.zero();
    head_ = 0;
    count_ = 0;
    context_hv_.zero();
}

void EpisodicContextHv::update(const Hypervector2048& turn_hv) noexcept {
    ring_[head_] = turn_hv;
    head_ = (head_ + 1) % kWindowTurns;
    if (count_ < kWindowTurns) ++count_;

    MajorityAccumulator acc;
    // Newer turns receive higher recency weight (4, 3, 2, 1)
    for (size_t i = 0; i < count_; ++i) {
        const size_t idx = (head_ + kWindowTurns - 1 - i) % kWindowTurns;
        const int16_t w = static_cast<int16_t>(kWindowTurns - i);
        acc.add(ring_[idx], w);
    }
    acc.finalize(context_hv_, tie_breaker_);
}

void EpisodicContextHv::blend_with_query(const Hypervector2048& query_hv,
                                         Hypervector2048& out_hv,
                                         int16_t query_weight,
                                         int16_t ctx_weight) const noexcept {
    if (count_ == 0 || ctx_weight <= 0) {
        out_hv = query_hv;
        return;
    }
    MajorityAccumulator acc;
    acc.add(query_hv, query_weight);
    acc.add(context_hv_, ctx_weight);
    acc.finalize(out_hv, tie_breaker_);
}

/* ---------------- HdcBloomGate ---------------- */

HdcBloomGate::HdcBloomGate() noexcept {
    clear();
}

void HdcBloomGate::clear() noexcept {
    bits_.fill(0ULL);
}

void HdcBloomGate::insert_token(const char* tok, size_t len) noexcept {
    const uint64_t h1 = fnv1a_64(tok, len, 14695981039346656037ULL);
    const uint64_t h2 = fnv1a_64(tok, len, 0x9E3779B97F4A7C15ULL);
    const uint64_t h3 = (h1 ^ (h2 >> 17)) * 0xBF58476D1CE4E5B9ULL;
    const uint64_t hashes[3] = {h1, h2, h3};
    for (uint64_t h : hashes) {
        const size_t bit = static_cast<size_t>(h & (kNumBits - 1U));
        bits_[bit >> 6] |= (1ULL << (bit & 63U));
    }
}

bool HdcBloomGate::contains_token(const char* tok, size_t len) const noexcept {
    const uint64_t h1 = fnv1a_64(tok, len, 14695981039346656037ULL);
    const uint64_t h2 = fnv1a_64(tok, len, 0x9E3779B97F4A7C15ULL);
    const uint64_t h3 = (h1 ^ (h2 >> 17)) * 0xBF58476D1CE4E5B9ULL;
    const uint64_t hashes[3] = {h1, h2, h3};
    for (uint64_t h : hashes) {
        const size_t bit = static_cast<size_t>(h & (kNumBits - 1U));
        if ((bits_[bit >> 6] & (1ULL << (bit & 63U))) == 0ULL) return false;
    }
    return true;
}

void HdcBloomGate::add_text(const std::string& text) noexcept {
    char tok[48];
    size_t tlen = 0;
    auto flush = [&]() {
        if (tlen >= 3 && !is_bloom_stopword(tok, tlen)) {
            insert_token(tok, tlen);
        }
        tlen = 0;
    };
    for (char ch : text) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) || u >= 0x80U) {
            const char lc = (u < 0x80U) ? static_cast<char>(std::tolower(u)) : ch;
            if (tlen + 1 < sizeof(tok)) tok[tlen++] = lc;
        } else {
            flush();
        }
    }
    flush();
}

float HdcBloomGate::coverage_ratio(const std::string& query) const noexcept {
    char tok[48];
    size_t tlen = 0;
    size_t total = 0;
    size_t hits = 0;
    auto flush = [&]() {
        if (tlen >= 3 && !is_bloom_stopword(tok, tlen)) {
            ++total;
            if (contains_token(tok, tlen)) ++hits;
        }
        tlen = 0;
    };
    for (char ch : query) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) || u >= 0x80U) {
            const char lc = (u < 0x80U) ? static_cast<char>(std::tolower(u)) : ch;
            if (tlen + 1 < sizeof(tok)) tok[tlen++] = lc;
        } else {
            flush();
        }
    }
    flush();
    if (total == 0) return 1.0f;
    return static_cast<float>(hits) / static_cast<float>(total);
}

}  // namespace hdc
