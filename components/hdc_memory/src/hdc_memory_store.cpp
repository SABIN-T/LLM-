#include "hdc_memory_store.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(ESP_PLATFORM)
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#else
#include <mutex>
#endif

namespace hdc {

HdcMemoryStore::HdcMemoryStore(StoreConfig store_cfg, EncoderConfig enc_cfg)
    : config_(std::move(store_cfg)), encoder_(enc_cfg) {
    storage_.configure(config_.wal_path, config_.fsync_on_write, config_.encrypt_wal);
#if defined(ESP_PLATFORM)
    mutex_handle_ = static_cast<void*>(xSemaphoreCreateMutex());
#else
    mutex_handle_ = static_cast<void*>(new std::mutex());
#endif
}

HdcMemoryStore::~HdcMemoryStore() {
    free_vector_pool();
    if (mutex_handle_) {
#if defined(ESP_PLATFORM)
        vSemaphoreDelete(static_cast<SemaphoreHandle_t>(mutex_handle_));
#else
        delete static_cast<std::mutex*>(mutex_handle_);
#endif
        mutex_handle_ = nullptr;
    }
}

void HdcMemoryStore::lock() const {
    if (!mutex_handle_) return;
#if defined(ESP_PLATFORM)
    xSemaphoreTake(static_cast<SemaphoreHandle_t>(mutex_handle_), portMAX_DELAY);
#else
    static_cast<std::mutex*>(mutex_handle_)->lock();
#endif
}

void HdcMemoryStore::unlock() const {
    if (!mutex_handle_) return;
#if defined(ESP_PLATFORM)
    xSemaphoreGive(static_cast<SemaphoreHandle_t>(mutex_handle_));
#else
    static_cast<std::mutex*>(mutex_handle_)->unlock();
#endif
}

void HdcMemoryStore::allocate_vector_pool() {
    free_vector_pool();
    const size_t bytes = config_.max_facts * sizeof(Hypervector2048);
    if (bytes == 0) {
        return;
    }
#if defined(ESP_PLATFORM)
    // Prefer Octal PSRAM (16-byte aligned for PIE SIMD), fall back to default heap if PSRAM unavailable.
    vectors_ = static_cast<Hypervector2048*>(
        heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!vectors_) {
        vectors_ = static_cast<Hypervector2048*>(
            heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT));
    }
#elif defined(_WIN32)
    vectors_ = static_cast<Hypervector2048*>(_aligned_malloc(bytes, 16));
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 16, bytes) == 0) {
        vectors_ = static_cast<Hypervector2048*>(ptr);
    }
#endif
    if (vectors_) {
        std::memset(vectors_, 0, bytes);
    }
}

void HdcMemoryStore::free_vector_pool() noexcept {
    if (!vectors_) {
        return;
    }
#if defined(ESP_PLATFORM)
    heap_caps_free(vectors_);
#elif defined(_WIN32)
    _aligned_free(vectors_);
#else
    std::free(vectors_);
#endif
    vectors_ = nullptr;
}

bool HdcMemoryStore::init() {
    lock();
    allocate_vector_pool();
    if (!vectors_ && config_.max_facts > 0) {
        unlock();
        return false;
    }

    slots_.clear();
    slots_.reserve(config_.max_facts);
    id_to_slot_.clear();
    text_bytes_ = 0;
    wal_total_records_ = 0;
    wal_tombstones_ = 0;

    size_t valid_records = 0;
    const bool ok = storage_.replay(
        [this](const WalReplayRecord& rec) {
            if (rec.is_delete) {
                auto it = id_to_slot_.find(rec.id);
                if (it != id_to_slot_.end()) {
                    const size_t idx = it->second;
                    const size_t last = slots_.size() - 1;
                    text_bytes_ -= (slots_[idx].id.size() + slots_[idx].text.size());
                    if (idx != last) {
                        vectors_[idx] = vectors_[last];
                        slots_[idx]   = std::move(slots_[last]);
                        id_to_slot_[slots_[idx].id] = idx;
                    }
                    slots_.pop_back();
                    id_to_slot_.erase(it);
                }
            } else {
                auto it = id_to_slot_.find(rec.id);
                if (it != id_to_slot_.end()) {
                    const size_t idx = it->second;
                    text_bytes_ -= slots_[idx].text.size();
                    slots_[idx].text = rec.text;
                    text_bytes_ += slots_[idx].text.size();
                    vectors_[idx] = rec.hv;
                } else if (slots_.size() < config_.max_facts) {
                    const size_t idx = slots_.size();
                    vectors_[idx] = rec.hv;
                    slots_.push_back(TextSlot{rec.id, rec.text});
                    id_to_slot_[rec.id] = idx;
                    text_bytes_ += rec.id.size() + rec.text.size();
                }
            }
        },
        &valid_records,
        nullptr);

    wal_total_records_ = valid_records;
    wal_tombstones_ = (valid_records > slots_.size()) ? (valid_records - slots_.size()) : 0;
    initialized_ = ok;
    if (ok) {
        rebuild_cognitive_indexes_locked();
    }
    unlock();
    return ok;
}

void HdcMemoryStore::rebuild_cognitive_indexes_locked() {
    kg_.clear();
    bloom_.clear();
    for (const auto& s : slots_) {
        bloom_.add_text(s.text);
        kg_.extract_and_add(s.id, s.text, encoder_);
    }
}

bool HdcMemoryStore::add_fact(const std::string& id, const std::string& text) {
    if (id.empty() || id.size() > config_.max_id_bytes || text.size() > config_.max_text_bytes) {
        return false;
    }

    // Encode outside the lock (encoder_ is immutable & thread-safe) so queries aren't blocked.
    Hypervector2048 hv;
    encoder_.encode(text, hv);

    lock();
    if (!initialized_) {
        unlock();
        return false;
    }

    auto it = id_to_slot_.find(id);
    const bool is_update = (it != id_to_slot_.end());
    if (!is_update && slots_.size() >= config_.max_facts) {
        unlock();
        return false;
    }

    // WAL-first durability: persist before mutating RAM state.
    if (!storage_.append_add(id, text, hv)) {
        unlock();
        return false;
    }

    if (is_update) {
        const size_t idx = it->second;
        text_bytes_ -= slots_[idx].text.size();
        slots_[idx].text = text;
        text_bytes_ += text.size();
        vectors_[idx] = hv;
        ++wal_total_records_;
        ++wal_tombstones_;
        rebuild_cognitive_indexes_locked();
    } else {
        const size_t idx = slots_.size();
        vectors_[idx] = hv;
        slots_.push_back(TextSlot{id, text});
        id_to_slot_[id] = idx;
        text_bytes_ += id.size() + text.size();
        ++wal_total_records_;
        bloom_.add_text(text);
        kg_.extract_and_add(id, text, encoder_);
    }

    maybe_auto_compact_locked();
    unlock();
    return true;
}

bool HdcMemoryStore::delete_fact(const std::string& id) {
    if (id.empty()) {
        return false;
    }

    lock();
    if (!initialized_) {
        unlock();
        return false;
    }

    auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        unlock();
        return false;
    }

    if (!storage_.append_delete(id)) {
        unlock();
        return false;
    }

    const size_t idx  = it->second;
    const size_t last = slots_.size() - 1;
    text_bytes_ -= (slots_[idx].id.size() + slots_[idx].text.size());

    if (idx != last) {
        vectors_[idx] = vectors_[last];
        slots_[idx]   = std::move(slots_[last]);
        id_to_slot_[slots_[idx].id] = idx;
    }
    slots_.pop_back();
    id_to_slot_.erase(it);

    ++wal_total_records_;
    wal_tombstones_ += 2;  // Both the deleted ADD and this DELETE record are now dead.

    rebuild_cognitive_indexes_locked();
    maybe_auto_compact_locked();
    unlock();
    return true;
}

std::vector<QueryResult> HdcMemoryStore::query(const std::string& text, size_t k) const {
    std::vector<QueryResult> results;
    if (k == 0) {
        return results;
    }

    Hypervector2048 q_hv;
    encoder_.encode(text, q_hv);

    lock();
    const size_t n = slots_.size();
    if (!initialized_ || n == 0) {
        unlock();
        return results;
    }

    const size_t top_k = (k < n) ? k : n;

    struct Candidate {
        size_t slot_idx;
        uint16_t dist;
    };
    std::vector<Candidate> best;
    best.reserve(top_k + 1);

    // Hot scan loop touches ONLY the contiguous PSRAM `vectors_` array (SoA layout).
    for (size_t i = 0; i < n; ++i) {
        const uint16_t d = hamming_distance(q_hv, vectors_[i]);
        if (best.size() < top_k || d < best.back().dist) {
            Candidate cand{i, d};
            auto pos = std::lower_bound(
                best.begin(), best.end(), cand,
                [](const Candidate& lhs, const Candidate& rhs) {
                    return lhs.dist < rhs.dist;
                });
            best.insert(pos, cand);
            if (best.size() > top_k) {
                best.pop_back();
            }
        }
    }

    // Materialize ID + text strings only for the winning top-k slots.
    results.reserve(best.size());
    for (const auto& c : best) {
        QueryResult qr;
        qr.id                  = slots_[c.slot_idx].id;
        qr.text                = slots_[c.slot_idx].text;
        qr.hamming_distance    = c.dist;
        qr.normalized_distance = normalized_hamming(c.dist);
        qr.similarity          = hamming_to_similarity(c.dist);
        results.push_back(std::move(qr));
    }

    unlock();
    return results;
}

std::vector<QueryResult> HdcMemoryStore::query_smart(const std::string& text, size_t k) const {
    return query_smart_with_context(text, k, nullptr);
}

std::vector<QueryResult> HdcMemoryStore::query_smart_with_context(
    const std::string& text, size_t k, const Hypervector2048* ctx_hv) const {
    if (k == 0) return {};
    // Stage 1: Fast 2,048-bit BSC Hamming retrieval (< 2 ms for 2,000 facts in PSRAM)
    // When an episodic context HV is supplied, blend query (3x) + context (1x).
    const size_t pool_k = (k * 6 < 20) ? 20 : (k * 6);
    std::vector<QueryResult> candidates;
    if (ctx_hv) {
        Hypervector2048 q_hv, blended_hv;
        encoder_.encode(text, q_hv);
        MajorityAccumulator acc;
        acc.add(q_hv, 3);
        acc.add(*ctx_hv, 1);
        acc.finalize(blended_hv, q_hv);

        lock();
        const size_t n = slots_.size();
        if (!initialized_ || n == 0) {
            unlock();
            return {};
        }
        const size_t top_k = (pool_k < n) ? pool_k : n;
        struct Cand { size_t idx; uint16_t dist; };
        std::vector<Cand> best;
        best.reserve(top_k + 1);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t d = hamming_distance(blended_hv, vectors_[i]);
            if (best.size() < top_k || d < best.back().dist) {
                Cand c{i, d};
                auto pos = std::lower_bound(best.begin(), best.end(), c,
                    [](const Cand& a, const Cand& b) { return a.dist < b.dist; });
                best.insert(pos, c);
                if (best.size() > top_k) best.pop_back();
            }
        }
        candidates.reserve(best.size());
        for (const auto& c : best) {
            QueryResult qr;
            qr.id                  = slots_[c.idx].id;
            qr.text                = slots_[c.idx].text;
            qr.hamming_distance    = c.dist;
            qr.normalized_distance = normalized_hamming(c.dist);
            qr.similarity          = hamming_to_similarity(c.dist);
            candidates.push_back(std::move(qr));
        }
        unlock();
    } else {
        candidates = query(text, pool_k);
    }
    if (candidates.size() <= 1) return candidates;

    auto to_lower_str = [](const std::string& s) {
        std::string out = s;
        for (char& c : out) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
        }
        return out;
    };

    auto simple_stem = [](std::string w) {
        if (w.size() > 6 && w.compare(w.size() - 4, 4, "tion") == 0) return w.substr(0, w.size() - 3);
        if (w.size() > 5 && w.compare(w.size() - 3, 3, "ing") == 0)  return w.substr(0, w.size() - 3);
        if (w.size() > 5 && w.compare(w.size() - 3, 3, "ies") == 0)  return w.substr(0, w.size() - 3) + "y";
        if (w.size() > 4 && w.compare(w.size() - 2, 2, "ed") == 0)   return w.substr(0, w.size() - 2);
        if (w.size() > 4 && w.compare(w.size() - 2, 2, "es") == 0)   return w.substr(0, w.size() - 2);
        if (w.size() > 3 && w.back() == 's' && w[w.size() - 2] != 's') return w.substr(0, w.size() - 1);
        return w;
    };

    auto tokenize = [&](const std::string& s, bool drop_meta) {
        std::vector<std::string> toks;
        std::string cur;
        static constexpr const char* kSkip[] = {
            "the","and","for","with","that","this","from","what","which","who","how","why",
            "when","where","are","was","were","have","has","had","can","will","does","did",
            "about","into","your","you","they","them","their","its","not","but","all","any"
        };
        static constexpr const char* kMeta[] = {
            "define","explain","describe","meaning","tell","give","show","example","examples"
        };
        auto flush = [&]() {
            if (cur.size() >= 3) {
                bool skip = false;
                for (const char* sw : kSkip) {
                    if (cur == sw) { skip = true; break; }
                }
                if (!skip && drop_meta) {
                    for (const char* mw : kMeta) {
                        if (cur == mw) { skip = true; break; }
                    }
                }
                if (!skip) toks.push_back(simple_stem(cur));
            }
            cur.clear();
        };
        for (char ch : s) {
            if (std::isalnum(static_cast<unsigned char>(ch))) {
                cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            } else {
                flush();
            }
        }
        flush();
        return toks;
    };

    // Stage 2: Lightweight BM25 + Multi-Term Word-Connection + Student Intent Reranker (~4 KB transient)
    const std::string q_low = to_lower_str(text);
    const std::vector<std::string> q_toks = tokenize(q_low, true);

    const bool is_def_q = (q_low.find("what is") != std::string::npos) ||
                          (q_low.find("define") != std::string::npos) ||
                          (q_low.find("explain") != std::string::npos) ||
                          (q_low.size() <= 24);
    const bool is_why_q = (q_low.find("why") != std::string::npos) ||
                          (q_low.find("reason") != std::string::npos);
    const bool is_how_q = (q_low.find("how ") != std::string::npos);
    const bool is_ex_q  = (q_low.find("example") != std::string::npos) ||
                          (q_low.find("uses") != std::string::npos);

    const size_t N = candidates.size();
    std::vector<std::vector<std::string>> doc_toks(N);
    double total_dl = 0.0;
    for (size_t i = 0; i < N; ++i) {
        doc_toks[i] = tokenize(candidates[i].text, false);
        total_dl += static_cast<double>(doc_toks[i].size());
    }
    const double avgdl = (total_dl > 1.0) ? (total_dl / static_cast<double>(N)) : 12.0;

    std::vector<std::string> uniq_q;
    for (const auto& qt : q_toks) {
        if (std::find(uniq_q.begin(), uniq_q.end(), qt) == uniq_q.end()) {
            uniq_q.push_back(qt);
        }
    }
    std::vector<float> q_idf(uniq_q.size(), 1.0f);
    for (size_t qi = 0; qi < uniq_q.size(); ++qi) {
        size_t df = 0;
        for (size_t i = 0; i < N; ++i) {
            if (std::find(doc_toks[i].begin(), doc_toks[i].end(), uniq_q[qi]) != doc_toks[i].end()) {
                ++df;
            }
        }
        q_idf[qi] = static_cast<float>(std::log(1.0 + (static_cast<double>(N - df) + 0.5) /
                                                      (static_cast<double>(df) + 0.5)));
    }

    struct Scored {
        QueryResult qr;
        float score;
    };
    std::vector<Scored> ranked;
    ranked.reserve(N);

    constexpr float k1 = 1.2f;
    constexpr float b  = 0.75f;

    for (size_t i = 0; i < N; ++i) {
        auto& c = candidates[i];
        const std::string t_low = to_lower_str(c.text);

        float bm25 = 0.0f;
        size_t distinct_hits = 0;
        const float dl = static_cast<float>(doc_toks[i].size());
        for (size_t qi = 0; qi < uniq_q.size(); ++qi) {
            size_t tf = 0;
            for (const auto& dt : doc_toks[i]) {
                if (dt == uniq_q[qi]) ++tf;
            }
            if (tf > 0) {
                ++distinct_hits;
                const float f_tf = static_cast<float>(tf);
                const float denom = f_tf + k1 * (1.0f - b + b * (dl / static_cast<float>(avgdl)));
                bm25 += q_idf[qi] * ((f_tf * (k1 + 1.0f)) / (denom > 0.01f ? denom : 0.01f));
            }
        }
        const float bm25_norm = (uniq_q.empty()) ? 0.0f : (bm25 / (static_cast<float>(uniq_q.size()) * 2.5f));
        const float co_occur_bonus = (uniq_q.size() >= 2 && distinct_hits >= 2) ? 0.30f : 0.0f;

        float sc = c.similarity + 0.55f * bm25_norm + co_occur_bonus;

        if (!c.text.empty() && c.text.back() == '?') sc -= 0.35f;
        size_t eq_count = 0;
        for (char ch : c.text) {
            if (ch == '=') ++eq_count;
        }
        if (is_def_q && eq_count >= 2) sc -= 0.30f;
        if (c.id.rfind("agent_data_", 0) == 0 || c.id.rfind("syllabus_", 0) == 0 ||
            c.id.rfind("ai_note_", 0) == 0 || c.id == "book_metadata") {
            sc -= 0.45f;
        }
        if (t_low.find("activity ") != std::string::npos ||
            t_low.find("plan an activity") != std::string::npos ||
            t_low.find("design an experiment") != std::string::npos ||
            t_low.find("tabulate") != std::string::npos ||
            t_low.find("fill in the blanks") != std::string::npos ||
            t_low.find("present in class") != std::string::npos ||
            t_low.find("present them in the class") != std::string::npos ||
            t_low.find("prepare a note") != std::string::npos ||
            t_low.find("working models") != std::string::npos ||
            t_low.find("science diary") != std::string::npos ||
            t_low.find("let us assess") != std::string::npos ||
            t_low.find("extended activities") != std::string::npos) {
            sc -= 0.35f;
        }

        if (is_def_q &&
            (t_low.find("is defined as") != std::string::npos ||
             t_low.find("is called") != std::string::npos ||
             t_low.find("is known as") != std::string::npos ||
             t_low.find("refers to") != std::string::npos ||
             t_low.find("is the ") != std::string::npos ||
             t_low.find("is a ") != std::string::npos)) {
            sc += 0.18f;
        }
        if (is_why_q &&
            (t_low.find("because") != std::string::npos ||
             t_low.find("due to") != std::string::npos ||
             t_low.find("causes") != std::string::npos)) {
            sc += 0.20f;
        }
        if (is_how_q &&
            (t_low.find("process") != std::string::npos ||
             t_low.find("through") != std::string::npos ||
             t_low.find("measured") != std::string::npos)) {
            sc += 0.16f;
        }
        if (is_ex_q &&
            (t_low.find("for example") != std::string::npos ||
             t_low.find("such as") != std::string::npos ||
             t_low.find("used in") != std::string::npos)) {
            sc += 0.22f;
        }

        ranked.push_back(Scored{std::move(c), sc});
    }

    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const Scored& a, const Scored& b) { return a.score > b.score; });

    std::vector<QueryResult> out;
    out.reserve(k);
    for (size_t i = 0; i < ranked.size() && i < k; ++i) {
        out.push_back(std::move(ranked[i].qr));
    }
    return out;
}

std::vector<FactInfo> HdcMemoryStore::list_facts() const {
    std::vector<FactInfo> out;
    lock();
    out.reserve(slots_.size());
    for (const auto& s : slots_) {
        out.push_back(FactInfo{s.id, s.text});
    }
    unlock();
    return out;
}

std::optional<FactInfo> HdcMemoryStore::get_fact(const std::string& id) const {
    lock();
    auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        unlock();
        return std::nullopt;
    }
    FactInfo info{slots_[it->second].id, slots_[it->second].text};
    unlock();
    return info;
}

void HdcMemoryStore::maybe_auto_compact_locked() {
    if (!storage_.is_enabled()) {
        return;
    }
    if (wal_tombstones_ < config_.auto_compact_min_dead || wal_total_records_ == 0) {
        return;
    }
    const float dead_ratio =
        static_cast<float>(wal_tombstones_) / static_cast<float>(wal_total_records_);
    if (dead_ratio < config_.auto_compact_dead_ratio) {
        return;
    }

    std::vector<WalStorage::ActiveFactView> views;
    views.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        views.push_back(WalStorage::ActiveFactView{&slots_[i].id, &slots_[i].text, &vectors_[i]});
    }
    if (storage_.compact(views)) {
        wal_total_records_ = slots_.size();
        wal_tombstones_ = 0;
    }
}

bool HdcMemoryStore::compact() {
    lock();
    if (!initialized_) {
        unlock();
        return false;
    }
    std::vector<WalStorage::ActiveFactView> views;
    views.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        views.push_back(WalStorage::ActiveFactView{&slots_[i].id, &slots_[i].text, &vectors_[i]});
    }
    const bool ok = storage_.compact(views);
    if (ok) {
        wal_total_records_ = slots_.size();
        wal_tombstones_ = 0;
        rebuild_cognitive_indexes_locked();
    }
    unlock();
    return ok;
}

bool HdcMemoryStore::clear() {
    lock();
    if (!initialized_) {
        unlock();
        return false;
    }
    const bool ok = storage_.remove_file();
    slots_.clear();
    id_to_slot_.clear();
    text_bytes_ = 0;
    wal_total_records_ = 0;
    wal_tombstones_ = 0;
    kg_.clear();
    bloom_.clear();
    unlock();
    return ok;
}

MemoryStats HdcMemoryStore::stats() const {
    MemoryStats st;
    lock();
    st.active_facts    = slots_.size();
    st.capacity_facts  = config_.max_facts;
    st.vector_bytes    = config_.max_facts * sizeof(Hypervector2048);
    st.text_bytes      = text_bytes_;
    // Estimate: vector pool + text bytes + slot vector structs + hash map buckets (~64 B/entry)
    st.total_ram_bytes = st.vector_bytes + st.text_bytes +
                         slots_.capacity() * sizeof(TextSlot) +
                         id_to_slot_.size() * 64U + sizeof(HybridBscEncoder) +
                         HdcBloomGate::ram_bytes() +
                         kg_.triple_count() * sizeof(VsaTriple);
    st.wal_file_bytes  = storage_.file_size_bytes();
    st.wal_tombstones  = wal_tombstones_;
    unlock();
    return st;
}

}  // namespace hdc
