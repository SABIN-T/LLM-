#pragma once

#include "hdc_cognitive.hpp"
#include "hdc_encoder.hpp"
#include "hdc_storage.hpp"
#include "hdc_types.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace hdc {

/// Hyperdimensional associative fact store for ESP32-S3 (PSRAM + LittleFS).
///
/// Layout: Structure-of-Arrays (SoA)
/// - Contiguous 16-byte aligned Hypervector2048 array in PSRAM (`vectors_`)
///   for cache-optimal Hamming scan (< 2 ms for 2,000 facts).
/// - Parallel metadata/text slots (`slots_`) + O(1) ID hash map (`id_to_slot_`).
/// - Crash-safe CRC32-framed binary WAL on LittleFS with automatic atomic compaction.
///
/// Required Public API:
/// - add_fact(id, text)
/// - delete_fact(id)
/// - query(text, k)
/// - list_facts()
class HdcMemoryStore {
public:
    explicit HdcMemoryStore(StoreConfig store_cfg = {}, EncoderConfig enc_cfg = {});
    ~HdcMemoryStore();

    HdcMemoryStore(const HdcMemoryStore&) = delete;
    HdcMemoryStore& operator=(const HdcMemoryStore&) = delete;

    /// Allocate PSRAM buffers and load any persisted facts from LittleFS WAL.
    bool init();

    /// Add a new fact or update an existing fact with the same `id`.
    /// Encodes `text` to a 2,048-bit BSC hypervector, updates PSRAM, and persists to WAL.
    bool add_fact(const std::string& id, const std::string& text);

    /// Delete a fact by `id`. Returns false if `id` does not exist.
    /// Removes from PSRAM (O(1) swap-remove) and persists a tombstone to WAL.
    bool delete_fact(const std::string& id);

    /// Hamming-distance similarity search returning up to `k` best-matching facts,
    /// sorted from lowest Hamming distance (highest similarity) to highest.
    std::vector<QueryResult> query(const std::string& text, size_t k) const;

    /// Student/textbook-aware retrieval: fetches top HDC candidates and reranks to prefer
    /// clear definitions & declarative explanations over homework questions or worked math.
    std::vector<QueryResult> query_smart(const std::string& text, size_t k) const;

    /// Context-aware smart retrieval blending an optional episodic context HV into Stage 1.
    std::vector<QueryResult> query_smart_with_context(const std::string& text,
                                                      size_t k,
                                                      const Hypervector2048* ctx_hv) const;

    /// Fast O(1) 4 KB Bloom-filter coverage ratio [0.0, 1.0] for Out-of-Knowledge gating.
    float query_coverage(const std::string& query) const noexcept {
        return bloom_.coverage_ratio(query);
    }

    /// Access the role-filler VSA Knowledge Graph built over stored facts.
    const VsaKnowledgeGraph& knowledge_graph() const noexcept { return kg_; }

    /// Return all active facts currently stored in memory.
    std::vector<FactInfo> list_facts() const;

    /// Look up a single fact by ID (convenience helper).
    std::optional<FactInfo> get_fact(const std::string& id) const;

    /// Force atomic WAL compaction (removes deleted/updated tombstones from flash).
    bool compact();

    /// Remove all facts from PSRAM and flash WAL.
    bool clear();

    /// Current PSRAM, flash WAL, and capacity metrics.
    MemoryStats stats() const;

    /// Access underlying encoder (e.g., for testing/inspection).
    const HybridBscEncoder& encoder() const noexcept { return encoder_; }

private:
    struct TextSlot {
        std::string id;
        std::string text;
    };

    void allocate_vector_pool();
    void free_vector_pool() noexcept;
    void maybe_auto_compact_locked();
    void lock() const;
    void unlock() const;

    StoreConfig config_;
    HybridBscEncoder encoder_;
    WalStorage storage_;
    VsaKnowledgeGraph kg_;
    HdcBloomGate bloom_;

    void rebuild_cognitive_indexes_locked();

    bool initialized_ = false;
    Hypervector2048* vectors_ = nullptr;      ///< PSRAM-allocated contiguous array [max_facts]
    std::vector<TextSlot> slots_;             ///< Parallel to vectors_[0 .. active_count - 1]
    std::unordered_map<std::string, size_t> id_to_slot_;
    size_t text_bytes_ = 0;
    size_t wal_total_records_ = 0;
    size_t wal_tombstones_ = 0;

    mutable void* mutex_handle_ = nullptr;    ///< FreeRTOS mutex on ESP-IDF, std::mutex on host
};

}  // namespace hdc
