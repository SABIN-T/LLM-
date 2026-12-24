#pragma once

#include "hdc_encoder.hpp"
#include "hdc_ops.hpp"
#include "hdc_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hdc {

/// Structured relational triple extracted from textbook/study facts.
/// Grounded in Kleyko et al. (Proc. IEEE 2022 & ACM CSUR 2022 Pt I/II):
/// role-filler superposition binding `subj XOR rho^1(rel) XOR rho^2(obj)`.
struct VsaTriple {
    std::string subject;
    std::string relation;
    std::string object;
    std::string source_id;
};

/// Result from a VSA knowledge-graph query or analogy.
struct VsaAnswer {
    bool found = false;
    std::string answer;
    std::vector<VsaTriple> chain;
    float confidence = 0.0f;
};

/// Role-Filler VSA Knowledge Graph in 2,048-bit BSC superposition.
/// - Bounded table (`kMaxTriples = 256`) keeps PSRAM/RAM footprint compact (< 32 KB).
/// - Maintains a bundled 2,048-bit graph hypervector `G` for algebraic checks.
/// - Supports direct relation lookup, 2-hop causal/definitional reasoning, and
///   analogical retrieval (`B XOR A XOR C` clean-up over known entities).
class VsaKnowledgeGraph {
public:
    static constexpr size_t kMaxTriples = 256;
    static constexpr size_t kMaxEntities = 256;

    VsaKnowledgeGraph() noexcept;

    /// Extract triples from `text` via lightweight English patterns and index them.
    /// Returns the number of new triples added.
    size_t extract_and_add(const std::string& fact_id,
                           const std::string& text,
                           const HybridBscEncoder& encoder);

    /// Remove all triples and reset the graph hypervector.
    void clear() noexcept;

    /// Query matching triples for `(subject, relation)`.
    std::vector<VsaTriple> query_relation(const std::string& subject,
                                          const std::string& relation = "") const;

    /// Multi-hop reasoning chain starting from `topic` (up to `max_hops`).
    VsaAnswer multi_hop_reason(const std::string& topic, size_t max_hops = 2) const;

    /// Solve VSA analogy "A is to B as C is to ?" using `B XOR A XOR C` clean-up
    /// over known entity hypervectors and triple graph topology.
    VsaAnswer solve_analogy(const std::string& a,
                            const std::string& b,
                            const std::string& c,
                            const HybridBscEncoder& encoder) const;

    size_t triple_count() const noexcept { return triples_.size(); }
    size_t entity_count() const noexcept { return entities_.size(); }
    const Hypervector2048& graph_vector() const noexcept { return graph_hv_; }
    const std::vector<VsaTriple>& triples() const noexcept { return triples_; }

private:
    void register_entity(const std::string& entity, const HybridBscEncoder& encoder);
    void rebuild_graph_hv();

    std::vector<VsaTriple> triples_;
    std::vector<std::string> entities_;
    std::vector<Hypervector2048> entity_hvs_;
    MajorityAccumulator acc_;
    Hypervector2048 graph_hv_;
    Hypervector2048 tie_breaker_;
};

/// Rolling episodic working-memory hypervector across the last 4 dialogue turns.
/// Blended with incoming query hypervectors for seamless follow-up disambiguation
/// without inflating TinyLLM prompt tokens.
class EpisodicContextHv {
public:
    static constexpr size_t kWindowTurns = 4;

    EpisodicContextHv() noexcept;

    /// Push a new turn hypervector into the rolling 4-turn window.
    void update(const Hypervector2048& turn_hv) noexcept;

    /// Blend `query_hv` (higher weight) with the current episodic context HV.
    void blend_with_query(const Hypervector2048& query_hv,
                          Hypervector2048& out_hv,
                          int16_t query_weight = 3,
                          int16_t ctx_weight = 1) const noexcept;

    void reset() noexcept;
    bool has_context() const noexcept { return count_ > 0; }
    size_t turn_count() const noexcept { return count_; }
    const Hypervector2048& vector() const noexcept { return context_hv_; }

private:
    std::array<Hypervector2048, kWindowTurns> ring_;
    size_t head_ = 0;
    size_t count_ = 0;
    Hypervector2048 context_hv_;
    Hypervector2048 tie_breaker_;
};

/// 4 KB (32,768-bit) 3-hash Bloom Filter Out-of-Knowledge (OOK) Gate.
/// Rejects queries whose content words never appeared in stored facts in O(1),
/// preventing hallucinations from weak spurious cosine/Hamming matches.
class HdcBloomGate {
public:
    static constexpr size_t kNumBits  = 32768;          // 4 KB
    static constexpr size_t kNumWords = kNumBits / 64;  // 512 x uint64_t

    HdcBloomGate() noexcept;

    void clear() noexcept;
    void add_text(const std::string& text) noexcept;

    /// Returns fraction [0.0, 1.0] of query content words present in the filter.
    /// Returns 1.0f if no content words >= 3 chars exist in `query`.
    float coverage_ratio(const std::string& query) const noexcept;

    /// Estimated RAM bytes (fixed 4 KB).
    static constexpr size_t ram_bytes() noexcept { return kNumWords * sizeof(uint64_t); }

private:
    void insert_token(const char* tok, size_t len) noexcept;
    bool contains_token(const char* tok, size_t len) const noexcept;

    std::array<uint64_t, kNumWords> bits_;
};

}  // namespace hdc
