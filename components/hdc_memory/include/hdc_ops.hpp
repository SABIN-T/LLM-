#pragma once

#include "hdc_types.hpp"

#include <cstddef>
#include <cstdint>

namespace hdc {

/// Deterministically rematerialize a balanced (~50% ones) 2,048-bit seed hypervector
/// from a 64-bit seed using SplitMix64 (Kleyko et al., Proc. IEEE 2022 Sec. V-B1:
/// item memory rematerialization eliminates codebook RAM overhead).
void rematerialize_hv(uint64_t seed, Hypervector2048& out) noexcept;

/// 64-bit FNV-1a hash helper for deterministic symbol/word seeding.
uint64_t fnv1a_64(const char* data, size_t len, uint64_t basis = 14695981039346656037ULL) noexcept;

/// BSC Binding: dst = a XOR b (self-inverse, similarity-preserving per PDF 2 Sec. 2.3.6).
void bind_xor(const Hypervector2048& a, const Hypervector2048& b, Hypervector2048& dst) noexcept;

/// In-place BSC Binding: dst ^= src.
void bind_xor_inplace(Hypervector2048& dst, const Hypervector2048& src) noexcept;

/// Cyclic left bit-rotation across the full 2,048-bit hypervector: dst = rho^{shift}(src).
/// Used for ordered sequence & n-gram encoding (PDF 1 Sec. IV-A5 & IV-A6).
void permute_rotl(const Hypervector2048& src, size_t shift_bits, Hypervector2048& dst) noexcept;

/// Cyclic right bit-rotation (exact inverse of permute_rotl): dst = rho^{-shift}(src).
void permute_rotr(const Hypervector2048& src, size_t shift_bits, Hypervector2048& dst) noexcept;

/// Exact Hamming distance |a XOR b| in [0, 2048].
/// Uses Harley-Seal CSA + SWAR popcount (fast & portable across Xtensa LX7 and host CPUs).
uint16_t hamming_distance(const Hypervector2048& a, const Hypervector2048& b) noexcept;

/// Popcount (number of 1-bits) of a single hypervector in [0, 2048].
uint16_t popcount_hv(const Hypervector2048& hv) noexcept;

/// Normalized Hamming distance in [0.0, 1.0].
inline float normalized_hamming(uint16_t dist) noexcept {
    return static_cast<float>(dist) * (1.0f / static_cast<float>(kDimBits));
}

/// Bipolar cosine similarity equivalent from PDF 2 Eq. (4):
/// sim_cos = 1 - 2 * dist_Ham(a, b), in [-1.0, +1.0].
/// Random quasi-orthogonal vectors cluster tightly around 0.0.
inline float hamming_to_similarity(uint16_t dist) noexcept {
    return 1.0f - (2.0f * normalized_hamming(dist));
}

/// Reusable integer accumulator for BSC majority-rule superposition (bundling).
/// Supports integer weights (multiset / feature weighting per PDF 1 Sec. IV-A3)
/// and deterministic tie-breaking (PDF 2 Sec. 2.3.6).
class MajorityAccumulator {
public:
    MajorityAccumulator() noexcept;

    void reset() noexcept;

    /// Add `hv` with signed/positive integer weight (+weight for bit=1, -weight for bit=0).
    void add(const Hypervector2048& hv, int16_t weight = 1) noexcept;

    /// Threshold accumulated counts to a dense binary Hypervector2048.
    /// Exact zero ties are broken deterministically using `tie_breaker`.
    void finalize(Hypervector2048& out, const Hypervector2048& tie_breaker) const noexcept;

    int32_t total_weight() const noexcept { return total_weight_; }

private:
    alignas(16) int16_t counts_[kDimBits];
    int32_t total_weight_ = 0;
};

}  // namespace hdc
