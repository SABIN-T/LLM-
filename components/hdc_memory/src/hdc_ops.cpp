#include "hdc_ops.hpp"

#include <cstring>

namespace hdc {

namespace {

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint32_t popcnt32_swar(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(__i386__) || defined(__aarch64__)
    return static_cast<uint32_t>(__builtin_popcount(x));
#else
    // Xtensa LX7 (ESP32-S3) has no hardware POPCNT; branchless SWAR with 1-cycle MUL is faster
    // than calling libgcc's __popcountsi2 helper.
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    x = (x + (x >> 4)) & 0x0F0F0F0FU;
    return (x * 0x01010101U) >> 24;
#endif
#else
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    x = (x + (x >> 4)) & 0x0F0F0F0FU;
    return (x * 0x01010101U) >> 24;
#endif
}

// 1-bit full adder (Carry-Save Adder) over 32 parallel bit lanes.
inline void csa32(uint32_t& high, uint32_t& low, uint32_t a, uint32_t b, uint32_t c) noexcept {
    const uint32_t u = a ^ b;
    high = (a & b) | (u & c);
    low  = u ^ c;
}

}  // namespace

uint64_t fnv1a_64(const char* data, size_t len, uint64_t basis) noexcept {
    uint64_t h = basis;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void rematerialize_hv(uint64_t seed, Hypervector2048& out) noexcept {
    uint64_t state = seed;
    for (size_t i = 0; i < kDimWords32; i += 2) {
        const uint64_t r = splitmix64_next(state);
        out.words[i]     = static_cast<uint32_t>(r & 0xFFFFFFFFULL);
        out.words[i + 1] = static_cast<uint32_t>(r >> 32);
    }
}

void bind_xor(const Hypervector2048& a, const Hypervector2048& b, Hypervector2048& dst) noexcept {
    for (size_t i = 0; i < kDimWords32; ++i) {
        dst.words[i] = a.words[i] ^ b.words[i];
    }
}

void bind_xor_inplace(Hypervector2048& dst, const Hypervector2048& src) noexcept {
    for (size_t i = 0; i < kDimWords32; ++i) {
        dst.words[i] ^= src.words[i];
    }
}

void permute_rotl(const Hypervector2048& src, size_t shift_bits, Hypervector2048& dst) noexcept {
    const size_t s = shift_bits & (kDimBits - 1U);
    if (s == 0U) {
        if (&dst != &src) {
            dst = src;
        }
        return;
    }

    Hypervector2048 tmp;
    const Hypervector2048* in = &src;
    if (&dst == &src) {
        tmp = src;
        in = &tmp;
    }

    const size_t word_shift = s >> 5;
    const size_t bit_shift  = s & 31U;

    if (bit_shift == 0U) {
        for (size_t i = 0; i < kDimWords32; ++i) {
            dst.words[i] = in->words[(i - word_shift) & (kDimWords32 - 1U)];
        }
    } else {
        const size_t rshift = 32U - bit_shift;
        for (size_t i = 0; i < kDimWords32; ++i) {
            const uint32_t hi = in->words[(i - word_shift) & (kDimWords32 - 1U)];
            const uint32_t lo = in->words[(i - word_shift - 1U) & (kDimWords32 - 1U)];
            dst.words[i] = (hi << bit_shift) | (lo >> rshift);
        }
    }
}

void permute_rotr(const Hypervector2048& src, size_t shift_bits, Hypervector2048& dst) noexcept {
    const size_t s = shift_bits & (kDimBits - 1U);
    const size_t left_shift = (kDimBits - s) & (kDimBits - 1U);
    permute_rotl(src, left_shift, dst);
}

uint16_t hamming_distance(const Hypervector2048& a, const Hypervector2048& b) noexcept {
    // Harley-Seal 8-word CSA reduction: computes popcount(a XOR b) over 64 x uint32_t
    // with only 11 popcnt32 calls instead of 64 (~5.8x faster on Xtensa LX7).
    uint32_t ones = 0U, twos = 0U, fours = 0U;
    uint32_t total_eights = 0U;

    for (size_t i = 0; i < kDimWords32; i += 8) {
        uint32_t twos_a = 0U, twos_b = 0U;
        uint32_t fours_a = 0U, fours_b = 0U;
        uint32_t eights = 0U;

        const uint32_t w0 = a.words[i + 0] ^ b.words[i + 0];
        const uint32_t w1 = a.words[i + 1] ^ b.words[i + 1];
        const uint32_t w2 = a.words[i + 2] ^ b.words[i + 2];
        const uint32_t w3 = a.words[i + 3] ^ b.words[i + 3];
        const uint32_t w4 = a.words[i + 4] ^ b.words[i + 4];
        const uint32_t w5 = a.words[i + 5] ^ b.words[i + 5];
        const uint32_t w6 = a.words[i + 6] ^ b.words[i + 6];
        const uint32_t w7 = a.words[i + 7] ^ b.words[i + 7];

        csa32(twos_a, ones, ones, w0, w1);
        csa32(twos_b, ones, ones, w2, w3);
        csa32(fours_a, twos, twos, twos_a, twos_b);

        csa32(twos_a, ones, ones, w4, w5);
        csa32(twos_b, ones, ones, w6, w7);
        csa32(fours_b, twos, twos, twos_a, twos_b);

        csa32(eights, fours, fours, fours_a, fours_b);
        total_eights += popcnt32_swar(eights);
    }

    const uint32_t total =
        8U * total_eights +
        4U * popcnt32_swar(fours) +
        2U * popcnt32_swar(twos) +
        popcnt32_swar(ones);
    return static_cast<uint16_t>(total);
}

uint16_t popcount_hv(const Hypervector2048& hv) noexcept {
    Hypervector2048 zero_hv;
    zero_hv.zero();
    return hamming_distance(hv, zero_hv);
}

MajorityAccumulator::MajorityAccumulator() noexcept {
    reset();
}

void MajorityAccumulator::reset() noexcept {
    std::memset(counts_, 0, sizeof(counts_));
    total_weight_ = 0;
}

void MajorityAccumulator::add(const Hypervector2048& hv, int16_t weight) noexcept {
    if (weight == 0) {
        return;
    }
    const int16_t neg_weight = static_cast<int16_t>(-weight);
    for (size_t w = 0; w < kDimWords32; ++w) {
        uint32_t word = hv.words[w];
        int16_t* dst = &counts_[w << 5];
        for (size_t b = 0; b < 32; ++b) {
            dst[b] = static_cast<int16_t>(dst[b] + ((word & 1U) ? weight : neg_weight));
            word >>= 1;
        }
    }
    total_weight_ += (weight > 0 ? weight : -weight);
}

void MajorityAccumulator::finalize(Hypervector2048& out,
                                   const Hypervector2048& tie_breaker) const noexcept {
    for (size_t w = 0; w < kDimWords32; ++w) {
        uint32_t word = 0U;
        const int16_t* src = &counts_[w << 5];
        const uint32_t tie_word = tie_breaker.words[w];
        for (size_t b = 0; b < 32; ++b) {
            const int16_t c = src[b];
            uint32_t bit = 0U;
            if (c > 0) {
                bit = 1U;
            } else if (c == 0) {
                bit = (tie_word >> b) & 1U;
            }
            word |= (bit << b);
        }
        out.words[w] = word;
    }
}

}  // namespace hdc
