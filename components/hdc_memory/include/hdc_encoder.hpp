#pragma once

#include "hdc_ops.hpp"
#include "hdc_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace hdc {

/// Weights for the hybrid BSC compositional text encoder.
/// Combines unstructured lexical overlap (content words + stems) with
/// structured order/subword representations (word bigrams + char 3-grams)
/// per Kleyko et al. (ACM CSUR 2022 Sec. 2.2.3 & 3.3.4; Proc. IEEE 2022 Sec. IV-A6).
struct EncoderConfig {
    int16_t word_weight         = 5;  ///< Exact normalized content-word unigram
    int16_t stem_weight         = 2;  ///< Light suffix-stripped stem (if different from word)
    int16_t concept_weight      = 3;  ///< Student synonym/concept-cluster HV (0 = disabled)
    int16_t bigram_weight       = 3;  ///< Ordered adjacent content-word pair: w_i XOR rho^1(w_{i+1})
    int16_t char_trigram_weight = 1;  ///< Character 3-grams: rho^0(c0) XOR rho^1(c1) XOR rho^2(c2)
    bool    filter_stopwords    = true;
    uint64_t global_seed        = 0x5A3C9E1F7B2D4801ULL;
};

/// Hybrid 2,048-bit BSC text encoder.
/// - Compact ASCII character LUT (~16 KB) for fast character 3-gram binding.
/// - Zero-RAM rematerialization for open-vocabulary words.
/// - Deterministic tie-breaker HV for reproducible majority bundling.
/// Note: encode() uses a local stack or provided MajorityAccumulator (4 KB) so it is thread-safe.
class HybridBscEncoder {
public:
    explicit HybridBscEncoder(EncoderConfig config = {}) noexcept;

    /// Encode arbitrary UTF-8/ASCII text into a 2,048-bit binary hypervector.
    void encode(const char* text, size_t len, Hypervector2048& out) const noexcept;

    void encode(const std::string& text, Hypervector2048& out) const noexcept {
        encode(text.data(), text.size(), out);
    }

    const EncoderConfig& config() const noexcept { return config_; }

    /// Expose deterministic word HV rematerialization (useful for unit tests & diagnostics).
    void encode_word_hv(const char* word, size_t len, Hypervector2048& out) const noexcept;

    /// Expose deterministic character 3-gram HV: rho^0(c0) XOR rho^1(c1) XOR rho^2(c2).
    void encode_char_trigram_hv(uint8_t c0, uint8_t c1, uint8_t c2, Hypervector2048& out) const noexcept;

private:
    static constexpr size_t kCharLutSize = 40;  // 'a'-'z' (26), '0'-'9' (10), '^', '$', '_', '?'
    static uint8_t char_to_bucket(char c) noexcept;
    static bool is_stopword(const char* word, size_t len) noexcept;
    static size_t light_stem(const char* word, size_t len, char* stem_buf, size_t buf_cap) noexcept;
    static const char* lookup_concept(const char* word, size_t len) noexcept;

    EncoderConfig config_;
    Hypervector2048 char_lut_[kCharLutSize];  // 40 * 256 B = 10 KB
    Hypervector2048 tie_breaker_;             // Fixed random HV for deterministic BSC majority ties
    Hypervector2048 empty_hv_;                // Deterministic fallback HV for empty inputs
};

}  // namespace hdc
