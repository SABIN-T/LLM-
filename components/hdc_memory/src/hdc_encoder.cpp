#include "hdc_encoder.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace hdc {

namespace {

// Sorted ASCII English stop-word table (question words + common function words).
// Kept compact in flash .rodata and searched via binary search.
constexpr const char* kStopWords[] = {
    "a",      "about",  "am",     "an",     "and",    "any",    "are",    "as",
    "at",     "be",     "been",   "being",  "but",    "by",     "can",    "could",
    "did",    "do",     "does",   "for",    "from",   "had",    "has",    "have",
    "he",     "her",    "here",   "him",    "his",    "how",    "i",      "if",
    "in",     "into",   "is",     "it",     "its",    "just",   "me",     "my",
    "no",     "not",    "of",     "on",     "or",     "our",    "out",    "please",
    "she",    "should", "so",     "some",   "tell",   "than",   "that",   "the",
    "their",  "them",   "then",   "there",  "these",  "they",   "this",   "to",
    "up",     "us",     "was",    "we",     "were",   "what",   "when",   "where",
    "which",  "who",    "whom",   "whose",  "why",    "will",   "with",   "would",
    "you",    "your"
};
constexpr size_t kStopWordCount = sizeof(kStopWords) / sizeof(kStopWords[0]);

inline char to_lower_ascii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

inline bool is_alnum_ascii(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

struct ConceptAlias {
    const char* word;
    const char* concept_key;
};

// Compact Flash .rodata student science & study synonym map (0 KB PSRAM!)
// Bridges lexical gaps like "vibration" <-> "oscillation", "velocity" <-> "speed", "pin" <-> "code".
constexpr ConceptAlias kConceptAliases[] = {
    {"oscillation", "_c_osc"},  {"oscillations", "_c_osc"}, {"oscillate", "_c_osc"},
    {"oscillatory", "_c_osc"},  {"vibration", "_c_osc"},    {"vibrations", "_c_osc"},
    {"vibrate", "_c_osc"},      {"pendulum", "_c_osc"},     {"swing", "_c_osc"},
    {"frequency", "_c_freq"},   {"hertz", "_c_freq"},       {"hz", "_c_freq"},
    {"amplitude", "_c_amp"},    {"displacement", "_c_amp"}, {"crest", "_c_amp"},
    {"trough", "_c_amp"},       {"period", "_c_period"},    {"timeperiod", "_c_period"},
    {"wave", "_c_wave"},        {"waves", "_c_wave"},       {"wavelength", "_c_wave"},
    {"transverse", "_c_wave"},  {"longitudinal", "_c_wave"},{"sound", "_c_wave"},
    {"light", "_c_optics"},     {"optics", "_c_optics"},    {"refraction", "_c_optics"},
    {"reflection", "_c_optics"},{"lens", "_c_optics"},      {"mirror", "_c_optics"},
    {"force", "_c_force"},      {"newton", "_c_force"},     {"gravity", "_c_force"},
    {"friction", "_c_force"},   {"weight", "_c_force"},     {"pressure", "_c_force"},
    {"velocity", "_c_motion"},  {"speed", "_c_motion"},     {"motion", "_c_motion"},
    {"movement", "_c_motion"},  {"acceleration", "_c_motion"}, {"momentum", "_c_motion"},
    {"inertia", "_c_motion"},   {"energy", "_c_energy"},    {"power", "_c_energy"},
    {"work", "_c_energy"},      {"joule", "_c_energy"},     {"watt", "_c_energy"},
    {"kinetic", "_c_energy"},   {"potential", "_c_energy"}, {"heat", "_c_energy"},
    {"thermal", "_c_energy"},   {"temperature", "_c_energy"},
    {"electric", "_c_elec"},    {"electricity", "_c_elec"}, {"current", "_c_elec"},
    {"voltage", "_c_elec"},     {"resistance", "_c_elec"},  {"ohm", "_c_elec"},
    {"ampere", "_c_elec"},      {"circuit", "_c_elec"},     {"charge", "_c_elec"},
    {"magnet", "_c_mag"},       {"magnetic", "_c_mag"},     {"magnetism", "_c_mag"},
    {"atom", "_c_atom"},        {"atomic", "_c_atom"},      {"electron", "_c_atom"},
    {"proton", "_c_atom"},      {"neutron", "_c_atom"},     {"nucleus", "_c_atom"},
    {"molecule", "_c_atom"},    {"element", "_c_atom"},     {"ion", "_c_atom"},
    {"acid", "_c_chem"},        {"base", "_c_chem"},        {"alkali", "_c_chem"},
    {"salt", "_c_chem"},        {"reaction", "_c_chem"},    {"catalyst", "_c_chem"},
    {"compound", "_c_chem"},    {"mixture", "_c_chem"},     {"solution", "_c_chem"},
    {"solvent", "_c_chem"},     {"solute", "_c_chem"},      {"bond", "_c_chem"},
    {"covalent", "_c_chem"},    {"ionic", "_c_chem"},       {"oxidation", "_c_chem"},
    {"reduction", "_c_chem"},   {"ph", "_c_chem"},          {"polymer", "_c_chem"},
    {"cell", "_c_bio"},         {"mitochondria", "_c_bio"}, {"dna", "_c_bio"},
    {"rna", "_c_bio"},          {"gene", "_c_bio"},         {"genetics", "_c_bio"},
    {"photosynthesis", "_c_bio"},{"chlorophyll", "_c_bio"}, {"respiration", "_c_bio"},
    {"osmosis", "_c_bio"},      {"diffusion", "_c_bio"},    {"enzyme", "_c_bio"},
    {"tissue", "_c_bio"},       {"organ", "_c_bio"},        {"ecosystem", "_c_bio"},
    {"bacteria", "_c_bio"},     {"virus", "_c_bio"},        {"blood", "_c_bio"},
    {"heart", "_c_bio"},        {"brain", "_c_bio"},        {"neuron", "_c_bio"},
    {"algebra", "_c_math"},     {"geometry", "_c_math"},    {"triangle", "_c_math"},
    {"circle", "_c_math"},      {"angle", "_c_math"},       {"fraction", "_c_math"},
    {"ratio", "_c_math"},       {"percent", "_c_math"},     {"probability", "_c_math"},
    {"matrix", "_c_math"},      {"polynomial", "_c_math"},  {"derivative", "_c_math"},
    {"integral", "_c_math"},    {"quadratic", "_c_math"},   {"graph", "_c_math"},
    {"computer", "_c_cs"},      {"software", "_c_cs"},      {"hardware", "_c_cs"},
    {"algorithm", "_c_cs"},     {"program", "_c_cs"},       {"python", "_c_cs"},
    {"memory", "_c_cs"},        {"cpu", "_c_cs"},           {"network", "_c_cs"},
    {"database", "_c_cs"},      {"binary", "_c_cs"},        {"sensor", "_c_cs"},
    {"microcontroller", "_c_cs"},{"esp32", "_c_cs"},        {"ai", "_c_cs"},
    {"earth", "_c_geo"},        {"planet", "_c_geo"},       {"solar", "_c_geo"},
    {"gravity", "_c_force"},    {"climate", "_c_geo"},      {"weather", "_c_geo"},
    {"continent", "_c_geo"},    {"ocean", "_c_geo"},        {"atmosphere", "_c_geo"},
    {"history", "_c_hist"},     {"empire", "_c_hist"},      {"revolution", "_c_hist"},
    {"constitution", "_c_hist"},{"democracy", "_c_hist"},   {"freedom", "_c_hist"},
    {"grammar", "_c_lang"},     {"noun", "_c_lang"},        {"verb", "_c_lang"},
    {"adjective", "_c_lang"},   {"sentence", "_c_lang"},    {"tense", "_c_lang"},
    {"increase", "_c_inc"},     {"increases", "_c_inc"},    {"rise", "_c_inc"},
    {"grow", "_c_inc"},         {"higher", "_c_inc"},       {"double", "_c_inc"},
    {"decrease", "_c_dec"},     {"decreases", "_c_dec"},    {"drop", "_c_dec"},
    {"fall", "_c_dec"},         {"lower", "_c_dec"},        {"reduce", "_c_dec"},
    {"half", "_c_dec"},         {"cause", "_c_cause"},      {"reason", "_c_cause"},
    {"factor", "_c_cause"},     {"effect", "_c_effect"},    {"result", "_c_effect"},
    {"impact", "_c_effect"},    {"outcome", "_c_effect"},   {"compare", "_c_cmp"},
    {"difference", "_c_cmp"},   {"contrast", "_c_cmp"},     {"versus", "_c_cmp"},
    {"health", "_c_health"},    {"healthy", "_c_health"},   {"wellbeing", "_c_health"},
    {"fitness", "_c_health"},   {"wellness", "_c_health"},
    {"unit", "_c_unit"},        {"si", "_c_unit"},          {"formula", "_c_formula"},
    {"equation", "_c_formula"}, {"law", "_c_law"},          {"principle", "_c_law"},
    {"theorem", "_c_law"},      {"password", "_c_code"},    {"pass", "_c_code"},
    {"pin", "_c_code"},         {"code", "_c_code"},        {"car", "_c_veh"},
    {"automobile", "_c_veh"},   {"vehicle", "_c_veh"},      {"exam", "_c_exam"},
    {"test", "_c_exam"},        {"quiz", "_c_exam"},        {"homework", "_c_exam"},
    {"class", "_c_grade"},      {"standard", "_c_grade"},   {"std", "_c_grade"},
    {"grade", "_c_grade"},      {"textbook", "_c_book"},    {"book", "_c_book"},
    {"books", "_c_book"},       {"board", "_c_board"},      {"scert", "_c_board"},
    {"ncert", "_c_board"},      {"cbse", "_c_board"},       {"kerala", "_c_board"},
    {"vision", "_c_vision"},    {"persistence", "_c_vision"},{"retina", "_c_vision"}
};
constexpr size_t kConceptAliasCount = sizeof(kConceptAliases) / sizeof(kConceptAliases[0]);

struct TokenSlice {
    char buf[48];
    size_t len = 0;
};

}  // namespace

HybridBscEncoder::HybridBscEncoder(EncoderConfig config) noexcept : config_(config) {
    // Rematerialize compact 40-symbol character item memory (10 KB) for fast n-gram encoding.
    for (size_t i = 0; i < kCharLutSize; ++i) {
        const uint64_t seed = config_.global_seed ^ (0xC4A9123456789AB0ULL + i * 0x9E3779B97F4A7C15ULL);
        rematerialize_hv(seed, char_lut_[i]);
    }
    rematerialize_hv(config_.global_seed ^ 0x71E8B4EA90C0FFEEULL, tie_breaker_);
    rematerialize_hv(config_.global_seed ^ 0xE3B0C44298FC1C14ULL, empty_hv_);
}

uint8_t HybridBscEncoder::char_to_bucket(char c) noexcept {
    if (c >= 'a' && c <= 'z') {
        return static_cast<uint8_t>(c - 'a');          // 0..25
    }
    if (c >= '0' && c <= '9') {
        return static_cast<uint8_t>(26 + (c - '0'));   // 26..35
    }
    if (c == '^') return 36;  // start-of-word marker
    if (c == '$') return 37;  // end-of-word marker
    if (c == '_') return 38;
    return 39;                // fallback bucket
}

bool HybridBscEncoder::is_stopword(const char* word, size_t len) noexcept {
    size_t lo = 0;
    size_t hi = kStopWordCount;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        const char* candidate = kStopWords[mid];
        const size_t cand_len = std::strlen(candidate);
        const size_t min_len = (len < cand_len) ? len : cand_len;
        int cmp = std::memcmp(word, candidate, min_len);
        if (cmp == 0) {
            if (len < cand_len) cmp = -1;
            else if (len > cand_len) cmp = 1;
        }
        if (cmp == 0) {
            return true;
        }
        if (cmp < 0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return false;
}

size_t HybridBscEncoder::light_stem(const char* word, size_t len,
                                    char* stem_buf, size_t buf_cap) noexcept {
    if (len < 4 || buf_cap == 0) {
        return 0;
    }
    size_t out_len = len;
    if (len > 5 && std::memcmp(word + len - 3, "ing", 3) == 0) {
        out_len = len - 3;
    } else if (len > 4 && std::memcmp(word + len - 3, "ies", 3) == 0) {
        out_len = len - 2;  // e.g., "berries" -> "berri" (matches stem of "berry" if needed)
    } else if (len > 4 && std::memcmp(word + len - 2, "ed", 2) == 0) {
        out_len = len - 2;
    } else if (len > 4 && std::memcmp(word + len - 2, "es", 2) == 0) {
        out_len = len - 2;
    } else if (len > 3 && word[len - 1] == 's' && word[len - 2] != 's') {
        out_len = len - 1;
    }

    if (out_len == len || out_len < 3) {
        return 0;
    }
    if (out_len >= buf_cap) {
        out_len = buf_cap - 1;
    }
    std::memcpy(stem_buf, word, out_len);
    stem_buf[out_len] = '\0';
    return out_len;
}

const char* HybridBscEncoder::lookup_concept(const char* word, size_t len) noexcept {
    for (size_t i = 0; i < kConceptAliasCount; ++i) {
        const char* alias = kConceptAliases[i].word;
        if (std::strlen(alias) == len && std::memcmp(word, alias, len) == 0) {
            return kConceptAliases[i].concept_key;
        }
    }
    return nullptr;
}

void HybridBscEncoder::encode_word_hv(const char* word, size_t len,
                                      Hypervector2048& out) const noexcept {
    const uint64_t seed = fnv1a_64(word, len, config_.global_seed ^ 0xA5A55A5AF00DCAFEULL);
    rematerialize_hv(seed, out);
}

void HybridBscEncoder::encode_char_trigram_hv(uint8_t c0, uint8_t c1, uint8_t c2,
                                              Hypervector2048& out) const noexcept {
    // PDF 1 Sec. IV-A6: n-gram = rho^0(c0) XOR rho^1(c1) XOR rho^2(c2)
    Hypervector2048 p1;
    Hypervector2048 p2;
    permute_rotl(char_lut_[c1 % kCharLutSize], 1U, p1);
    permute_rotl(char_lut_[c2 % kCharLutSize], 2U, p2);
    bind_xor(char_lut_[c0 % kCharLutSize], p1, out);
    bind_xor_inplace(out, p2);
}

void HybridBscEncoder::encode(const char* text, size_t len, Hypervector2048& out) const noexcept {
    if (text == nullptr || len == 0) {
        out = empty_hv_;
        return;
    }

    // Step 1: Tokenize into normalized ASCII + full UTF-8 multilingual words (Malayalam/Hindi/Tamil/etc.).
    // Handles intra-word hyphens/apostrophes: "Wi-Fi" emits "wifi"; "ESP32-S3" emits
    // both joined ("esp32s3") and sub-parts ("esp32", "s3") so either query form matches.
    auto is_word_byte = [](char c) noexcept -> bool {
        const unsigned char u = static_cast<unsigned char>(c);
        return is_alnum_ascii(c) || (u >= 0x80U);
    };
    std::vector<TokenSlice> all_tokens;
    all_tokens.reserve(32);

    size_t pos = 0;
    while (pos < len) {
        while (pos < len && !is_word_byte(text[pos])) {
            ++pos;
        }
        if (pos >= len) {
            break;
        }

        TokenSlice joined;
        TokenSlice parts[4];
        size_t part_count = 0;
        TokenSlice cur_part;
        bool had_hyphen = false;

        while (pos < len) {
            const char ch = text[pos];
            if (is_word_byte(ch)) {
                const char lc = (static_cast<unsigned char>(ch) < 0x80U) ? to_lower_ascii(ch) : ch;
                if (joined.len + 1 < sizeof(joined.buf)) {
                    joined.buf[joined.len++] = lc;
                }
                if (cur_part.len + 1 < sizeof(cur_part.buf)) {
                    cur_part.buf[cur_part.len++] = lc;
                }
                ++pos;
            } else if ((ch == '-' || ch == '\'') && pos + 1 < len && is_word_byte(text[pos + 1])) {
                if (ch == '-') {
                    had_hyphen = true;
                    if (cur_part.len >= 2 && part_count < 4) {
                        cur_part.buf[cur_part.len] = '\0';
                        parts[part_count++] = cur_part;
                    }
                    cur_part.len = 0;
                }
                // Apostrophes (e.g., "don't", "alice's") are skipped in joined form
                ++pos;
            } else {
                break;
            }
        }

        if (had_hyphen && cur_part.len >= 2 && part_count < 4) {
            cur_part.buf[cur_part.len] = '\0';
            parts[part_count++] = cur_part;
        }

        if (joined.len > 0) {
            joined.buf[joined.len] = '\0';
            all_tokens.push_back(joined);
        }
        if (had_hyphen && part_count >= 2) {
            for (size_t p = 0; p < part_count; ++p) {
                all_tokens.push_back(parts[p]);
            }
        }
    }

    if (all_tokens.empty()) {
        out = empty_hv_;
        return;
    }

    // Step 2: Filter stop words (unless ALL tokens are stop words, in which case keep them).
    std::vector<const TokenSlice*> content_tokens;
    content_tokens.reserve(all_tokens.size());
    if (config_.filter_stopwords) {
        for (const auto& tok : all_tokens) {
            if (!is_stopword(tok.buf, tok.len)) {
                content_tokens.push_back(&tok);
            }
        }
    }
    if (content_tokens.empty()) {
        for (const auto& tok : all_tokens) {
            content_tokens.push_back(&tok);
        }
    }

    // Step 3: Hybrid BSC Superposition (word unigrams + stems + word bigrams + char 3-grams).
    MajorityAccumulator acc;
    Hypervector2048 word_hv;
    Hypervector2048 prev_word_hv;
    Hypervector2048 perm_hv;
    Hypervector2048 bound_hv;
    bool has_prev_word = false;

    for (const TokenSlice* tok : content_tokens) {
        // 3a. Rematerialized content-word unigram HV
        encode_word_hv(tok->buf, tok->len, word_hv);
        acc.add(word_hv, config_.word_weight);

        // 3b. Ordered content-word bigram: prev_word XOR rho^1(curr_word)
        if (has_prev_word && config_.bigram_weight > 0) {
            permute_rotl(word_hv, 1U, perm_hv);
            bind_xor(prev_word_hv, perm_hv, bound_hv);
            acc.add(bound_hv, config_.bigram_weight);
        }
        prev_word_hv = word_hv;
        has_prev_word = true;

        // 3c. Light suffix-stripped stem HV
        if (config_.stem_weight > 0) {
            char stem_buf[48];
            const size_t stem_len = light_stem(tok->buf, tok->len, stem_buf, sizeof(stem_buf));
            if (stem_len > 0) {
                encode_word_hv(stem_buf, stem_len, bound_hv);
                acc.add(bound_hv, config_.stem_weight);
            }
        }

        // 3c-2. Student concept/synonym cluster HV (bridges "vibration" <-> "oscillation", etc.)
        if (config_.concept_weight > 0) {
            const char* concept_key = lookup_concept(tok->buf, tok->len);
            if (concept_key != nullptr) {
                encode_word_hv(concept_key, std::strlen(concept_key), bound_hv);
                acc.add(bound_hv, config_.concept_weight);
            }
        }

        // 3d. Boundary-padded character 3-grams ("^word$") for typo & ASR noise resilience
        if (config_.char_trigram_weight > 0 && tok->len >= 2) {
            uint8_t padded[52];
            size_t plen = 0;
            padded[plen++] = char_to_bucket('^');
            for (size_t i = 0; i < tok->len && plen < 50; ++i) {
                padded[plen++] = char_to_bucket(tok->buf[i]);
            }
            padded[plen++] = char_to_bucket('$');

            for (size_t i = 0; i + 2 < plen; ++i) {
                encode_char_trigram_hv(padded[i], padded[i + 1], padded[i + 2], bound_hv);
                acc.add(bound_hv, config_.char_trigram_weight);
            }
        }
    }

    // Step 4: Majority threshold with deterministic tie-breaking (PDF 2 Sec. 2.3.6).
    acc.finalize(out, tie_breaker_);
}

}  // namespace hdc
