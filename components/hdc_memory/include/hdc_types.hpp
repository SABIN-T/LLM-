#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace hdc {

/// Hypervector dimensionality in bits (2,048 bits = 256 bytes = 16 x 128-bit PIE registers).
/// Chosen per Kleyko et al. (ACM CSUR 2022, Fig. 1) for sharp quasi-orthogonality
/// and exact 16-byte alignment on ESP32-S3.
inline constexpr size_t kDimBits    = 2048;
inline constexpr size_t kDimBytes   = kDimBits / 8;    // 256 bytes
inline constexpr size_t kDimWords32 = kDimBits / 32;   // 64 x uint32_t

/// Dense binary hypervector for Binary Spatter Codes (BSC).
/// 16-byte aligned for ESP32-S3 PIE 128-bit vector loads/stores and cache-line efficiency.
struct alignas(16) Hypervector2048 {
    uint32_t words[kDimWords32];

    void zero() noexcept {
        std::memset(words, 0, sizeof(words));
    }

    bool operator==(const Hypervector2048& other) const noexcept {
        return std::memcmp(words, other.words, sizeof(words)) == 0;
    }

    bool operator!=(const Hypervector2048& other) const noexcept {
        return !(*this == other);
    }

    inline bool get_bit(size_t idx) const noexcept {
        return ((words[idx >> 5] >> (idx & 31U)) & 1U) != 0U;
    }

    inline void set_bit(size_t idx, bool val) noexcept {
        const uint32_t mask = 1U << (idx & 31U);
        if (val) {
            words[idx >> 5] |= mask;
        } else {
            words[idx >> 5] &= ~mask;
        }
    }
};

static_assert(sizeof(Hypervector2048) == kDimBytes, "Hypervector2048 must be exactly 256 bytes");
static_assert(alignof(Hypervector2048) == 16, "Hypervector2048 must be 16-byte aligned");

/// Metadata returned by list_facts().
struct FactInfo {
    std::string id;
    std::string text;
};

/// Single retrieval result returned by query(text, k).
struct QueryResult {
    std::string id;
    std::string text;
    uint16_t hamming_distance = kDimBits;   ///< Raw differing bits in [0, 2048]
    float normalized_distance = 1.0f;       ///< dist_Ham = hamming_distance / 2048.0f in [0, 1]
    float similarity          = -1.0f;      ///< Bipolar cosine equiv: 1 - 2 * dist_Ham in [-1, +1]
};

/// Runtime memory and persistence telemetry.
struct MemoryStats {
    size_t active_facts      = 0;
    size_t capacity_facts    = 0;
    size_t vector_bytes      = 0;   ///< Contiguous Hypervector2048 array in PSRAM
    size_t text_bytes        = 0;   ///< Raw ID + fact text bytes in PSRAM
    size_t total_ram_bytes   = 0;   ///< Estimated total PSRAM/RAM footprint
    size_t wal_file_bytes    = 0;   ///< Persisted WAL file size on flash
    size_t wal_tombstones    = 0;   ///< Superseded/deleted records pending compaction
};

/// Configuration for HdcMemoryStore.
struct StoreConfig {
    size_t max_facts                = 2000;   ///< Max active facts (~1.1 MB PSRAM at 256 B avg text)
    size_t max_id_bytes             = 64;     ///< Max fact ID length in bytes
    size_t max_text_bytes           = 512;    ///< Max fact text length in bytes
    size_t auto_compact_min_dead    = 32;     ///< Min dead WAL records before auto-compaction
    float  auto_compact_dead_ratio  = 0.30f;  ///< Compact when dead / total_records exceeds ratio
    bool   fsync_on_write           = true;   ///< Flush WAL to flash on every add/delete
    bool   encrypt_wal              = true;   ///< Hardware AES-256-CTR encryption of LittleFS notes at rest
    std::string wal_path            = "/littlefs/facts.wal"; ///< Persistence file path (empty = RAM-only)
};

}  // namespace hdc
