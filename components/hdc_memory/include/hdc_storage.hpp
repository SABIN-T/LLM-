#pragma once

#include "hdc_types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace hdc {

/// Standard IEEE CRC32 (0xEDB88320) for crash-safe WAL record verification.
uint32_t crc32_compute(const void* data, size_t len, uint32_t seed = 0U) noexcept;

/// Callback invoked for each valid persisted record during WAL replay.
struct WalReplayRecord {
    bool is_delete = false;
    std::string id;
    std::string text;
    Hypervector2048 hv;
};

/// Crash-safe append-only Write-Ahead Log (WAL) with CRC32 framing and atomic compaction.
/// Uses standard POSIX FILE* I/O so it runs identically on ESP-IDF LittleFS VFS and host PCs.
class WalStorage {
public:
    WalStorage() = default;
    ~WalStorage() = default;

    /// Configure file path, fsync behavior, and optional at-rest AES-256-CTR encryption.
    /// Empty path disables persistence (RAM-only mode).
    void configure(const std::string& path, bool fsync_on_write, bool encrypt_at_rest = false) noexcept;

    bool is_enabled() const noexcept { return !path_.empty(); }
    bool is_encrypted() const noexcept { return encrypt_at_rest_; }
    const std::string& path() const noexcept { return path_; }

    /// Replay all valid committed records from disk.
    /// If a truncated/corrupt tail record is detected (e.g., power loss mid-write),
    /// replay stops cleanly before the corrupt record and truncates the bad tail if possible.
    /// Returns false only on fatal I/O error; a missing file is treated as an empty store (true).
    bool replay(const std::function<void(const WalReplayRecord&)>& on_record,
                size_t* out_valid_records = nullptr,
                bool* out_truncated_tail = nullptr) const;

    /// Append an ADD/UPDATE fact record (ID + raw text + 256-byte HV).
    bool append_add(const std::string& id,
                    const std::string& text,
                    const Hypervector2048& hv) const;

    /// Append a DELETE tombstone record for `id`.
    bool append_delete(const std::string& id) const;

    /// Atomically rewrite the WAL with only active facts (write to `.tmp`, fsync, rename).
    struct ActiveFactView {
        const std::string* id;
        const std::string* text;
        const Hypervector2048* hv;
    };
    bool compact(const std::vector<ActiveFactView>& active_facts) const;

    /// Delete the WAL file from flash/disk.
    bool remove_file() const;

    /// Current WAL file size in bytes (0 if missing or disabled).
    size_t file_size_bytes() const noexcept;

private:
    static constexpr uint32_t kRecordMagic   = 0x48444331U;  // "HDC1"
    static constexpr uint8_t  kOpAdd         = 1U;
    static constexpr uint8_t  kOpDelete      = 2U;
    static constexpr uint16_t kFlagEncrypted = 0x0001U;

    struct RecordHeader {
        uint32_t magic;
        uint8_t  op;
        uint8_t  reserved;
        uint16_t id_len;
        uint16_t text_len;
        uint16_t flags;
        uint32_t payload_crc32;
    };
    static_assert(sizeof(RecordHeader) == 16, "RecordHeader must be 16 bytes");

    bool write_record_to_file(FILE* fp,
                              uint8_t op,
                              const std::string& id,
                              const std::string& text,
                              const Hypervector2048* hv) const;

    std::string path_;
    bool fsync_on_write_  = true;
    bool encrypt_at_rest_ = false;
    uint8_t aes_key_[32]  = {};
};

}  // namespace hdc
