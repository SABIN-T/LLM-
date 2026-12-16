#include "hdc_storage.hpp"

#include <cstdio>
#include <cstring>
#include <sys/stat.h>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#if defined(ESP_PLATFORM)
#include "esp_mac.h"
#include "mbedtls/aes.h"
#include "mbedtls/sha256.h"
#endif

namespace hdc {

namespace {

void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
}

void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void flush_and_sync(FILE* fp, bool do_fsync) noexcept {
    std::fflush(fp);
    if (!do_fsync) {
        return;
    }
#if defined(_WIN32)
    _commit(_fileno(fp));
#else
    fsync(fileno(fp));
#endif
}

bool truncate_file_to(const std::string& path, long length) noexcept {
#if defined(_WIN32)
    FILE* fp = std::fopen(path.c_str(), "r+b");
    if (!fp) return false;
    const bool ok = (_chsize_s(_fileno(fp), static_cast<int64_t>(length)) == 0);
    std::fclose(fp);
    return ok;
#else
    return truncate(path.c_str(), static_cast<off_t>(length)) == 0;
#endif
}

/// Derive a 256-bit at-rest encryption key bound to this physical ESP32-S3 chip's factory eFuse MAC.
void derive_device_aes_key(uint8_t key_out[32]) noexcept {
    static constexpr const char kDomain[] = "ESP32S3-AI-HDC-WAL-AES256-CTR-V1";
#if defined(ESP_PLATFORM)
    uint8_t material[6 + sizeof(kDomain)] = {};
    uint8_t mac[6] = {};
    (void)esp_efuse_mac_get_default(mac);
    std::memcpy(material, mac, 6);
    std::memcpy(material + 6, kDomain, sizeof(kDomain));
    (void)mbedtls_sha256(material, sizeof(material), key_out, 0);
    std::memset(material, 0, sizeof(material));
#else
    // Portable host fallback for unit tests (zero external crypto dependencies).
    uint64_t s = 0x51A7F39B2C4D8E1FULL;
    for (size_t i = 0; i < sizeof(kDomain); ++i) {
        s ^= static_cast<uint64_t>(static_cast<uint8_t>(kDomain[i])) + 0x9E3779B97F4A7C15ULL + (s << 6) + (s >> 2);
    }
    for (size_t i = 0; i < 4; ++i) {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        for (size_t b = 0; b < 8; ++b) {
            key_out[i * 8 + b] = static_cast<uint8_t>((z >> (b * 8)) & 0xFFU);
        }
    }
#endif
}

/// Symmetric AES-256-CTR stream encryption/decryption (hardware-accelerated on ESP32-S3).
void apply_wal_cipher(const uint8_t key[32],
                      uint32_t crc,
                      uint8_t op,
                      uint16_t id_len,
                      uint16_t text_len,
                      uint8_t* data,
                      size_t len) noexcept {
    if (!data || len == 0) return;

    uint8_t nonce_counter[16] = {};
    write_u32_le(nonce_counter + 0, crc);
    write_u16_le(nonce_counter + 4, id_len);
    write_u16_le(nonce_counter + 6, text_len);
    nonce_counter[8]  = op;
    nonce_counter[9]  = 'H';
    nonce_counter[10] = 'D';
    nonce_counter[11] = 'C';
    // bytes [12..15] start at 0 as 32-bit CTR block counter

#if defined(ESP_PLATFORM)
    mbedtls_aes_context ctx;
    mbedtls_aes_init(&ctx);
    if (mbedtls_aes_setkey_enc(&ctx, key, 256) == 0) {
        size_t nc_off = 0;
        uint8_t stream_block[16] = {};
        (void)mbedtls_aes_crypt_ctr(&ctx, len, &nc_off, nonce_counter, stream_block, data, data);
        std::memset(stream_block, 0, sizeof(stream_block));
    }
    mbedtls_aes_free(&ctx);
#else
    uint64_t st = static_cast<uint64_t>(crc) |
                  (static_cast<uint64_t>(id_len) << 32) |
                  (static_cast<uint64_t>(text_len) << 48);
    for (size_t i = 0; i < 32; ++i) {
        st ^= static_cast<uint64_t>(key[i]) << ((i & 7U) * 8U);
        st = (st ^ (st >> 30)) * 0xBF58476D1CE4E5B9ULL;
    }
    st ^= static_cast<uint64_t>(op) * 0x9E3779B97F4A7C15ULL;
    size_t i = 0;
    while (i < len) {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        for (size_t b = 0; b < 8 && i < len; ++b, ++i) {
            data[i] ^= static_cast<uint8_t>((z >> (b * 8)) & 0xFFU);
        }
    }
#endif
}

}  // namespace

uint32_t crc32_compute(const void* data, size_t len, uint32_t seed) noexcept {
    uint32_t crc = ~seed;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        crc ^= bytes[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1U));
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

void WalStorage::configure(const std::string& path, bool fsync_on_write, bool encrypt_at_rest) noexcept {
    path_            = path;
    fsync_on_write_  = fsync_on_write;
    encrypt_at_rest_ = encrypt_at_rest;
    derive_device_aes_key(aes_key_);
}

bool WalStorage::write_record_to_file(FILE* fp,
                                      uint8_t op,
                                      const std::string& id,
                                      const std::string& text,
                                      const Hypervector2048* hv) const {
    if (id.size() > 0xFFFFU || text.size() > 0xFFFFU) {
        return false;
    }
    if (op == kOpAdd && !hv) {
        return false;
    }

    const uint16_t flags = encrypt_at_rest_ ? kFlagEncrypted : 0U;

    uint8_t hdr[16];
    write_u32_le(hdr + 0, kRecordMagic);
    hdr[4] = op;
    hdr[5] = 0U;
    write_u16_le(hdr + 6, static_cast<uint16_t>(id.size()));
    write_u16_le(hdr + 8, static_cast<uint16_t>(text.size()));
    write_u16_le(hdr + 10, flags);

    const size_t hv_len = (op == kOpAdd) ? kDimBytes : 0U;
    const size_t payload_len = id.size() + text.size() + hv_len;
    std::vector<uint8_t> payload(payload_len);
    size_t off = 0;
    if (!id.empty()) {
        std::memcpy(payload.data() + off, id.data(), id.size());
        off += id.size();
    }
    if (!text.empty()) {
        std::memcpy(payload.data() + off, text.data(), text.size());
        off += text.size();
    }
    if (op == kOpAdd) {
        for (size_t i = 0; i < kDimWords32; ++i) {
            write_u32_le(payload.data() + off + i * 4U, hv->words[i]);
        }
    }

    // CRC32 covers header fields [4..11] + plaintext payload (detects tampering & corruption)
    uint32_t crc = crc32_compute(hdr + 4, 8, 0U);
    if (!payload.empty()) {
        crc = crc32_compute(payload.data(), payload.size(), crc);
    }
    write_u32_le(hdr + 12, crc);

    // Encrypt payload at rest using ESP32-S3 hardware AES-256-CTR
    if (encrypt_at_rest_ && !payload.empty()) {
        apply_wal_cipher(aes_key_,
                         crc,
                         op,
                         static_cast<uint16_t>(id.size()),
                         static_cast<uint16_t>(text.size()),
                         payload.data(),
                         payload.size());
    }

    if (std::fwrite(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) return false;
    if (!payload.empty() && std::fwrite(payload.data(), 1, payload.size(), fp) != payload.size()) {
        return false;
    }
    return true;
}

bool WalStorage::replay(const std::function<void(const WalReplayRecord&)>& on_record,
                        size_t* out_valid_records,
                        bool* out_truncated_tail) const {
    if (out_valid_records) *out_valid_records = 0;
    if (out_truncated_tail) *out_truncated_tail = false;
    if (path_.empty()) {
        return true;
    }

    FILE* fp = std::fopen(path_.c_str(), "rb");
    if (!fp) {
        // Missing WAL file on first boot is normal.
        return true;
    }

    long last_good_offset = 0;
    size_t valid_count = 0;
    bool truncated = false;

    while (true) {
        uint8_t hdr[16];
        const size_t nread = std::fread(hdr, 1, sizeof(hdr), fp);
        if (nread == 0) {
            break;  // Clean EOF
        }
        if (nread != sizeof(hdr)) {
            truncated = true;
            break;
        }

        const uint32_t magic    = read_u32_le(hdr + 0);
        const uint8_t  op       = hdr[4];
        const uint16_t id_len   = read_u16_le(hdr + 6);
        const uint16_t text_len = read_u16_le(hdr + 8);
        const uint16_t flags    = read_u16_le(hdr + 10);
        const uint32_t expected_crc = read_u32_le(hdr + 12);

        if (magic != kRecordMagic || (op != kOpAdd && op != kOpDelete) ||
            id_len == 0 || id_len > 1024 || text_len > 8192) {
            truncated = true;
            break;
        }

        const size_t hv_len = (op == kOpAdd) ? kDimBytes : 0U;
        const size_t payload_len = static_cast<size_t>(id_len) + static_cast<size_t>(text_len) + hv_len;
        std::vector<uint8_t> payload(payload_len);
        if (std::fread(payload.data(), 1, payload.size(), fp) != payload.size()) {
            truncated = true;
            break;
        }

        // Decrypt AES-256-CTR payload if encrypted flag is set (legacy flags==0 reads cleanly too)
        if ((flags & kFlagEncrypted) != 0U) {
            apply_wal_cipher(aes_key_, expected_crc, op, id_len, text_len, payload.data(), payload.size());
        }

        uint32_t crc = crc32_compute(hdr + 4, 8, 0U);
        crc = crc32_compute(payload.data(), payload.size(), crc);
        if (crc != expected_crc) {
            truncated = true;
            break;
        }

        WalReplayRecord rec;
        rec.is_delete = (op == kOpDelete);
        size_t off = 0;
        rec.id.assign(reinterpret_cast<const char*>(payload.data() + off), id_len);
        off += id_len;
        if (text_len > 0) {
            rec.text.assign(reinterpret_cast<const char*>(payload.data() + off), text_len);
            off += text_len;
        }
        if (op == kOpAdd) {
            for (size_t i = 0; i < kDimWords32; ++i) {
                rec.hv.words[i] = read_u32_le(payload.data() + off + i * 4U);
            }
        } else {
            rec.hv.zero();
        }

        last_good_offset = std::ftell(fp);
        ++valid_count;
        if (on_record) {
            on_record(rec);
        }
    }

    std::fclose(fp);

    if (truncated && last_good_offset >= 0) {
        (void)truncate_file_to(path_, last_good_offset);
    }
    if (out_valid_records) *out_valid_records = valid_count;
    if (out_truncated_tail) *out_truncated_tail = truncated;
    return true;
}

bool WalStorage::append_add(const std::string& id,
                            const std::string& text,
                            const Hypervector2048& hv) const {
    if (path_.empty()) {
        return true;
    }
    FILE* fp = std::fopen(path_.c_str(), "ab");
    if (!fp) {
        return false;
    }
    const bool ok = write_record_to_file(fp, kOpAdd, id, text, &hv);
    if (ok) {
        flush_and_sync(fp, fsync_on_write_);
    }
    std::fclose(fp);
    return ok;
}

bool WalStorage::append_delete(const std::string& id) const {
    if (path_.empty()) {
        return true;
    }
    FILE* fp = std::fopen(path_.c_str(), "ab");
    if (!fp) {
        return false;
    }
    const std::string empty_text;
    const bool ok = write_record_to_file(fp, kOpDelete, id, empty_text, nullptr);
    if (ok) {
        flush_and_sync(fp, fsync_on_write_);
    }
    std::fclose(fp);
    return ok;
}

bool WalStorage::compact(const std::vector<ActiveFactView>& active_facts) const {
    if (path_.empty()) {
        return true;
    }
    const std::string tmp_path = path_ + ".tmp";
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        return false;
    }

    bool ok = true;
    for (const auto& item : active_facts) {
        if (!write_record_to_file(fp, kOpAdd, *item.id, *item.text, item.hv)) {
            ok = false;
            break;
        }
    }

    if (ok) {
        flush_and_sync(fp, true);
    }
    std::fclose(fp);

    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }

#if defined(_WIN32)
    // On Windows, std::rename fails if target exists; remove target first.
    std::remove(path_.c_str());
#endif
    if (std::rename(tmp_path.c_str(), path_.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool WalStorage::remove_file() const {
    if (path_.empty()) {
        return true;
    }
    const int rc = std::remove(path_.c_str());
    return (rc == 0) || (file_size_bytes() == 0);
}

size_t WalStorage::file_size_bytes() const noexcept {
    if (path_.empty()) {
        return 0;
    }
    struct stat st {};
    if (stat(path_.c_str(), &st) != 0) {
        return 0;
    }
    return static_cast<size_t>(st.st_size);
}

}  // namespace hdc
