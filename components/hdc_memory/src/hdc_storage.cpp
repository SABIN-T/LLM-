#include "hdc_storage.hpp"

#include <cstdio>
#include <cstring>
#include <sys/stat.h>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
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

void WalStorage::configure(const std::string& path, bool fsync_on_write) noexcept {
    path_ = path;
    fsync_on_write_ = fsync_on_write;
}

bool WalStorage::write_record_to_file(FILE* fp,
                                      uint8_t op,
                                      const std::string& id,
                                      const std::string& text,
                                      const Hypervector2048* hv) {
    if (id.size() > 0xFFFFU || text.size() > 0xFFFFU) {
        return false;
    }

    uint8_t hdr[16];
    write_u32_le(hdr + 0, kRecordMagic);
    hdr[4] = op;
    hdr[5] = 0U;
    write_u16_le(hdr + 6, static_cast<uint16_t>(id.size()));
    write_u16_le(hdr + 8, static_cast<uint16_t>(text.size()));
    write_u16_le(hdr + 10, 0U);

    // CRC32 covers header fields [4..11] + id + text + (optional 256-byte HV)
    uint32_t crc = crc32_compute(hdr + 4, 8, 0U);
    if (!id.empty()) {
        crc = crc32_compute(id.data(), id.size(), crc);
    }
    if (!text.empty()) {
        crc = crc32_compute(text.data(), text.size(), crc);
    }
    uint8_t hv_bytes[kDimBytes];
    if (op == kOpAdd) {
        if (!hv) return false;
        for (size_t i = 0; i < kDimWords32; ++i) {
            write_u32_le(hv_bytes + i * 4U, hv->words[i]);
        }
        crc = crc32_compute(hv_bytes, sizeof(hv_bytes), crc);
    }
    write_u32_le(hdr + 12, crc);

    if (std::fwrite(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) return false;
    if (!id.empty() && std::fwrite(id.data(), 1, id.size(), fp) != id.size()) return false;
    if (!text.empty() && std::fwrite(text.data(), 1, text.size(), fp) != text.size()) return false;
    if (op == kOpAdd && std::fwrite(hv_bytes, 1, sizeof(hv_bytes), fp) != sizeof(hv_bytes)) {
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
        const uint32_t expected_crc = read_u32_le(hdr + 12);

        if (magic != kRecordMagic || (op != kOpAdd && op != kOpDelete) ||
            id_len == 0 || id_len > 1024 || text_len > 8192) {
            truncated = true;
            break;
        }

        WalReplayRecord rec;
        rec.is_delete = (op == kOpDelete);
        rec.id.resize(id_len);
        if (std::fread(rec.id.data(), 1, id_len, fp) != id_len) {
            truncated = true;
            break;
        }

        if (text_len > 0) {
            rec.text.resize(text_len);
            if (std::fread(rec.text.data(), 1, text_len, fp) != text_len) {
                truncated = true;
                break;
            }
        }

        uint8_t hv_bytes[kDimBytes];
        if (op == kOpAdd) {
            if (std::fread(hv_bytes, 1, sizeof(hv_bytes), fp) != sizeof(hv_bytes)) {
                truncated = true;
                break;
            }
        }

        uint32_t crc = crc32_compute(hdr + 4, 8, 0U);
        crc = crc32_compute(rec.id.data(), rec.id.size(), crc);
        if (!rec.text.empty()) {
            crc = crc32_compute(rec.text.data(), rec.text.size(), crc);
        }
        if (op == kOpAdd) {
            crc = crc32_compute(hv_bytes, sizeof(hv_bytes), crc);
            for (size_t i = 0; i < kDimWords32; ++i) {
                rec.hv.words[i] = read_u32_le(hv_bytes + i * 4U);
            }
        } else {
            rec.hv.zero();
        }

        if (crc != expected_crc) {
            truncated = true;
            break;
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
