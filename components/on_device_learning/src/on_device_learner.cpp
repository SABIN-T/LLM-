#include "on_device_learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace odl {

namespace {

constexpr uint32_t kLearnerMagic   = 0x314C444FU;  // "ODL1"
constexpr float    kSparseErrGate  = 0.08f;        // FQT Sec. III-B dynamic pruning threshold

inline int popcount32(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    return static_cast<int>((((x + (x >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24);
#endif
}

inline int8_t clamp_i8(int32_t v) noexcept {
    if (v > 127)  return 127;
    if (v < -127) return -127;
    return static_cast<int8_t>(v);
}

inline float tin_tin_scale(int8_t exp_val) noexcept {
    return std::ldexp(1.0f, static_cast<int>(exp_val) - 7);
}

struct PersistedState {
    uint32_t magic;
    uint32_t crc32;
    int8_t   w[OnDeviceLearner::kClasses][OnDeviceLearner::kFeatDim];
    int8_t   b[OnDeviceLearner::kClasses];
    int8_t   w_exp[OnDeviceLearner::kClasses];
    int32_t  proto_sum[OnDeviceLearner::kClasses][OnDeviceLearner::kFeatDim];
    uint32_t proto_cnt[OnDeviceLearner::kClasses];
    uint32_t total_updates;
    uint32_t sparse_skips;
    uint32_t fedavg_rounds;
};

bool parse_json_int_array(const std::string& json, const char* key, int32_t* out, size_t count) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos);
    if (pos == std::string::npos) return false;
    ++pos;
    for (size_t i = 0; i < count; ++i) {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' ||
                                     json[pos] == '\t' || json[pos] == ',')) {
            ++pos;
        }
        if (pos >= json.size() || json[pos] == ']') return false;
        char* end = nullptr;
        long val = std::strtol(json.c_str() + pos, &end, 10);
        if (end == json.c_str() + pos) return false;
        out[i] = static_cast<int32_t>(val);
        pos = static_cast<size_t>(end - json.c_str());
    }
    return true;
}

}  // namespace

void project_hv_to_i8(const hdc::Hypervector2048& hv, int8_t out_feat[64]) noexcept {
    for (size_t i = 0; i < 64; ++i) {
        const int ones = popcount32(hv.words[i]);  // [0..32]
        out_feat[i] = clamp_i8((ones - 16) * 7);   // [-112..+112]
    }
}

uint32_t OnDeviceLearner::crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1U);
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

OnDeviceLearner::OnDeviceLearner() noexcept {
    reset();
}

void OnDeviceLearner::reset() noexcept {
    std::memset(w_, 0, sizeof(w_));
    std::memset(b_, 0, sizeof(b_));
    std::memset(w_exp_, 0, sizeof(w_exp_));  // 2^(0-7) = 1/128
    std::memset(grad_acc_, 0, sizeof(grad_acc_));
    std::memset(grad_b_acc_, 0, sizeof(grad_b_acc_));
    std::memset(grad_mean_, 0, sizeof(grad_mean_));
    for (size_t c = 0; c < kClasses; ++c) {
        grad_var_[c] = 1.0f;
    }
    std::memset(proto_sum_, 0, sizeof(proto_sum_));
    std::memset(proto_cnt_, 0, sizeof(proto_cnt_));
    batch_count_   = 0;
    total_updates_ = 0;
    sparse_skips_  = 0;
    fedavg_rounds_ = 0;
}

bool OnDeviceLearner::init(const std::string& save_path) {
    save_path_ = save_path;
    reset();
    if (!save_path_.empty()) {
        load_from_disk();
    }
    return true;
}

RouterPrediction OnDeviceLearner::predict(const hdc::Hypervector2048& hv) const noexcept {
    RouterPrediction pred;
    int8_t feat[kFeatDim];
    project_hv_to_i8(hv, feat);

    float scores[kClasses]{};
    float max_score = -1e30f;

    // Combine INT8 FQT linear logits + TinyTrain ProtoNet cosine similarity
    float feat_norm2 = 0.0f;
    for (size_t j = 0; j < kFeatDim; ++j) {
        feat_norm2 += static_cast<float>(feat[j]) * static_cast<float>(feat[j]);
    }
    const float feat_norm = std::sqrt(feat_norm2 > 1e-6f ? feat_norm2 : 1e-6f);

    for (size_t c = 0; c < kClasses; ++c) {
        int32_t dot = static_cast<int32_t>(b_[c]) * 32;
        for (size_t j = 0; j < kFeatDim; ++j) {
            dot += static_cast<int32_t>(w_[c][j]) * static_cast<int32_t>(feat[j]);
        }
        const float fqt_logit = static_cast<float>(dot) * tin_tin_scale(w_exp_[c]) * 0.01f;

        float proto_cos = 0.0f;
        if (proto_cnt_[c] > 0) {
            float p_dot = 0.0f;
            float p_n2  = 0.0f;
            const float inv_cnt = 1.0f / static_cast<float>(proto_cnt_[c]);
            for (size_t j = 0; j < kFeatDim; ++j) {
                const float mu = static_cast<float>(proto_sum_[c][j]) * inv_cnt;
                p_dot += mu * static_cast<float>(feat[j]);
                p_n2  += mu * mu;
            }
            const float denom = feat_norm * std::sqrt(p_n2 > 1e-6f ? p_n2 : 1e-6f);
            proto_cos = p_dot / denom;
        }

        scores[c] = fqt_logit + 2.5f * proto_cos;
        if (scores[c] > max_score) max_score = scores[c];
    }

    float sum = 0.0f;
    size_t best_c = static_cast<size_t>(AgentClass::TopicMentor);
    float best_p = -1.0f;
    for (size_t c = 0; c < kClasses; ++c) {
        pred.probs[c] = std::exp(scores[c] - max_score);
        sum += pred.probs[c];
    }
    const float inv_sum = (sum > 1e-6f) ? (1.0f / sum) : (1.0f / static_cast<float>(kClasses));
    for (size_t c = 0; c < kClasses; ++c) {
        pred.probs[c] *= inv_sum;
        if (pred.probs[c] > best_p) {
            best_p = pred.probs[c];
            best_c = c;
        }
    }

    pred.agent      = static_cast<AgentClass>(best_c);
    pred.confidence = best_p;
    return pred;
}

void OnDeviceLearner::commit_fqt_minibatch() noexcept {
    // FQT Eq. (8): per-channel running gradient standardization + QAS channel scale
    // + Tin-Tin compound integer exponentiation rescaling.
    constexpr float kBaseLr = 6.0f;
    constexpr float kEma    = 0.25f;

    for (size_t c = 0; c < kClasses; ++c) {
        float g_sq_sum = 0.0f;
        float g_sum    = 0.0f;
        int32_t max_abs_w = 0;

        for (size_t j = 0; j < kFeatDim; ++j) {
            const float g = static_cast<float>(grad_acc_[c][j]) / static_cast<float>(kBatchSize);
            g_sum    += g;
            g_sq_sum += g * g;
        }
        const float mean = g_sum / static_cast<float>(kFeatDim);
        const float var  = std::max(1.0f, (g_sq_sum / static_cast<float>(kFeatDim)) - mean * mean);
        grad_mean_[c] = (1.0f - kEma) * grad_mean_[c] + kEma * mean;
        grad_var_[c]  = (1.0f - kEma) * grad_var_[c] + kEma * var;
        const float inv_std = 1.0f / std::sqrt(grad_var_[c]);

        // MIT QAS-style per-class step scaling based on Tin-Tin exponent
        const float qas_scale = 1.0f / std::max(0.25f, tin_tin_scale(w_exp_[c]) * 128.0f);

        for (size_t j = 0; j < kFeatDim; ++j) {
            const float g = static_cast<float>(grad_acc_[c][j]) / static_cast<float>(kBatchSize);
            const float g_std = (g - grad_mean_[c]) * inv_std;
            const int32_t delta = static_cast<int32_t>(std::lrintf(kBaseLr * qas_scale * g_std));
            int32_t nw = static_cast<int32_t>(w_[c][j]) + delta;
            if (std::abs(nw) > max_abs_w) max_abs_w = std::abs(nw);
            w_[c][j] = clamp_i8(nw);
            grad_acc_[c][j] = 0;
        }

        // Bias update
        const int32_t db = static_cast<int32_t>(std::lrintf(
            static_cast<float>(grad_b_acc_[c]) / static_cast<float>(kBatchSize * 8)));
        b_[c] = clamp_i8(static_cast<int32_t>(b_[c]) + db);
        grad_b_acc_[c] = 0;

        // Tin-Tin dynamic integer range adjustment (halve weights & bump exponent on saturation)
        if (max_abs_w >= 120 && w_exp_[c] < 6) {
            for (size_t j = 0; j < kFeatDim; ++j) {
                w_[c][j] = static_cast<int8_t>(w_[c][j] >> 1);
            }
            ++w_exp_[c];
        } else if (max_abs_w > 0 && max_abs_w <= 28 && w_exp_[c] > -6) {
            for (size_t j = 0; j < kFeatDim; ++j) {
                w_[c][j] = clamp_i8(static_cast<int32_t>(w_[c][j]) << 1);
            }
            --w_exp_[c];
        }
    }
    batch_count_ = 0;
}

bool OnDeviceLearner::observe_feedback(const hdc::Hypervector2048& hv,
                                       AgentClass target,
                                       bool positive) {
    const size_t t_idx = static_cast<size_t>(target);
    if (t_idx >= kClasses) return false;

    int8_t feat[kFeatDim];
    project_hv_to_i8(hv, feat);
    const RouterPrediction pred = predict(hv);

    // 1. Update TinyTrain Few-Shot Prototype centroid on positive feedback
    if (positive) {
        if (proto_cnt_[t_idx] < 10000U) {
            for (size_t j = 0; j < kFeatDim; ++j) {
                proto_sum_[t_idx][j] += static_cast<int32_t>(feat[j]);
            }
            ++proto_cnt_[t_idx];
        }
    }

    // 2. Dynamic sparse error-magnitude pruning (FQT Sec. III-B)
    const float desired_p = positive ? 1.0f : 0.0f;
    const float target_err = std::fabs(desired_p - pred.probs[t_idx]);
    if (target_err < kSparseErrGate && total_updates_ >= 8U) {
        ++sparse_skips_;
        return true;
    }

    // 3. Accumulate quantized cross-entropy gradients in RAM (batch size independent!)
    for (size_t c = 0; c < kClasses; ++c) {
        const float err = (positive ? ((c == t_idx) ? 1.0f : 0.0f) - pred.probs[c]
                                    : ((c == t_idx) ? -0.8f : (0.16f)));
        const int32_t err_q = static_cast<int32_t>(std::lrintf(err * 64.0f));
        for (size_t j = 0; j < kFeatDim; ++j) {
            grad_acc_[c][j] += err_q * static_cast<int32_t>(feat[j]);
        }
        grad_b_acc_[c] += err_q;
    }

    ++total_updates_;
    ++batch_count_;
    if (batch_count_ >= kBatchSize) {
        commit_fqt_minibatch();
        if (!save_path_.empty()) {
            save_to_disk();
        }
    }
    return true;
}

std::string OnDeviceLearner::export_fedavg_json() const {
    std::string out;
    out.reserve(2560);
    out += "{\"v\":1,\"updates\":";
    out += std::to_string(total_updates_);
    out += ",\"w\":[";
    for (size_t i = 0; i < kClasses * kFeatDim; ++i) {
        if (i > 0) out.push_back(',');
        out += std::to_string(static_cast<int>(w_[i / kFeatDim][i % kFeatDim]));
    }
    out += "],\"b\":[";
    for (size_t c = 0; c < kClasses; ++c) {
        if (c > 0) out.push_back(',');
        out += std::to_string(static_cast<int>(b_[c]));
    }
    out += "],\"exp\":[";
    for (size_t c = 0; c < kClasses; ++c) {
        if (c > 0) out.push_back(',');
        out += std::to_string(static_cast<int>(w_exp_[c]));
    }
    out += "],\"pcnt\":[";
    for (size_t c = 0; c < kClasses; ++c) {
        if (c > 0) out.push_back(',');
        out += std::to_string(proto_cnt_[c]);
    }
    out += "]}";
    return out;
}

bool OnDeviceLearner::merge_fedavg_json(const std::string& json_str, float peer_weight) {
    if (peer_weight < 0.0f) peer_weight = 0.0f;
    if (peer_weight > 1.0f) peer_weight = 1.0f;
    const float keep = 1.0f - peer_weight;

    int32_t peer_w[kClasses * kFeatDim]{};
    int32_t peer_b[kClasses]{};
    int32_t peer_exp[kClasses]{};

    if (!parse_json_int_array(json_str, "w", peer_w, kClasses * kFeatDim) ||
        !parse_json_int_array(json_str, "b", peer_b, kClasses) ||
        !parse_json_int_array(json_str, "exp", peer_exp, kClasses)) {
        return false;
    }

    for (size_t c = 0; c < kClasses; ++c) {
        const float p_scale = tin_tin_scale(clamp_i8(peer_exp[c]));
        const float l_scale = tin_tin_scale(w_exp_[c]);
        const float eff_scale = std::max(l_scale, p_scale);
        const float l_ratio = l_scale / eff_scale;
        const float p_ratio = p_scale / eff_scale;
        for (size_t j = 0; j < kFeatDim; ++j) {
            const float avg = keep * (static_cast<float>(w_[c][j]) * l_ratio) +
                              peer_weight * (static_cast<float>(peer_w[c * kFeatDim + j]) * p_ratio);
            w_[c][j] = clamp_i8(static_cast<int32_t>(std::lrintf(avg)));
        }
        const float avg_b = keep * static_cast<float>(b_[c]) +
                            peer_weight * static_cast<float>(peer_b[c]);
        b_[c] = clamp_i8(static_cast<int32_t>(std::lrintf(avg_b)));
        if (peer_exp[c] > w_exp_[c]) {
            w_exp_[c] = clamp_i8(peer_exp[c]);
        }
    }

    ++fedavg_rounds_;
    if (!save_path_.empty()) {
        save_to_disk();
    }
    return true;
}

bool OnDeviceLearner::save_to_disk() const {
    PersistedState st{};
    st.magic = kLearnerMagic;
    std::memcpy(st.w, w_, sizeof(w_));
    std::memcpy(st.b, b_, sizeof(b_));
    std::memcpy(st.w_exp, w_exp_, sizeof(w_exp_));
    std::memcpy(st.proto_sum, proto_sum_, sizeof(proto_sum_));
    std::memcpy(st.proto_cnt, proto_cnt_, sizeof(proto_cnt_));
    st.total_updates = total_updates_;
    st.sparse_skips  = sparse_skips_;
    st.fedavg_rounds = fedavg_rounds_;
    st.crc32 = crc32_ieee(reinterpret_cast<const uint8_t*>(&st) + 8, sizeof(st) - 8);

    const std::string tmp = save_path_ + ".tmp";
    FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    const bool ok = (std::fwrite(&st, 1, sizeof(st), fp) == sizeof(st));
    std::fclose(fp);
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    std::remove(save_path_.c_str());
    return std::rename(tmp.c_str(), save_path_.c_str()) == 0;
}

bool OnDeviceLearner::load_from_disk() {
    FILE* fp = std::fopen(save_path_.c_str(), "rb");
    if (!fp) return false;
    PersistedState st{};
    const bool ok = (std::fread(&st, 1, sizeof(st), fp) == sizeof(st));
    std::fclose(fp);
    if (!ok || st.magic != kLearnerMagic) return false;
    const uint32_t expected = crc32_ieee(reinterpret_cast<const uint8_t*>(&st) + 8, sizeof(st) - 8);
    if (expected != st.crc32) return false;

    std::memcpy(w_, st.w, sizeof(w_));
    std::memcpy(b_, st.b, sizeof(b_));
    std::memcpy(w_exp_, st.w_exp, sizeof(w_exp_));
    std::memcpy(proto_sum_, st.proto_sum, sizeof(proto_sum_));
    std::memcpy(proto_cnt_, st.proto_cnt, sizeof(proto_cnt_));
    total_updates_ = st.total_updates;
    sparse_skips_  = st.sparse_skips;
    fedavg_rounds_ = st.fedavg_rounds;
    return true;
}

LearnerStats OnDeviceLearner::stats() const noexcept {
    LearnerStats st;
    st.total_updates = total_updates_;
    st.sparse_skips  = sparse_skips_;
    st.fedavg_rounds = fedavg_rounds_;
    st.ram_bytes     = sizeof(*this);
    for (size_t c = 0; c < kClasses; ++c) {
        st.proto_counts[c] = proto_cnt_[c];
    }
    return st;
}

}  // namespace odl
