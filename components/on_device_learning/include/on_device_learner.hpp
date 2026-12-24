#pragma once

#include "hdc_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace odl {

/// Specialist Mentor Agent classes learned online on the ESP32-S3.
enum class AgentClass : uint8_t {
    DailyFriend        = 0,
    SyllabusStrategist = 1,
    TopicMentor        = 2,
    ProblemWhatIf      = 3,
    VisualDiagram      = 4,
    DirectLookup       = 5,
    Count              = 6
};

inline const char* agent_class_name(AgentClass c) noexcept {
    switch (c) {
        case AgentClass::DailyFriend:        return "Daily Friend Agent";
        case AgentClass::SyllabusStrategist: return "Syllabus Strategist Agent";
        case AgentClass::TopicMentor:        return "Topic Mentor Agent";
        case AgentClass::ProblemWhatIf:      return "Problem & What-If Agent";
        case AgentClass::VisualDiagram:      return "Visual & Diagram Agent";
        case AgentClass::DirectLookup:       return "Direct Lookup Agent";
        default:                             return "Topic Mentor Agent";
    }
}

/// 0-RAM bipolar popcount projection from a 2,048-bit BSC Hypervector to 64 signed INT8 features.
/// Each 32-bit word maps `(popcount(word) - 16) * 7` in `[-112, +112]`.
void project_hv_to_i8(const hdc::Hypervector2048& hv, int8_t out_feat[64]) noexcept;

struct RouterPrediction {
    AgentClass agent      = AgentClass::TopicMentor;
    float      confidence = 0.0f;
    std::array<float, 6> probs{};
};

struct LearnerStats {
    uint32_t total_updates = 0;
    uint32_t sparse_skips  = 0;
    uint32_t fedavg_rounds = 0;
    size_t   ram_bytes     = 0;
    std::array<uint32_t, 6> proto_counts{};
};

/// Unified < 6 KB On-Device Continual Adaptive Agent Router combining:
///   - TinyTrain Few-Shot Prototypes (kwon24c)
///   - Fully Quantized Training (FQT, arXiv:2407.10734v2): minibatch grad acc,
///     per-channel gradient standardization, dynamic error-magnitude sparse pruning
///   - Tin-Tin integer compound exponentiation rescaling (arXiv:2504.09405v1)
///   - MIT QAS channel scaling (arXiv:2206.15472v1)
///   - Privacy-preserving Classroom FedAvg export/merge (ACM GoodIT'21, 3462203.3475896)
class OnDeviceLearner {
public:
    static constexpr size_t kClasses   = static_cast<size_t>(AgentClass::Count);  // 6
    static constexpr size_t kFeatDim   = 64;
    static constexpr size_t kBatchSize = 4;

    OnDeviceLearner() noexcept;

    /// Load persisted CRC32 binary state from `save_path` (if present).
    bool init(const std::string& save_path = "/littlefs/agent_learner.bin");

    /// Predict specialist agent class & calibrated probability from a query hypervector.
    RouterPrediction predict(const hdc::Hypervector2048& hv) const noexcept;

    /// Observe student feedback (`positive = true` reinforces `target`; `false` pushes away).
    /// Applies ProtoNet update + FQT/Tin-Tin integer backward update & commits every 4 samples.
    bool observe_feedback(const hdc::Hypervector2048& hv,
                          AgentClass target,
                          bool positive = true);

    /// Export compact INT8 weights + prototypes as JSON for PIN-protected classroom FedAvg
    /// (zero raw student text or PII leaves the device!).
    std::string export_fedavg_json() const;

    /// Merge a peer device's FedAvg JSON packet using weighted averaging (`peer_weight` in [0,1]).
    bool merge_fedavg_json(const std::string& json_str, float peer_weight = 0.5f);

    /// Reset learner state to clean initialized defaults.
    void reset() noexcept;

    LearnerStats stats() const noexcept;

private:
    bool save_to_disk() const;
    bool load_from_disk();
    void commit_fqt_minibatch() noexcept;
    static uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept;

    std::string save_path_;

    /* FQT INT8 Linear Head + Tin-Tin per-class power-of-2 exponent scale */
    int8_t  w_[kClasses][kFeatDim]{};
    int8_t  b_[kClasses]{};
    int8_t  w_exp_[kClasses]{};        // Tin-Tin scale = 2^(w_exp[c]) / 128.0f

    /* FQT Minibatch Gradient Accumulator (RAM independent of batch size) */
    int32_t grad_acc_[kClasses][kFeatDim]{};
    int32_t grad_b_acc_[kClasses]{};
    float   grad_mean_[kClasses]{};
    float   grad_var_[kClasses]{};
    size_t  batch_count_ = 0;

    /* TinyTrain Few-Shot Prototype Centroids (kwon24c) */
    int32_t  proto_sum_[kClasses][kFeatDim]{};
    uint32_t proto_cnt_[kClasses]{};

    uint32_t total_updates_ = 0;
    uint32_t sparse_skips_  = 0;
    uint32_t fedavg_rounds_ = 0;
};

}  // namespace odl
