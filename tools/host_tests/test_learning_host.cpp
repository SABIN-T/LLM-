#include "hdc_encoder.hpp"
#include "on_device_learner.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

void test_online_fqt_protonet_and_fedavg() {
    std::printf("[TEST] OnDeviceLearner: FQT + Tin-Tin + TinyTrain ProtoNet + FedAvg...\n");
    hdc::HybridBscEncoder enc;
    odl::OnDeviceLearner node_a, node_b;
    const std::string path_a = "test_learner_a.bin";
    const std::string path_b = "test_learner_b.bin";
    std::remove(path_a.c_str());
    std::remove(path_b.c_str());
    EXPECT_TRUE(node_a.init(path_a));
    EXPECT_TRUE(node_b.init(path_b));

    const char* math_qs[] = {
        "solve 25 plus 40", "calculate force for 5 kg mass", "compute 15 percent of 200", "what if frequency doubles"
    };
    const char* chat_qs[] = {
        "hi how are you today", "hello good morning friend", "tell me a funny joke", "feeling tired and stressed"
    };

    for (int r = 0; r < 3; ++r) {
        for (const char* q : math_qs) {
            hdc::Hypervector2048 hv;
            enc.encode(q, hv);
            EXPECT_TRUE(node_a.observe_feedback(hv, odl::AgentClass::ProblemWhatIf, true));
        }
        for (const char* q : chat_qs) {
            hdc::Hypervector2048 hv;
            enc.encode(q, hv);
            EXPECT_TRUE(node_b.observe_feedback(hv, odl::AgentClass::DailyFriend, true));
        }
    }

    hdc::Hypervector2048 q_math, q_chat;
    enc.encode("calculate force for 5 kg mass", q_math);
    enc.encode("hi how are you today", q_chat);
    EXPECT_TRUE(node_a.predict(q_math).agent == odl::AgentClass::ProblemWhatIf);
    EXPECT_TRUE(node_b.predict(q_chat).agent == odl::AgentClass::DailyFriend);

    // Privacy-preserving FedAvg merge across two devices without sharing raw queries
    const std::string pkt_b = node_b.export_fedavg_json();
    EXPECT_TRUE(pkt_b.find("force") == std::string::npos);
    EXPECT_TRUE(pkt_b.find("tired") == std::string::npos);
    EXPECT_TRUE(node_a.merge_fedavg_json(pkt_b, 0.5f));
    EXPECT_TRUE(node_a.stats().fedavg_rounds == 1U);
    EXPECT_TRUE(node_a.stats().ram_bytes < 8192U);

    // Reload persistence verification
    odl::OnDeviceLearner reloaded;
    EXPECT_TRUE(reloaded.init(path_a));
    EXPECT_TRUE(reloaded.stats().fedavg_rounds == 1U);

    std::remove(path_a.c_str());
    std::remove(path_b.c_str());
}

}  // namespace

int main() {
    test_online_fqt_protonet_and_fedavg();
    if (g_failures == 0) {
        std::printf("\nALL ON-DEVICE LEARNING TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nON-DEVICE LEARNING TESTS FAILED (%d failures).\n", g_failures);
    return 1;
}
