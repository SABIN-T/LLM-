#include "hdc_memory_store.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        if ((a) != (b)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b); \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

uint16_t naive_hamming(const hdc::Hypervector2048& a, const hdc::Hypervector2048& b) {
    uint16_t dist = 0;
    for (size_t bit = 0; bit < hdc::kDimBits; ++bit) {
        if (a.get_bit(bit) != b.get_bit(bit)) {
            ++dist;
        }
    }
    return dist;
}

void test_bsc_algebra_and_harley_seal() {
    std::printf("[TEST] BSC algebra, quasi-orthogonality, and Harley-Seal popcount...\n");

    // 1. Verify Harley-Seal hamming_distance matches bit-by-bit reference across 500 pairs
    double sum_dist = 0.0;
    double sum_sq   = 0.0;
    constexpr int kPairs = 500;
    for (int i = 0; i < kPairs; ++i) {
        hdc::Hypervector2048 a, b;
        hdc::rematerialize_hv(0x10000ULL + static_cast<uint64_t>(i) * 2ULL, a);
        hdc::rematerialize_hv(0x10000ULL + static_cast<uint64_t>(i) * 2ULL + 1ULL, b);
        const uint16_t fast_d  = hdc::hamming_distance(a, b);
        const uint16_t naive_d = naive_hamming(a, b);
        EXPECT_EQ(fast_d, naive_d);
        EXPECT_EQ(hdc::hamming_distance(a, a), 0U);
        sum_dist += static_cast<double>(fast_d);
        sum_sq   += static_cast<double>(fast_d) * static_cast<double>(fast_d);
    }

    const double mean = sum_dist / kPairs;
    const double var  = (sum_sq / kPairs) - (mean * mean);
    const double stddev = std::sqrt(var);
    std::printf("       Quasi-orthogonality (D=2048): mean=%.2f (ideal 1024), std=%.2f (ideal 22.63)\n",
                mean, stddev);
    EXPECT_TRUE(std::fabs(mean - 1024.0) < 10.0);
    EXPECT_TRUE(stddev > 18.0 && stddev < 28.0);

    // 2. XOR binding is self-inverse & preserves structured similarity
    hdc::Hypervector2048 a, b, c, ab, unbound;
    hdc::rematerialize_hv(101, a);
    hdc::rematerialize_hv(202, b);
    hdc::rematerialize_hv(303, c);
    hdc::bind_xor(a, b, ab);
    hdc::bind_xor(ab, b, unbound);
    EXPECT_TRUE(a == unbound);

    // 3. Cyclic bit-shift permutation invertibility + aliasing safety
    const size_t shifts[] = {0, 1, 2, 7, 15, 31, 32, 33, 64, 513, 2047};
    for (size_t s : shifts) {
        hdc::Hypervector2048 r, inv, in_place = a;
        hdc::permute_rotl(a, s, r);
        hdc::permute_rotr(r, s, inv);
        EXPECT_TRUE(inv == a);

        hdc::permute_rotl(in_place, s, in_place);
        EXPECT_TRUE(in_place == r);
        if (s > 0) {
            // Permuted HV must be quasi-orthogonal to original
            const uint16_t d = hdc::hamming_distance(a, r);
            EXPECT_TRUE(d > 900 && d < 1148);
        }
    }

    // 4. Majority bundling preserves unstructured similarity & deterministic tie-breaking
    hdc::MajorityAccumulator acc;
    acc.add(a, 1);
    acc.add(b, 1);  // Even count -> exact zero ties exist!
    hdc::Hypervector2048 tie, bundled1, bundled2;
    hdc::rematerialize_hv(999, tie);
    acc.finalize(bundled1, tie);
    acc.finalize(bundled2, tie);
    EXPECT_TRUE(bundled1 == bundled2);
    EXPECT_TRUE(hdc::hamming_to_similarity(hdc::hamming_distance(bundled1, a)) > 0.35f);
    EXPECT_TRUE(hdc::hamming_to_similarity(hdc::hamming_distance(bundled1, b)) > 0.35f);
    EXPECT_TRUE(std::fabs(hdc::hamming_to_similarity(hdc::hamming_distance(bundled1, c))) < 0.10f);
}

void test_crud_and_persistence() {
    std::printf("[TEST] CRUD API, WAL replay, crash tail recovery, and compaction...\n");
    const std::string wal_file = "test_stage1_facts.wal";
    std::remove(wal_file.c_str());

    {
        hdc::StoreConfig cfg;
        cfg.max_facts = 64;
        cfg.wal_path = wal_file;
        cfg.auto_compact_min_dead = 1000;  // Disable auto-compact temporarily so we test manual compact

        hdc::HdcMemoryStore store(cfg);
        EXPECT_TRUE(store.init());
        EXPECT_TRUE(store.add_fact("id1", "The garage door PIN code is 7842."));
        EXPECT_TRUE(store.add_fact("id2", "Alice's birthday is October 14."));
        EXPECT_TRUE(store.add_fact("id3", "Backup battery lasts 12 hours."));
        EXPECT_EQ(store.list_facts().size(), 3U);

        // Update existing ID in place
        EXPECT_TRUE(store.add_fact("id1", "The garage door PIN code is 9910."));
        auto f1 = store.get_fact("id1");
        EXPECT_TRUE(f1.has_value());
        EXPECT_EQ(f1->text, "The garage door PIN code is 9910.");
        EXPECT_EQ(store.list_facts().size(), 3U);

        // Delete middle element (tests O(1) swap-remove)
        EXPECT_TRUE(store.delete_fact("id2"));
        EXPECT_TRUE(!store.delete_fact("id2"));
        EXPECT_EQ(store.list_facts().size(), 2U);
    }

    // Simulate power failure mid-write by appending 27 corrupted bytes to the WAL tail
    {
        std::ofstream ofs(wal_file, std::ios::binary | std::ios::app);
        const char corrupt_tail[27] = "HDC1\x01\x00\x10\x00CORRUPTED_TAIL!!";
        ofs.write(corrupt_tail, sizeof(corrupt_tail));
    }

    // Reload store from corrupted WAL -> must recover cleanly with id1 (updated) + id3 intact!
    {
        hdc::StoreConfig cfg;
        cfg.max_facts = 64;
        cfg.wal_path = wal_file;
        hdc::HdcMemoryStore reloaded(cfg);
        EXPECT_TRUE(reloaded.init());
        EXPECT_EQ(reloaded.list_facts().size(), 2U);

        auto f1 = reloaded.get_fact("id1");
        auto f2 = reloaded.get_fact("id2");
        auto f3 = reloaded.get_fact("id3");
        EXPECT_TRUE(f1.has_value() && f1->text == "The garage door PIN code is 9910.");
        EXPECT_TRUE(!f2.has_value());
        EXPECT_TRUE(f3.has_value() && f3->text == "Backup battery lasts 12 hours.");

        const size_t size_before = reloaded.stats().wal_file_bytes;
        EXPECT_TRUE(reloaded.compact());
        const size_t size_after = reloaded.stats().wal_file_bytes;
        std::printf("       WAL compaction: %zu bytes -> %zu bytes\n", size_before, size_after);
        EXPECT_TRUE(size_after < size_before);
        EXPECT_EQ(reloaded.stats().wal_tombstones, 0U);
    }

    // Verify compacted WAL reloads identically
    {
        hdc::StoreConfig cfg;
        cfg.max_facts = 64;
        cfg.wal_path = wal_file;
        hdc::HdcMemoryStore reloaded2(cfg);
        EXPECT_TRUE(reloaded2.init());
        EXPECT_EQ(reloaded2.list_facts().size(), 2U);
        EXPECT_TRUE(reloaded2.get_fact("id1").has_value());
        EXPECT_TRUE(reloaded2.get_fact("id3").has_value());
    }

    std::remove(wal_file.c_str());
}

void test_retrieval_accuracy_and_benchmark() {
    std::printf("[TEST] Realistic Q&A Retrieval Recall@1 / Recall@3 (incl. ASR typos)...\n");

    struct FactCase { const char* id; const char* text; };
    struct QueryCase { const char* query; const char* expected_id; };

    const FactCase facts[] = {
        {"wifi",     "The workshop Wi-Fi password is BlueTiger42."},
        {"dog",      "My golden retriever dog is named Cooper and loves tennis balls."},
        {"dentist",  "The dentist appointment is scheduled for Thursday at 3 PM."},
        {"esp32",    "The ESP32-S3 board has 8 MB octal PSRAM and 16 MB flash."},
        {"coffee",   "Espresso beans are stored in the top left kitchen cabinet."},
        {"car",      "The Honda Civic oil change is due at 65000 miles."},
        {"gate",     "The front gate security code is 4419."},
        {"doctor",   "Dr. Patel's clinic phone number is 555-0194."},
        {"router",   "The home router admin IP address is 192.168.1.1."},
        {"plants",   "Water the balcony tomato plants every Tuesday and Friday morning."},
        {"flight",   "Flight UA402 to Seattle departs from Terminal B at 8:15 AM."},
        {"keys",     "The spare house keys are hidden inside the blue ceramic pot."},
        {"allergy",  "Sarah is severely allergic to peanuts and shellfish."},
        {"thermo",   "Set the living room thermostat to 21 degrees Celsius at night."},
        {"printer",  "The 3D printer uses 1.75 mm PLA filament at 205 degrees nozzle temp."},
        {"trash",    "Recycling and trash pickup happens every Wednesday morning."},
        {"gym",      "The gym locker combination is 14 right 28 left 7 right."},
        {"meds",     "Take vitamin D3 supplement with breakfast every morning."},
        {"bike",     "Tire pressure for the mountain bike should be 35 PSI."},
        {"meeting",  "Weekly engineering standup starts Monday at 9:30 AM."}
    };

    // Include natural phrasings, plurals, and ASR-style typos!
    const QueryCase queries[] = {
        {"What is the workshop wifi passwrd?",               "wifi"},
        {"What is my dogs name?",                            "dog"},
        {"When is my dentist apointment?",                   "dentist"},
        {"How much PSRAM does the ESP32 board have?",        "esp32"},
        {"Where are the espresso coffee beans kept?",        "coffee"},
        {"When is the Honda Civic oil change due?",          "car"},
        {"What is the front gate code?",                     "gate"},
        {"What is Dr Patel clinic phone number?",            "doctor"},
        {"What is the router admin IP address?",             "router"},
        {"When should I water the tomato plants?",           "plants"},
        {"What time does flight UA402 to Seattle depart?",   "flight"},
        {"Where are the spare house keys hidden?",           "keys"},
        {"What food is Sarah allergic to?",                  "allergy"},
        {"What temperature for the living room thermostat?", "thermo"},
        {"What nozzle temp does the 3D printer use for PLA?","printer"},
        {"Which day is recycling and trash pickup?",         "trash"},
        {"What is my gym locker combination?",               "gym"},
        {"When should I take vitamin D3?",                   "meds"},
        {"What tire pressure for the mountain bike?",        "bike"},
        {"When does the weekly engineering standup start?",  "meeting"}
    };

    hdc::StoreConfig cfg;
    cfg.max_facts = 2000;
    cfg.wal_path = "";  // RAM-only
    hdc::HdcMemoryStore store(cfg);
    EXPECT_TRUE(store.init());

    for (const auto& f : facts) {
        EXPECT_TRUE(store.add_fact(f.id, f.text));
    }

    int recall1 = 0;
    int recall3 = 0;
    constexpr int total_q = static_cast<int>(sizeof(queries) / sizeof(queries[0]));

    for (const auto& q : queries) {
        const auto res = store.query(q.query, 3);
        bool hit1 = (!res.empty() && res[0].id == q.expected_id);
        bool hit3 = false;
        for (const auto& r : res) {
            if (r.id == q.expected_id) hit3 = true;
        }
        if (hit1) ++recall1;
        if (hit3) ++recall3;
        if (!hit1) {
            std::printf("       [MISS@1] q='%s' expected=%s got=%s (sim=%.3f)\n",
                        q.query, q.expected_id,
                        res.empty() ? "NONE" : res[0].id.c_str(),
                        res.empty() ? -1.0f : res[0].similarity);
        }
    }

    std::printf("       20-fact Q&A Recall@1 = %d/%d (%.1f%%), Recall@3 = %d/%d (%.1f%%)\n",
                recall1, total_q, 100.0 * recall1 / total_q,
                recall3, total_q, 100.0 * recall3 / total_q);
    EXPECT_TRUE(recall1 >= 18);  // >= 90% Recall@1
    EXPECT_EQ(recall3, total_q); // 100% Recall@3

    // Scale to 2,000 facts (1,980 distractors + 20 target facts) and measure Recall + scan speed!
    const auto t_add_start = std::chrono::steady_clock::now();
    for (int i = 0; i < 1980; ++i) {
        store.add_fact(
            "bg_" + std::to_string(i),
            "Telemetry log entry " + std::to_string(i) + " from sector " +
                std::to_string(i % 40) + " voltage nominal battery steady.");
    }
    const auto t_add_end = std::chrono::steady_clock::now();

    int recall1_2k = 0;
    int recall3_2k = 0;
    const auto t_q_start = std::chrono::steady_clock::now();
    for (const auto& q : queries) {
        const auto res = store.query(q.query, 3);
        if (!res.empty() && res[0].id == q.expected_id) ++recall1_2k;
        for (const auto& r : res) {
            if (r.id == q.expected_id) {
                ++recall3_2k;
                break;
            }
        }
    }
    const auto t_q_end = std::chrono::steady_clock::now();

    const double encode_us = std::chrono::duration<double, std::micro>(t_add_end - t_add_start).count() / 1980.0;
    const double query_us  = std::chrono::duration<double, std::micro>(t_q_end - t_q_start).count() / total_q;
    const auto st = store.stats();

    std::printf("       2,000-fact Scale Recall@1 = %d/%d, Recall@3 = %d/%d\n",
                recall1_2k, total_q, recall3_2k, total_q);
    std::printf("       Host Timing: encode=%.1f us/fact, 2,000-fact query=%.1f us\n",
                encode_us, query_us);
    std::printf("       Store RAM Footprint (2,000 facts): %.2f KB (vector pool: %.2f KB)\n",
                static_cast<double>(st.total_ram_bytes) / 1024.0,
                static_cast<double>(st.vector_bytes) / 1024.0);

    EXPECT_TRUE(recall1_2k >= 18);
    EXPECT_TRUE(recall3_2k >= 19);
    EXPECT_TRUE(st.total_ram_bytes < 1200 * 1024);  // Strictly under 1.2 MB PSRAM budget
}

void test_vsa_cognitive_extensions() {
    std::printf("[TEST] VSA Knowledge Graph, Multi-Hop, Analogy, Episodic Context & Bloom Gate...\n");
    hdc::StoreConfig cfg;
    cfg.max_facts = 64;
    cfg.wal_path = "";
    hdc::HdcMemoryStore store(cfg);
    EXPECT_TRUE(store.init());
    EXPECT_TRUE(store.add_fact("f1", "Force is measured in newtons."));
    EXPECT_TRUE(store.add_fact("f2", "Pressure is measured in pascals."));
    EXPECT_TRUE(store.add_fact("f3", "Oscillation is defined as repetitive motion about equilibrium."));
    EXPECT_TRUE(store.knowledge_graph().triple_count() >= 3U);

    const auto mh = store.knowledge_graph().multi_hop_reason("oscillation", 2);
    EXPECT_TRUE(mh.found && mh.answer.find("repetitive motion") != std::string::npos);

    const auto an = store.knowledge_graph().solve_analogy("force", "newtons", "pressure", store.encoder());
    EXPECT_TRUE(an.found && an.answer.find("pascals") != std::string::npos);

    EXPECT_TRUE(store.query_coverage("what is oscillation") > 0.5f);
    EXPECT_TRUE(store.query_coverage("quantum superstring xylophone") < 0.1f);

    hdc::EpisodicContextHv ctx;
    hdc::Hypervector2048 hv;
    store.encoder().encode("oscillation frequency", hv);
    ctx.update(hv);
    EXPECT_TRUE(ctx.has_context());
    const auto hits = store.query_smart_with_context("its definition", 2, &ctx.vector());
    EXPECT_TRUE(!hits.empty());
}

}  // namespace

int main() {
    test_bsc_algebra_and_harley_seal();
    test_crud_and_persistence();
    test_retrieval_accuracy_and_benchmark();
    test_vsa_cognitive_extensions();

    if (g_failures == 0) {
        std::printf("\nALL STAGE 1 HDC MEMORY LAYER TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nSTAGE 1 TESTS FAILED (%d failures).\n", g_failures);
    return 1;
}
