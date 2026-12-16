#include "hdc_memory_store.hpp"
#include "unity.h"

#include <cmath>
#include <cstdio>
#include <string>

TEST_CASE("BSC algebra: XOR self-inverse and cyclic permutation invertibility", "[hdc_ops]") {
    hdc::Hypervector2048 a, b, bound, unbound, rot, inv;
    hdc::rematerialize_hv(0x1111ULL, a);
    hdc::rematerialize_hv(0x2222ULL, b);

    hdc::bind_xor(a, b, bound);
    hdc::bind_xor(bound, b, unbound);
    TEST_ASSERT_TRUE(a == unbound);

    // Quasi-orthogonality check: random vectors should have Hamming dist near 1024 (+/- 120)
    const uint16_t d = hdc::hamming_distance(a, b);
    TEST_ASSERT_INT_WITHIN(120, 1024, d);

    const size_t shifts[] = {0, 1, 7, 31, 32, 33, 511, 2047};
    for (size_t s : shifts) {
        hdc::permute_rotl(a, s, rot);
        hdc::permute_rotr(rot, s, inv);
        TEST_ASSERT_TRUE(a == inv);
    }
}

TEST_CASE("HdcMemoryStore CRUD and semantic/noisy retrieval", "[hdc_store]") {
    hdc::StoreConfig cfg;
    cfg.max_facts = 64;
    cfg.wal_path = "";  // RAM-only for standalone Unity test without LittleFS mount

    hdc::HdcMemoryStore store(cfg);
    TEST_ASSERT_TRUE(store.init());

    TEST_ASSERT_TRUE(store.add_fact("wifi", "The workshop Wi-Fi password is BlueTiger42."));
    TEST_ASSERT_TRUE(store.add_fact("dog", "My golden retriever dog is named Cooper."));
    TEST_ASSERT_TRUE(store.add_fact("dentist", "The dentist appointment is on Thursday at 3 PM."));

    TEST_ASSERT_EQUAL_UINT32(3, store.list_facts().size());

    // Noisy ASR-like query ("passwrd", no hyphen in wifi)
    auto res = store.query("What is the workshop wifi passwrd?", 2);
    TEST_ASSERT_EQUAL_UINT32(2, res.size());
    TEST_ASSERT_EQUAL_STRING("wifi", res[0].id.c_str());
    TEST_ASSERT_TRUE(res[0].similarity > 0.15f);

    // Delete and verify gone
    TEST_ASSERT_TRUE(store.delete_fact("wifi"));
    TEST_ASSERT_FALSE(store.delete_fact("wifi"));
    TEST_ASSERT_EQUAL_UINT32(2, store.list_facts().size());
}
