#include "hdc_memory_store.hpp"
#include "tiny_llm.h"
#include "tiny_llm_format.h"
#include "tiny_llm_simd.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

uint16_t f32_to_f16_simple(float val) {
    union { float f; uint32_t u; } v;
    v.f = val;
    const uint32_t sign = (v.u >> 16) & 0x8000U;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = (v.u >> 13) & 0x03FFU;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

// Write a small valid deterministic `.tllm` binary (Q4_0 or Q8_0) for unit tests.
bool write_synthetic_tllm(const std::string& path, uint32_t quant_type) {
    constexpr uint32_t dim        = 64;
    constexpr uint32_t hidden_dim = 128;
    constexpr uint32_t n_layers   = 2;
    constexpr uint32_t n_heads    = 4;
    constexpr uint32_t n_kv_heads = 2;
    constexpr uint32_t vocab_size = 128;
    constexpr uint32_t max_seq    = 64;
    const uint32_t kv_dim         = n_kv_heads * (dim / n_heads);

    // Build tokenizer blob: 6 specials + 95 printable ASCII + '\n' + synthetic merges
    std::vector<std::string> pieces(vocab_size);
    std::vector<float> scores(vocab_size, -1000.0f);
    const char* specials[6] = {"<|pad|>", "<|bos|>", "<|eos|>", "<|facts|>", "<|q|>", "<|a|>"};
    for (int i = 0; i < 6; ++i) {
        pieces[i] = specials[i];
        scores[i] = -1e6f;
    }
    for (int i = 0; i < 95; ++i) {
        pieces[6 + i] = std::string(1, static_cast<char>(32 + i));
        scores[6 + i] = -500.0f;
    }
    pieces[101] = "\n";
    scores[101] = -500.0f;
    // Add a few multi-char BPE merges to test greedy merging
    pieces[102] = "th";    scores[102] = -1.0f;
    pieces[103] = "the";   scores[103] = -2.0f;
    pieces[104] = "wi";    scores[104] = -3.0f;
    pieces[105] = "wifi";  scores[105] = -4.0f;
    for (uint32_t i = 106; i < vocab_size; ++i) {
        pieces[i] = "tok" + std::to_string(i);
        scores[i] = -100.0f - static_cast<float>(i);
    }

    uint32_t max_tok_len = 0;
    for (const auto& s : pieces) {
        if (s.size() > max_tok_len) max_tok_len = static_cast<uint32_t>(s.size());
    }

    std::vector<uint8_t> tok_blob;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) tok_blob.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFF));
    };
    auto push_u16 = [&](uint16_t v) {
        tok_blob.push_back(static_cast<uint8_t>(v & 0xFF));
        tok_blob.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    };
    auto push_f32 = [&](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        push_u32(u);
    };

    push_u32(max_tok_len);
    for (uint32_t s = 0; s < 6; ++s) push_u32(s);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        push_f32(scores[i]);
        push_u16(static_cast<uint16_t>(pieces[i].size()));
        for (char c : pieces[i]) tok_blob.push_back(static_cast<uint8_t>(c));
    }
    while ((64 + tok_blob.size()) % 16 != 0) tok_blob.push_back(0);

    TllmHeader hdr{};
    hdr.magic            = TLLM_MAGIC;
    hdr.version          = TLLM_VERSION;
    hdr.quant_type       = quant_type;
    hdr.group_size       = TLLM_GROUP_SIZE;
    hdr.dim              = dim;
    hdr.hidden_dim       = hidden_dim;
    hdr.n_layers         = n_layers;
    hdr.n_heads          = n_heads;
    hdr.n_kv_heads       = n_kv_heads;
    hdr.vocab_size       = vocab_size;
    hdr.max_seq_len      = max_seq;
    hdr.flags            = TLLM_FLAG_TIED_EMB;
    hdr.rope_theta       = 10000.0f;
    hdr.rms_eps          = 1e-5f;
    hdr.tokenizer_offset = 64;
    hdr.weights_offset   = static_cast<uint32_t>(64 + tok_blob.size());

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tok_blob.data()), static_cast<std::streamsize>(tok_blob.size()));

    // FP32 RMSNorm weights = 1.0
    std::vector<float> ones(dim, 1.0f);
    for (uint32_t i = 0; i < n_layers * 2 + 1; ++i) {
        ofs.write(reinterpret_cast<const char*>(ones.data()), static_cast<std::streamsize>(dim * sizeof(float)));
    }

    uint32_t rng = 0xCAFEBABEU;
    auto next_rng = [&]() -> uint32_t {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };

    auto write_mat = [&](uint32_t rows, uint32_t cols) {
        const uint32_t blocks = (rows * cols) / TLLM_GROUP_SIZE;
        const uint16_t s16 = f32_to_f16_simple(0.03f);
        uint8_t shdr[2] = {static_cast<uint8_t>(s16 & 0xFF), static_cast<uint8_t>(s16 >> 8)};
        for (uint32_t b = 0; b < blocks; ++b) {
            ofs.write(reinterpret_cast<const char*>(shdr), 2);
            if (quant_type == TLLM_QUANT_Q4_0) {
                uint8_t buf[16];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q0 = static_cast<uint8_t>((next_rng() % 13) + 2);  // [-6..+6] + 8
                    const uint8_t q1 = static_cast<uint8_t>((next_rng() % 13) + 2);
                    buf[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
                ofs.write(reinterpret_cast<const char*>(buf), 16);
            } else {
                int8_t buf[32];
                for (int j = 0; j < 32; ++j) {
                    buf[j] = static_cast<int8_t>((static_cast<int>(next_rng() % 121)) - 60);
                }
                ofs.write(reinterpret_cast<const char*>(buf), 32);
            }
        }
    };

    write_mat(vocab_size, dim);  // tok_embeddings
    for (uint32_t l = 0; l < n_layers; ++l) {
        write_mat(dim, dim);        // wq
        write_mat(kv_dim, dim);     // wk
        write_mat(kv_dim, dim);     // wv
        write_mat(dim, dim);        // wo
        write_mat(hidden_dim, dim); // w1
        write_mat(hidden_dim, dim); // w3
        write_mat(dim, hidden_dim); // w2
    }
    return ofs.good();
}

void test_simd_and_quant_primitives() {
    std::printf("[TEST] FP16 conversion, Q4_0/Q8_0 unpack, and grouped INT8 dot product...\n");

    const float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, 0.03125f, -3.25f};
    for (float v : vals) {
        const float back = tllm_f16_to_f32(f32_to_f16_simple(v));
        EXPECT_TRUE(std::fabs(v - back) < 1e-3f);
    }

    alignas(16) int8_t a[64], b[64];
    int32_t dots[2] = {0, 0};
    int32_t ref0 = 0, ref1 = 0;
    for (int i = 0; i < 64; ++i) {
        a[i] = static_cast<int8_t>((i % 15) - 7);
        b[i] = static_cast<int8_t>(((i * 7) % 127) - 63);
        if (i < 32) ref0 += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
        else        ref1 += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    tiny_llm_dot_s8_grouped(a, b, dots, 2);
    EXPECT_TRUE(dots[0] == ref0);
    EXPECT_TRUE(dots[1] == ref1);
}

void test_batched_vs_sequential_prefill(uint32_t quant_type, const char* label) {
    std::printf("[TEST] %s runtime: tokenizer round-trip + batched vs sequential prefill parity...\n", label);
    const std::string path = std::string("test_model_") + label + ".tllm";
    EXPECT_TRUE(write_synthetic_tllm(path, quant_type));

    TinyLlmConfig cfg = tiny_llm_default_config();
    cfg.model_path = path.c_str();
    cfg.max_prefill_batch = 8;  // Forces multi-chunk batched prefill on a >8 token prompt!
    cfg.tile_rows = 16;

    TinyLlmHandle* h = nullptr;
    EXPECT_TRUE(tiny_llm_init(&h, &cfg));
    if (!h) return;

    const char* prompt = "<|facts|>\n- the wifi code\n<|q|>the wifi?\n<|a|>";
    int32_t ids[64];
    const size_t n_tok = tiny_llm_encode(h, prompt, ids, 64, true);
    EXPECT_TRUE(n_tok > 10 && n_tok < 60);
    EXPECT_TRUE(ids[0] == TLLM_SPEC_BOS);
    EXPECT_TRUE(ids[1] == TLLM_SPEC_FACTS);

    const uint32_t V = tiny_llm_get_header(h)->vocab_size;
    std::vector<float> logits_seq(V), logits_batched(V);

    EXPECT_TRUE(tiny_llm_prefill_logits(h, ids, n_tok, false, logits_seq.data()));
    EXPECT_TRUE(tiny_llm_prefill_logits(h, ids, n_tok, true,  logits_batched.data()));

    float max_diff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        const float d = std::fabs(logits_seq[i] - logits_batched[i]);
        if (d > max_diff) max_diff = d;
    }
    std::printf("       %s Batched vs Sequential prefill max |logit diff| = %.6g (n_tok=%zu)\n",
                label, max_diff, n_tok);
    EXPECT_TRUE(max_diff < 1e-4f);

    tiny_llm_free(h);
    std::remove(path.c_str());
}

void test_end_to_end_stage1_plus_stage2_rag() {
    std::printf("[TEST] End-to-End Stage 1 (HDC Memory) -> Stage 2 (TinyLLM) RAG pipeline...\n");
    const std::string path = "test_rag_q4.tllm";
    EXPECT_TRUE(write_synthetic_tllm(path, TLLM_QUANT_Q4_0));

    hdc::StoreConfig scfg;
    scfg.max_facts = 32;
    scfg.wal_path = "";
    hdc::HdcMemoryStore store(scfg);
    EXPECT_TRUE(store.init());
    EXPECT_TRUE(store.add_fact("wifi", "The workshop Wi-Fi password is BlueTiger42."));
    EXPECT_TRUE(store.add_fact("dog", "My dog is named Cooper."));

    const auto hits = store.query("workshop wifi password", 2);
    EXPECT_TRUE(!hits.empty() && hits[0].id == "wifi");

    const char* fact_ptrs[2] = {hits[0].text.c_str(), hits[1].text.c_str()};
    char prompt[512];
    const size_t plen = tiny_llm_build_rag_prompt(
        fact_ptrs, 2, "What is the workshop wifi password?", prompt, sizeof(prompt));
    EXPECT_TRUE(plen > 0);

    TinyLlmConfig cfg = tiny_llm_default_config();
    cfg.model_path = path.c_str();
    TinyLlmHandle* h = nullptr;
    EXPECT_TRUE(tiny_llm_init(&h, &cfg));

    TinyLlmGenParams gp = tiny_llm_default_gen_params();
    gp.max_new_tokens = 12;
    gp.temperature = 0.0f;
    char out_text[256];
    TinyLlmStats st{};
    int callback_count = 0;
    auto cb = [](const char*, int32_t, void* u) -> bool {
        ++(*static_cast<int*>(u));
        return true;
    };

    EXPECT_TRUE(tiny_llm_generate(h, prompt, &gp, cb, &callback_count, out_text, sizeof(out_text), &st));
    EXPECT_TRUE(st.prompt_tokens > 0);
    EXPECT_TRUE(callback_count == static_cast<int>(st.generated_tokens));
    std::printf("       RAG pipeline ok: prompt_tok=%u gen_tok=%u ttft=%.2f ms psram=%.1f KB\n",
                st.prompt_tokens, st.generated_tokens, st.ttft_ms,
                static_cast<double>(st.psram_used_bytes) / 1024.0);

    tiny_llm_free(h);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    test_simd_and_quant_primitives();
    test_batched_vs_sequential_prefill(TLLM_QUANT_Q4_0, "Q4_0");
    test_batched_vs_sequential_prefill(TLLM_QUANT_Q8_0, "Q8_0");
    test_end_to_end_stage1_plus_stage2_rag();

    if (g_failures == 0) {
        std::printf("\nALL STAGE 2 TINYLLM + RAG TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nSTAGE 2 TESTS FAILED (%d failures).\n", g_failures);
    return 1;
}
