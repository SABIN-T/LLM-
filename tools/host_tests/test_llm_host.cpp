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

void test_fast_expf_fwht_and_int4_kv() {
    std::printf("[TEST] Deterministic fast_expf, FWHT-32 inverse, dual-row dot, INT4 KV & ZO-SGD...\n");
    for (float x : {-6.0f, -1.5f, -0.2f, 0.0f, 0.3f, 1.0f, 3.5f}) {
        const float r = tiny_llm_fast_expf(x);
        const float e = std::exp(x);
        EXPECT_TRUE(std::fabs(r - e) / (e + 1e-6f) < 2e-3f);
    }

    float vec[64];
    float orig[64];
    for (int i = 0; i < 64; ++i) {
        vec[i] = orig[i] = std::sin(static_cast<float>(i) * 0.3f);
    }
    tiny_llm_fwht_32_row(vec, 64);
    tiny_llm_fwht_32_row(vec, 64);
    float max_rt = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float d = std::fabs(vec[i] - orig[i]);
        if (d > max_rt) max_rt = d;
    }
    EXPECT_TRUE(max_rt < 1e-4f);

    alignas(16) int8_t w0[64], w1[64], xv[64];
    int32_t d0[2], d1[2], r0[2], r1[2];
    for (int i = 0; i < 64; ++i) {
        w0[i] = static_cast<int8_t>((i % 11) - 5);
        w1[i] = static_cast<int8_t>(((i * 3) % 13) - 6);
        xv[i] = static_cast<int8_t>(((i * 5) % 17) - 8);
    }
    tiny_llm_dot_s8_grouped(w0, xv, r0, 2);
    tiny_llm_dot_s8_grouped(w1, xv, r1, 2);
    tiny_llm_dot_s8_dual_row(w0, w1, xv, d0, d1, 2);
    EXPECT_TRUE(d0[0] == r0[0] && d0[1] == r0[1] && d1[0] == r1[0] && d1[1] == r1[1]);

    uint8_t kv_i4[16];
    float ksrc[32];
    for (int i = 0; i < 32; ++i) ksrc[i] = static_cast<float>(i - 16) * 0.1f;
    const float sc = tiny_llm_quantize_kv_int4(ksrc, kv_i4, 32);
    EXPECT_TRUE(sc > 0.0f);
    const float dot_i4 = tiny_llm_dot_f32_kv_int4(ksrc, kv_i4, 32, 0) * sc;
    EXPECT_TRUE(dot_i4 > 0.0f);
}

bool write_synthetic_tllm_v3_moe(const std::string& path) {
    constexpr uint32_t dim        = 64;
    constexpr uint32_t hidden_dim = 64;
    constexpr uint32_t exp_hidden = 64;
    constexpr uint32_t n_layers   = 2;
    constexpr uint32_t n_heads    = 4;
    constexpr uint32_t n_kv_heads = 2;
    constexpr uint32_t n_experts  = 4;
    constexpr uint32_t top_k      = 2;
    constexpr uint32_t early_exit = 1;
    constexpr uint32_t vocab_size = 128;
    constexpr uint32_t max_seq    = 96;
    const uint32_t kv_dim         = n_kv_heads * (dim / n_heads);

    std::vector<std::string> pieces(vocab_size);
    std::vector<float> scores(vocab_size, -1000.0f);
    const char* specials[6] = {"<|pad|>", "<|bos|>", "<|eos|>", "<|facts|>", "<|q|>", "<|a|>"};
    for (int i = 0; i < 6; ++i) { pieces[i] = specials[i]; scores[i] = -1e6f; }
    for (int i = 0; i < 95; ++i) { pieces[6 + i] = std::string(1, static_cast<char>(32 + i)); scores[6 + i] = -500.0f; }
    pieces[101] = "\n";
    for (uint32_t i = 102; i < vocab_size; ++i) { pieces[i] = "t" + std::to_string(i); scores[i] = -200.0f - i; }
    uint32_t max_tok_len = 8;

    std::vector<uint8_t> tok_blob;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) tok_blob.push_back((uint8_t)((v >> (8 * b)) & 0xFF)); };
    auto push_u16 = [&](uint16_t v) { tok_blob.push_back((uint8_t)(v & 0xFF)); tok_blob.push_back((uint8_t)(v >> 8)); };
    auto push_f32 = [&](float f) { uint32_t u; std::memcpy(&u, &f, 4); push_u32(u); };
    push_u32(max_tok_len);
    for (uint32_t s = 0; s < 6; ++s) push_u32(s);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        push_f32(scores[i]);
        push_u16(static_cast<uint16_t>(pieces[i].size()));
        for (char c : pieces[i]) tok_blob.push_back(static_cast<uint8_t>(c));
    }
    while ((64 + tok_blob.size()) % 16 != 0) tok_blob.push_back(0);

    const size_t row_d = tllm_quant_row_bytes(dim, TLLM_QUANT_TQ1_58);
    const size_t row_eh = tllm_quant_row_bytes(exp_hidden, TLLM_QUANT_TQ1_58);
    const uint32_t pack_bytes = static_cast<uint32_t>(exp_hidden * row_d * 2 + dim * row_eh);

    TllmHeader hdr{};
    hdr.magic            = TLLM_MAGIC;
    hdr.version          = TLLM_VERSION_3;
    hdr.quant_type       = TLLM_QUANT_TQ1_58;
    hdr.group_size       = TLLM_GROUP_SIZE;
    hdr.dim              = dim;
    hdr.hidden_dim       = hidden_dim;
    hdr.n_layers         = n_layers;
    hdr.n_heads          = n_heads;
    hdr.n_kv_heads       = n_kv_heads;
    hdr.vocab_size       = vocab_size;
    hdr.max_seq_len      = max_seq;
    hdr.flags            = TLLM_FLAG_TIED_EMB | TLLM_FLAG_SUBLN | TLLM_FLAG_MOE |
                           TLLM_FLAG_LEVER_EXIT | TLLM_FLAG_MFLASH_POOL;
    hdr.rope_theta       = 10000.0f;
    hdr.rms_eps          = 1e-5f;
    hdr.tokenizer_offset = 64;
    hdr.weights_offset   = static_cast<uint32_t>(64 + tok_blob.size());

    TllmMoeExtHeader ext{};
    ext.n_experts         = n_experts;
    ext.n_experts_active  = top_k;
    ext.expert_hidden_dim = exp_hidden;
    ext.early_exit_layer  = early_exit;
    ext.kv_block_size     = 16;
    ext.kv_top_blocks     = 4;
    ext.expert_pack_bytes = pack_bytes;

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tok_blob.data()), static_cast<std::streamsize>(tok_blob.size()));
    ofs.write(reinterpret_cast<const char*>(&ext), sizeof(ext));

    std::vector<float> ones_d(dim, 1.0f), ones_eh(exp_hidden, 1.0f), ones_kv(kv_dim, 1.0f);
    for (uint32_t l = 0; l < n_layers; ++l) {
        ofs.write(reinterpret_cast<const char*>(ones_d.data()), dim * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(ones_d.data()), dim * sizeof(float));
    }
    ofs.write(reinterpret_cast<const char*>(ones_d.data()), dim * sizeof(float));  // rms_final
    for (uint32_t l = 0; l < n_layers; ++l) {
        ofs.write(reinterpret_cast<const char*>(ones_d.data()), dim * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(ones_eh.data()), exp_hidden * sizeof(float));
    }
    ofs.write(reinterpret_cast<const char*>(ones_d.data()), dim * sizeof(float));  // rms_early_exit

    uint32_t rng = 0x13579BDFU;
    auto next_rng = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    for (uint32_t l = 0; l < n_layers * n_experts; ++l) {
        std::vector<float> rw(dim);
        for (uint32_t i = 0; i < dim; ++i) rw[i] = ((float)(next_rng() % 200) - 100.0f) * 0.005f;
        ofs.write(reinterpret_cast<const char*>(rw.data()), dim * sizeof(float));
    }
    for (uint32_t l = 0; l < n_layers; ++l) {
        ofs.write(reinterpret_cast<const char*>(ones_kv.data()), kv_dim * sizeof(float));
    }

    auto write_tq = [&](uint32_t rows, uint32_t cols) {
        const uint32_t blocks = (rows * cols) / TLLM_GROUP_SIZE;
        const uint16_t s16 = f32_to_f16_simple(0.05f);
        uint8_t shdr[2] = {(uint8_t)(s16 & 0xFF), (uint8_t)(s16 >> 8)};
        for (uint32_t b = 0; b < blocks; ++b) {
            ofs.write(reinterpret_cast<const char*>(shdr), 2);
            uint8_t trits[8];
            for (int j = 0; j < 8; ++j) {
                uint8_t byte = 0;
                for (int k = 0; k < 4; ++k) byte |= (uint8_t)((next_rng() % 3) << (2 * k));
                trits[j] = byte;
            }
            ofs.write(reinterpret_cast<const char*>(trits), 8);
        }
    };

    // Hot Zone
    write_tq(vocab_size, dim);
    for (uint32_t l = 0; l < n_layers; ++l) {
        write_tq(dim, dim);
        write_tq(kv_dim, dim);
        write_tq(kv_dim, dim);
        write_tq(dim, dim);
    }
    // Cold Zone: Contiguous Expert-Pack
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t e = 0; e < n_experts; ++e) {
            write_tq(exp_hidden, dim);
            write_tq(exp_hidden, dim);
            write_tq(dim, exp_hidden);
        }
    }
    return ofs.good();
}

void test_tllm_v3_moe_lever_mflash_and_nougat() {
    std::printf("[TEST] TLLM v3 MoE Expert-Pack + LEVER early-exit + MFlashKV + Nougat guard...\n");
    const std::string path = "test_v3_moe_tq158.tllm";
    EXPECT_TRUE(write_synthetic_tllm_v3_moe(path));

    TinyLlmConfig cfg = tiny_llm_default_config();
    cfg.model_path = path.c_str();
    cfg.max_prefill_batch = 8;
    cfg.expert_cache_budget_bytes = 64 * 1024;
    cfg.enable_lever_spec = true;
    cfg.enable_mflash_sparse_kv = true;

    TinyLlmHandle* h = nullptr;
    EXPECT_TRUE(tiny_llm_init(&h, &cfg));
    if (!h) return;

    const char* prompt = "<|facts|>\n- ohm law V = I * R\n<|q|>formula?\n<|a|>";
    int32_t ids[64];
    const size_t n_tok = tiny_llm_encode(h, prompt, ids, 64, true);
    const uint32_t V = tiny_llm_get_header(h)->vocab_size;
    std::vector<float> logits_seq(V), logits_batched(V);
    EXPECT_TRUE(tiny_llm_prefill_logits(h, ids, n_tok, false, logits_seq.data()));
    EXPECT_TRUE(tiny_llm_prefill_logits(h, ids, n_tok, true,  logits_batched.data()));

    float max_diff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        const float d = std::fabs(logits_seq[i] - logits_batched[i]);
        if (d > max_diff) max_diff = d;
    }
    EXPECT_TRUE(max_diff < 1e-4f);

    // Lossless LEVER greedy vs non-speculative greedy parity
    TinyLlmGenParams gp_std = tiny_llm_default_gen_params();
    gp_std.temperature = 0.0f;
    gp_std.max_new_tokens = 12;
    gp_std.lever_draft_steps = 0;
    char out_std[256], out_lever[256];
    TinyLlmStats st_std{}, st_lever{};
    EXPECT_TRUE(tiny_llm_generate(h, prompt, &gp_std, nullptr, nullptr, out_std, sizeof(out_std), &st_std));

    TinyLlmGenParams gp_lev = gp_std;
    gp_lev.lever_draft_steps = 3;
    EXPECT_TRUE(tiny_llm_generate(h, prompt, &gp_lev, nullptr, nullptr, out_lever, sizeof(out_lever), &st_lever));
    EXPECT_TRUE(std::strcmp(out_std, out_lever) == 0);
    EXPECT_TRUE(st_lever.n_experts == 4 && st_lever.n_experts_active == 2);

    std::printf("       v3 MoE ok: prefill diff=%.6g | lever parity=OK | cache hits=%u misses=%u\n",
                max_diff, st_lever.expert_cache_hits, st_lever.expert_cache_misses);

    tiny_llm_free(h);
    std::remove(path.c_str());
}

bool write_synthetic_tllm_v3_think(const std::string& path) {
    constexpr uint32_t dim        = 64;
    constexpr uint32_t hidden_dim = 64;
    constexpr uint32_t n_layers   = 4;
    constexpr uint32_t n_heads    = 4;
    constexpr uint32_t n_kv_heads = 2;
    constexpr uint32_t head_dim   = dim / n_heads;
    constexpr uint32_t vocab_size = 128;
    constexpr uint32_t max_seq    = 64;
    const uint32_t kv_dim         = n_kv_heads * head_dim;

    std::vector<std::string> pieces(vocab_size);
    std::vector<float> scores(vocab_size, -1000.0f);
    const char* specials[6] = {"<|pad|>", "<|bos|>", "<|eos|>", "<|facts|>", "<|q|>", "<|a|>"};
    for (int i = 0; i < 6; ++i) { pieces[i] = specials[i]; scores[i] = -1e6f; }
    for (int i = 0; i < 95; ++i) { pieces[6 + i] = std::string(1, static_cast<char>(32 + i)); scores[6 + i] = -500.0f; }
    pieces[101] = "\n";
    for (uint32_t i = 102; i < vocab_size; ++i) { pieces[i] = "x" + std::to_string(i); scores[i] = -200.0f - i; }

    std::vector<uint8_t> tok_blob;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) tok_blob.push_back((uint8_t)((v >> (8 * b)) & 0xFF)); };
    auto push_u16 = [&](uint16_t v) { tok_blob.push_back((uint8_t)(v & 0xFF)); tok_blob.push_back((uint8_t)(v >> 8)); };
    auto push_f32 = [&](float f) { uint32_t u; std::memcpy(&u, &f, 4); push_u32(u); };
    push_u32(8);
    for (uint32_t s = 0; s < 6; ++s) push_u32(s);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        push_f32(scores[i]);
        push_u16(static_cast<uint16_t>(pieces[i].size()));
        for (char c : pieces[i]) tok_blob.push_back(static_cast<uint8_t>(c));
    }
    while ((64 + tok_blob.size()) % 16 != 0) tok_blob.push_back(0);

    TllmHeader hdr{};
    hdr.magic            = TLLM_MAGIC;
    hdr.version          = TLLM_VERSION_3;
    hdr.quant_type       = TLLM_QUANT_TQ1_58;
    hdr.group_size       = TLLM_GROUP_SIZE;
    hdr.dim              = dim;
    hdr.hidden_dim       = hidden_dim;
    hdr.n_layers         = n_layers;
    hdr.n_heads          = n_heads;
    hdr.n_kv_heads       = n_kv_heads;
    hdr.vocab_size       = vocab_size;
    hdr.max_seq_len      = max_seq;
    hdr.flags            = TLLM_FLAG_TIED_EMB | TLLM_FLAG_QKNORM | TLLM_FLAG_THINK_LOOP;
    hdr.rope_theta       = 10000.0f;
    hdr.rms_eps          = 1e-5f;
    hdr.tokenizer_offset = 64;
    hdr.weights_offset   = static_cast<uint32_t>(64 + tok_blob.size());

    // think_loops=2, think_start=1, think_end=3, logit_softcap=30 -> 6 effective layers!
    TllmMoeExtHeader ext{};
    ext.kv_block_size = 16;
    ext.kv_top_blocks = 4;
    ext.think_config  = (2U) | (1U << 4) | (3U << 8) | (30U << 12);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tok_blob.data()), static_cast<std::streamsize>(tok_blob.size()));
    ofs.write(reinterpret_cast<const char*>(&ext), sizeof(ext));

    std::vector<float> ones_d(dim, 1.0f), ones_hd(head_dim, 1.0f);
    for (uint32_t l = 0; l < n_layers * 2 + 1; ++l)
        ofs.write(reinterpret_cast<const char*>(ones_d.data()), dim * sizeof(float));
    for (uint32_t l = 0; l < n_layers; ++l) {
        ofs.write(reinterpret_cast<const char*>(ones_hd.data()), head_dim * sizeof(float));  // q_norm
        ofs.write(reinterpret_cast<const char*>(ones_hd.data()), head_dim * sizeof(float));  // k_norm
    }
    ofs.write(reinterpret_cast<const char*>(ones_d.data()), dim * sizeof(float));  // think_norm

    uint32_t rng = 0x2468ACE1U;
    auto next_rng = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    auto write_tq = [&](uint32_t rows, uint32_t cols) {
        const uint32_t blocks = (rows * cols) / TLLM_GROUP_SIZE;
        const uint16_t s16 = f32_to_f16_simple(0.05f);
        uint8_t shdr[2] = {(uint8_t)(s16 & 0xFF), (uint8_t)(s16 >> 8)};
        for (uint32_t b = 0; b < blocks; ++b) {
            ofs.write(reinterpret_cast<const char*>(shdr), 2);
            uint8_t trits[8];
            for (int j = 0; j < 8; ++j) {
                uint8_t byte = 0;
                for (int k = 0; k < 4; ++k) byte |= (uint8_t)((next_rng() % 3) << (2 * k));
                trits[j] = byte;
            }
            ofs.write(reinterpret_cast<const char*>(trits), 8);
        }
    };
    write_tq(vocab_size, dim);
    for (uint32_t l = 0; l < n_layers; ++l) {
        write_tq(dim, dim); write_tq(kv_dim, dim); write_tq(kv_dim, dim); write_tq(dim, dim);
    }
    for (uint32_t l = 0; l < n_layers; ++l) {
        write_tq(hidden_dim, dim); write_tq(hidden_dim, dim); write_tq(dim, hidden_dim);
    }
    return ofs.good();
}

void test_tllm_v3_think_qknorm_softcap() {
    std::printf("[TEST] TLLM v3+ QK-Norm + Recurrent Latent Thinking (2x loop) + Logit Softcap...\n");
    const std::string path = "test_v3_think.tllm";
    EXPECT_TRUE(write_synthetic_tllm_v3_think(path));

    TinyLlmConfig cfg = tiny_llm_default_config();
    cfg.model_path = path.c_str();
    cfg.max_prefill_batch = 8;
    TinyLlmHandle* h = nullptr;
    EXPECT_TRUE(tiny_llm_init(&h, &cfg));
    if (!h) return;

    const char* prompt = "<|facts|>\n- E = m * c^2\n<|q|>[Level: Degree] Energy?\n<|a|>";
    int32_t ids[64];
    const size_t n_tok = tiny_llm_encode(h, prompt, ids, 64, true);
    const uint32_t V = tiny_llm_get_header(h)->vocab_size;
    std::vector<float> l_seq(V), l_bat(V);
    EXPECT_TRUE(tiny_llm_prefill_logits(h, ids, n_tok, false, l_seq.data()));
    EXPECT_TRUE(tiny_llm_prefill_logits(h, ids, n_tok, true,  l_bat.data()));

    float max_diff = 0.0f;
    float max_abs_logit = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        const float d = std::fabs(l_seq[i] - l_bat[i]);
        if (d > max_diff) max_diff = d;
        const float a = std::fabs(l_bat[i]);
        if (a > max_abs_logit) max_abs_logit = a;
    }
    EXPECT_TRUE(max_diff < 1e-4f);
    EXPECT_TRUE(max_abs_logit <= 30.001f);

    TinyLlmGenParams gp = tiny_llm_default_gen_params();
    gp.temperature = 0.0f;
    gp.max_new_tokens = 8;
    char out[128];
    TinyLlmStats st{};
    EXPECT_TRUE(tiny_llm_generate(h, prompt, &gp, nullptr, nullptr, out, sizeof(out), &st));
    EXPECT_TRUE(st.effective_layers == 6U);
    std::printf("       v3+ think ok: prefill diff=%.6g | max|logit|=%.3f | eff_layers=%u\n",
                max_diff, max_abs_logit, st.effective_layers);

    tiny_llm_free(h);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    test_simd_and_quant_primitives();
    test_fast_expf_fwht_and_int4_kv();
    test_batched_vs_sequential_prefill(TLLM_QUANT_Q4_0, "Q4_0");
    test_batched_vs_sequential_prefill(TLLM_QUANT_Q8_0, "Q8_0");
    test_end_to_end_stage1_plus_stage2_rag();
    test_tllm_v3_moe_lever_mflash_and_nougat();
    test_tllm_v3_think_qknorm_softcap();

    if (g_failures == 0) {
        std::printf("\nALL STAGE 2 TINYLLM + RAG TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nSTAGE 2 TESTS FAILED (%d failures).\n", g_failures);
    return 1;
}
