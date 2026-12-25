#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TLLM_MAGIC          0x4D4C4C54U  /* "TLLM" little-endian */
#define TLLM_VERSION        1U
#define TLLM_VERSION_2      2U
#define TLLM_VERSION_3      3U  /* MoE Expert-Pack + LEVER early-exit + MFlashKV pool */
#define TLLM_QUANT_Q8_0     1U
#define TLLM_QUANT_Q4_0     2U
#define TLLM_QUANT_TQ1_58   3U  /* 1.58-bit ternary BitNet b1.58 (group_size=32, 10 B/block) */
#define TLLM_QUANT_Q4_H     4U  /* Hadamard-rotated Cactus Quants Q4_0 (group_size=32, 18 B/block) */
#define TLLM_QUANT_TQ1_0    5U  /* 5-trit/byte BitNet ternary (128 weights, 28 B/block = 1.75 b/w) */
#define TLLM_GROUP_SIZE     32U
#define TLLM_TQ1_0_BLOCK_WEIGHTS 128U
#define TLLM_TQ1_0_BLOCK_BYTES   28U
#define TLLM_FLAG_TIED_EMB     (1U << 0)
#define TLLM_FLAG_SUBLN        (1U << 1)  /* BitDistill SubLN RMSNorm before wo & w2 */
#define TLLM_FLAG_INT4_KV      (1U << 2)  /* te-comp INT4 KV cache enabled */
#define TLLM_FLAG_MOE          (1U << 3)  /* SSD-LLaMA Sparse MoE contiguous Expert-Pack */
#define TLLM_FLAG_LEVER_EXIT   (1U << 4)  /* LEVER self-speculative early-exit head */
#define TLLM_FLAG_MFLASH_POOL  (1U << 5)  /* MFlashKV 4x Softmax Pool sparse KV indexer */
#define TLLM_FLAG_QKNORM       (1U << 6)  /* Gemma-3 / Qwen3 per-head QK-Norm before RoPE */
#define TLLM_FLAG_THINK_LOOP   (1U << 7)  /* Huginn-style recurrent latent-thinking loop */
#define TLLM_FLAG_RRT_LORA     (1U << 8)  /* Vana v4 RRT depth-wise per-loop LoRA adapters */
#define TLLM_FLAG_MOR_ROUTER   (1U << 9)  /* Vana v4 MoR token-level recursion skip router */
#define TLLM_FLAG_EMB_Q8       (1U << 10) /* Lossless Q8_0 tok_embeddings & lm_head (BitNet gold standard) */

/* Fixed special token indices in the embedded tokenizer */
#define TLLM_SPEC_PAD   0
#define TLLM_SPEC_BOS   1
#define TLLM_SPEC_EOS   2
#define TLLM_SPEC_FACTS 3
#define TLLM_SPEC_Q     4
#define TLLM_SPEC_A     5

/* Quantized block sizes in bytes for group_size = 32 */
#define TLLM_TQ1_58_BLOCK_BYTES 10U /* uint16 fp16 absmean scale + 8 packed 2-bit trit bytes */
#define TLLM_Q4_0_BLOCK_BYTES   18U /* uint16 fp16 scale + 16 packed nibble bytes */
#define TLLM_Q8_0_BLOCK_BYTES   34U /* uint16 fp16 scale + 32 signed int8 bytes   */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t quant_type;
    uint32_t group_size;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t flags;
    float    rope_theta;
    float    rms_eps;
    uint32_t tokenizer_offset;
    uint32_t weights_offset;
} TllmHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(TllmHeader) == 64, "TllmHeader must be exactly 64 bytes");
#endif

/* Optional 32-byte extension header immediately following TllmHeader in TLLM v3 files. */
typedef struct {
    uint32_t n_experts;          /* 0 if dense, >1 if Sparse MoE */
    uint32_t n_experts_active;   /* top-k active experts per token */
    uint32_t expert_hidden_dim;  /* FFN intermediate size per expert */
    uint32_t early_exit_layer;   /* LEVER draft exit layer (0 = disabled) */
    uint32_t kv_block_size;      /* MFlashKV block size in tokens (default 16) */
    uint32_t kv_top_blocks;      /* MFlashKV top-k blocks kept alongside sink+local */
    uint32_t expert_pack_bytes;  /* Contiguous (w1+w3+w2) bytes per (layer, expert) */
    uint32_t think_config;       /* [3:0]=loops, [7:4]=start, [11:8]=end, [19:12]=softcap */
} TllmMoeExtHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(TllmMoeExtHeader) == 32, "TllmMoeExtHeader must be exactly 32 bytes");
#endif

static inline uint32_t tllm_think_loops(uint32_t cfg) {
    uint32_t v = cfg & 0xFU;
    return v > 0U ? v : 1U;
}
static inline uint32_t tllm_think_start(uint32_t cfg) { return (cfg >> 4) & 0xFU; }
static inline uint32_t tllm_think_end(uint32_t cfg)   { return (cfg >> 8) & 0xFU; }
static inline float    tllm_logit_softcap(uint32_t cfg) { return (float)((cfg >> 12) & 0xFFU); }
static inline uint32_t tllm_rrt_lora_rank(uint32_t cfg) { return (cfg >> 20) & 0xFFU; }

/* Bit-exact IEEE-754 binary16 -> binary32 conversion (no hardware FP16 required). */
static inline float tllm_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits;

    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            /* Subnormal FP16 -> normalized FP32 */
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }

    union {
        uint32_t u;
        float    f;
    } cvt;
    cvt.u = bits;
    return cvt.f;
}

static inline size_t tllm_quant_block_bytes(uint32_t quant_type) {
    if (quant_type == TLLM_QUANT_TQ1_58) return TLLM_TQ1_58_BLOCK_BYTES;
    if (quant_type == TLLM_QUANT_Q4_0 || quant_type == TLLM_QUANT_Q4_H) return TLLM_Q4_0_BLOCK_BYTES;
    return TLLM_Q8_0_BLOCK_BYTES;
}

static inline size_t tllm_quant_row_bytes(uint32_t cols, uint32_t quant_type) {
    if (quant_type == TLLM_QUANT_TQ1_0) {
        return (size_t)(cols / TLLM_TQ1_0_BLOCK_WEIGHTS) * TLLM_TQ1_0_BLOCK_BYTES;
    }
    return (size_t)(cols / TLLM_GROUP_SIZE) * tllm_quant_block_bytes(quant_type);
}

#ifdef __cplusplus
}
#endif
