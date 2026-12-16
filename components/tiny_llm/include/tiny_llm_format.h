#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TLLM_MAGIC          0x4D4C4C54U  /* "TLLM" little-endian */
#define TLLM_VERSION        1U
#define TLLM_QUANT_Q8_0     1U
#define TLLM_QUANT_Q4_0     2U
#define TLLM_GROUP_SIZE     32U
#define TLLM_FLAG_TIED_EMB  (1U << 0)

/* Fixed special token indices in the embedded tokenizer */
#define TLLM_SPEC_PAD   0
#define TLLM_SPEC_BOS   1
#define TLLM_SPEC_EOS   2
#define TLLM_SPEC_FACTS 3
#define TLLM_SPEC_Q     4
#define TLLM_SPEC_A     5

/* Quantized block sizes in bytes for group_size = 32 */
#define TLLM_Q4_0_BLOCK_BYTES 18U  /* uint16 fp16 scale + 16 packed nibble bytes */
#define TLLM_Q8_0_BLOCK_BYTES 34U  /* uint16 fp16 scale + 32 signed int8 bytes   */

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
    return (quant_type == TLLM_QUANT_Q4_0) ? TLLM_Q4_0_BLOCK_BYTES : TLLM_Q8_0_BLOCK_BYTES;
}

static inline size_t tllm_quant_row_bytes(uint32_t cols, uint32_t quant_type) {
    return (size_t)(cols / TLLM_GROUP_SIZE) * tllm_quant_block_bytes(quant_type);
}

#ifdef __cplusplus
}
#endif
