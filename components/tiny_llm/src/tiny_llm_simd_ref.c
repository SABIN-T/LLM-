#include "tiny_llm_simd.h"
#include "tiny_llm_format.h"

#include <math.h>
#include <string.h>

#if defined(TINY_LLM_USE_ESP32S3_PIE) && TINY_LLM_USE_ESP32S3_PIE
extern void tiny_llm_dot_s8_grouped_pie(const int8_t* a,
                                        const int8_t* b_vec,
                                        int32_t* out_dots,
                                        int n_blocks32);
extern void tiny_llm_dot_s8_dual_row_pie(const int8_t* w0,
                                         const int8_t* w1,
                                         const int8_t* x,
                                         int32_t* out0,
                                         int32_t* out1,
                                         int n_blocks32);
#endif

/* 64-entry deterministic LUT for 2^f with f in [0, 1) (error < 5e-4, ~15 cycles on ESP32-S3). */
static const float kExp2Lut64[65] = {
    1.0000000f, 1.0108893f, 1.0218971f, 1.0330250f, 1.0442738f, 1.0556450f, 1.0671401f, 1.0787603f,
    1.0905077f, 1.1023834f, 1.1143887f, 1.1265252f, 1.1387940f, 1.1511965f, 1.1637341f, 1.1764081f,
    1.1892203f, 1.2021717f, 1.2152640f, 1.2284987f, 1.2418773f, 1.2554014f, 1.2690723f, 1.2828918f,
    1.2968616f, 1.3109835f, 1.3252591f, 1.3396901f, 1.3542781f, 1.3690250f, 1.3839324f, 1.3990019f,
    1.4142136f, 1.4296127f, 1.4451795f, 1.4609158f, 1.4768236f, 1.4929045f, 1.5091605f, 1.5255933f,
    1.5422051f, 1.5589977f, 1.5759732f, 1.5931336f, 1.6104810f, 1.6280174f, 1.6457452f, 1.6636664f,
    1.6817830f, 1.7000974f, 1.7186117f, 1.7373282f, 1.7562492f, 1.7753770f, 1.7947139f, 1.8142622f,
    1.8340243f, 1.8540026f, 1.8741996f, 1.8946177f, 1.9152595f, 1.9361275f, 1.9572241f, 1.9785522f,
    2.0000000f
};

float tiny_llm_fast_expf(float x) {
    /* Deterministic across host & ESP32-S3 (matches Oido v2 Sec. 6.3). */
    if (x <= -87.0f) return 0.0f;
    if (x >= 88.0f)  return 1.65163625e38f;
    const float y = x * 1.4426950408889634f;  /* x / ln(2) */
    int k = (int)floorf(y);
    const float f = y - (float)k;             /* [0, 1) */
    const float idx_f = f * 64.0f;
    int idx = (int)idx_f;
    if (idx < 0) idx = 0;
    if (idx > 63) idx = 63;
    const float frac = idx_f - (float)idx;
    const float mant = kExp2Lut64[idx] + frac * (kExp2Lut64[idx + 1] - kExp2Lut64[idx]);
    /* Scale by 2^k via IEEE-754 exponent bits */
    if (k < -126) return 0.0f;
    if (k > 127)  return 1.65163625e38f;
    union { uint32_t u; float f; } p2;
    p2.u = (uint32_t)(k + 127) << 23;
    return mant * p2.f;
}

void tiny_llm_fwht_32_row(float* x, int dim) {
    /* In-place orthonormal 32-point Fast Walsh-Hadamard Transform (Cactus Quants, 2610.38739v1). */
    static const float kInvSqrt32 = 0.1767766952966369f;
    const int n_groups = dim / 32;
    for (int g = 0; g < n_groups; ++g) {
        float* v = x + g * 32;
        for (int len = 1; len < 32; len <<= 1) {
            const int step = len << 1;
            for (int i = 0; i < 32; i += step) {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + len];
                    v[i + j]       = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 32; ++i) {
            v[i] *= kInvSqrt32;
        }
    }
}

void tiny_llm_dot_s8_dual_row(const int8_t* w0,
                              const int8_t* w1,
                              const int8_t* x,
                              int32_t* out0,
                              int32_t* out1,
                              int n_blocks32) {
#if defined(TINY_LLM_USE_ESP32S3_PIE) && TINY_LLM_USE_ESP32S3_PIE
    if (n_blocks32 > 0) {
        tiny_llm_dot_s8_dual_row_pie(w0, w1, x, out0, out1, n_blocks32);
    }
#else
    for (int blk = 0; blk < n_blocks32; ++blk) {
        const int8_t* p0 = w0 + blk * 32;
        const int8_t* p1 = w1 + blk * 32;
        const int8_t* px = x + blk * 32;
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < 32; ++i) {
            const int32_t xv = (int32_t)px[i];
            s0 += (int32_t)p0[i] * xv;
            s1 += (int32_t)p1[i] * xv;
        }
        out0[blk] = s0;
        out1[blk] = s1;
    }
#endif
}

void tiny_llm_dot_s8_grouped(const int8_t* a,
                             const int8_t* b_vec,
                             int32_t* out_dots,
                             int n_blocks32) {
#if defined(TINY_LLM_USE_ESP32S3_PIE) && TINY_LLM_USE_ESP32S3_PIE
    if (n_blocks32 > 0) {
        tiny_llm_dot_s8_grouped_pie(a, b_vec, out_dots, n_blocks32);
    }
#else
    for (int blk = 0; blk < n_blocks32; ++blk) {
        const int8_t* pa = a + blk * 32;
        const int8_t* pb = b_vec + blk * 32;
        int32_t sum = 0;
        for (int i = 0; i < 32; i += 4) {
            sum += (int32_t)pa[i + 0] * (int32_t)pb[i + 0] +
                   (int32_t)pa[i + 1] * (int32_t)pb[i + 1] +
                   (int32_t)pa[i + 2] * (int32_t)pb[i + 2] +
                   (int32_t)pa[i + 3] * (int32_t)pb[i + 3];
        }
        out_dots[blk] = sum;
    }
#endif
}

void tiny_llm_quantize_row_q8(const float* x,
                              int8_t* q_out,
                              float* scales_out,
                              int dim) {
    const int n_blocks = dim / (int)TLLM_GROUP_SIZE;
    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + b * 32;
        int8_t* qb = q_out + b * 32;
        float max_abs = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float v = fabsf(xb[i]);
            if (v > max_abs) max_abs = v;
        }
        const float scale = max_abs / 127.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        scales_out[b] = scale;
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(xb[i] * inv_scale);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qb[i] = (int8_t)q;
        }
    }
}

void tiny_llm_unpack_q4_row(const uint8_t* raw_row,
                            int8_t* w_s8_out,
                            float* w_scales_out,
                            int dim) {
    const int n_blocks = dim / (int)TLLM_GROUP_SIZE;
    const uint8_t* p = raw_row;
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        w_scales_out[b] = tllm_f16_to_f32(s16);
        p += 2;

        int8_t* dst = w_s8_out + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = p[j];
            dst[2 * j + 0] = (int8_t)((int)(byte & 0x0FU) - 8);
            dst[2 * j + 1] = (int8_t)((int)(byte >> 4) - 8);
        }
        p += 16;
    }
}

void tiny_llm_unpack_q8_row(const uint8_t* raw_row,
                            int8_t* w_s8_out,
                            float* w_scales_out,
                            int dim) {
    const int n_blocks = dim / (int)TLLM_GROUP_SIZE;
    const uint8_t* p = raw_row;
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        w_scales_out[b] = tllm_f16_to_f32(s16);
        p += 2;
        memcpy(w_s8_out + b * 32, p, 32);
        p += 32;
    }
}

void tiny_llm_unpack_tq158_row(const uint8_t* raw_row,
                               int8_t* w_s8_out,
                               float* w_scales_out,
                               int dim) {
    /* BitNet b1.58 block: 2 B fp16 absmean scale + 8 B packed 2-bit trits (0->-1, 1->0, 2->+1). */
    const int n_blocks = dim / (int)TLLM_GROUP_SIZE;
    const uint8_t* p = raw_row;
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        w_scales_out[b] = tllm_f16_to_f32(s16);
        p += 2;
        int8_t* dst = w_s8_out + b * 32;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = p[j];
            dst[4 * j + 0] = (int8_t)((int)((byte >> 0) & 0x03U) - 1);
            dst[4 * j + 1] = (int8_t)((int)((byte >> 2) & 0x03U) - 1);
            dst[4 * j + 2] = (int8_t)((int)((byte >> 4) & 0x03U) - 1);
            dst[4 * j + 3] = (int8_t)((int)((byte >> 6) & 0x03U) - 1);
        }
        p += 8;
    }
}

static int8_t kTrit5Lut[256][5];
static int    kTrit5LutReady = 0;

static void ensure_trit5_lut(void) {
    if (kTrit5LutReady) return;
    for (int v = 0; v < 256; ++v) {
        if (v < 243) {
            int rem = v;
            for (int k = 0; k < 5; ++k) {
                kTrit5Lut[v][k] = (int8_t)((rem % 3) - 1);
                rem /= 3;
            }
        } else {
            for (int k = 0; k < 5; ++k) kTrit5Lut[v][k] = 0;
        }
    }
    kTrit5LutReady = 1;
}

void tiny_llm_unpack_tq10_row(const uint8_t* raw_row,
                              int8_t* w_s8_out,
                              float* w_scales_out,
                              int dim) {
    /* Vana v4 5-trit/byte block: 2 B fp16 scale + 25 B (125 trits) + 1 B (3 trits) = 28 B / 128 weights. */
    ensure_trit5_lut();
    const int n_blocks128 = dim / (int)TLLM_TQ1_0_BLOCK_WEIGHTS;
    const uint8_t* p = raw_row;
    for (int b = 0; b < n_blocks128; ++b) {
        const uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        const float sc = tllm_f16_to_f32(s16);
        w_scales_out[4 * b + 0] = sc;
        w_scales_out[4 * b + 1] = sc;
        w_scales_out[4 * b + 2] = sc;
        w_scales_out[4 * b + 3] = sc;
        p += 2;

        int8_t* dst = w_s8_out + b * 128;
        for (int j = 0; j < 25; ++j) {
            const int8_t* lut = kTrit5Lut[p[j]];
            dst[5 * j + 0] = lut[0];
            dst[5 * j + 1] = lut[1];
            dst[5 * j + 2] = lut[2];
            dst[5 * j + 3] = lut[3];
            dst[5 * j + 4] = lut[4];
        }
        {
            const int8_t* lut = kTrit5Lut[p[25]];
            dst[125] = lut[0];
            dst[126] = lut[1];
            dst[127] = lut[2];
        }
        p += 26;
    }
}

void tiny_llm_dequant_row_f32(const uint8_t* raw_row,
                              uint32_t quant_type,
                              float* out_f32,
                              int dim) {
    if (quant_type == TLLM_QUANT_TQ1_0) {
        ensure_trit5_lut();
        const int n_blocks128 = dim / (int)TLLM_TQ1_0_BLOCK_WEIGHTS;
        const uint8_t* p = raw_row;
        for (int b = 0; b < n_blocks128; ++b) {
            const uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
            const float scale = tllm_f16_to_f32(s16);
            p += 2;
            float* dst = out_f32 + b * 128;
            for (int j = 0; j < 25; ++j) {
                const int8_t* lut = kTrit5Lut[p[j]];
                dst[5 * j + 0] = (float)lut[0] * scale;
                dst[5 * j + 1] = (float)lut[1] * scale;
                dst[5 * j + 2] = (float)lut[2] * scale;
                dst[5 * j + 3] = (float)lut[3] * scale;
                dst[5 * j + 4] = (float)lut[4] * scale;
            }
            {
                const int8_t* lut = kTrit5Lut[p[25]];
                dst[125] = (float)lut[0] * scale;
                dst[126] = (float)lut[1] * scale;
                dst[127] = (float)lut[2] * scale;
            }
            p += 26;
        }
        return;
    }
    const int n_blocks = dim / (int)TLLM_GROUP_SIZE;
    const uint8_t* p = raw_row;
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        const float scale = tllm_f16_to_f32(s16);
        p += 2;

        float* dst = out_f32 + b * 32;
        if (quant_type == TLLM_QUANT_TQ1_58) {
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = p[j];
                dst[4 * j + 0] = (float)((int)((byte >> 0) & 0x03U) - 1) * scale;
                dst[4 * j + 1] = (float)((int)((byte >> 2) & 0x03U) - 1) * scale;
                dst[4 * j + 2] = (float)((int)((byte >> 4) & 0x03U) - 1) * scale;
                dst[4 * j + 3] = (float)((int)((byte >> 6) & 0x03U) - 1) * scale;
            }
            p += 8;
        } else if (quant_type == TLLM_QUANT_Q4_0 || quant_type == TLLM_QUANT_Q4_H) {
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = p[j];
                dst[2 * j + 0] = (float)((int)(byte & 0x0FU) - 8) * scale;
                dst[2 * j + 1] = (float)((int)(byte >> 4) - 8) * scale;
            }
            p += 16;
        } else {
            const int8_t* q = (const int8_t*)p;
            for (int j = 0; j < 32; ++j) {
                dst[j] = (float)q[j] * scale;
            }
            p += 32;
        }
    }
    if (quant_type == TLLM_QUANT_Q4_H) {
        /* FWHT is self-inverse when orthonormal (H_32 * H_32 = I). */
        tiny_llm_fwht_32_row(out_f32, dim);
    }
}

float tiny_llm_dot_unpacked_s8_q8(const int8_t* w_s8,
                                  const float* w_scales,
                                  const int8_t* x_s8,
                                  const float* x_scales,
                                  int32_t* scratch_dots,
                                  int n_blocks32) {
    tiny_llm_dot_s8_grouped(w_s8, x_s8, scratch_dots, n_blocks32);
    float acc = 0.0f;
    for (int b = 0; b < n_blocks32; ++b) {
        acc += (float)scratch_dots[b] * (w_scales[b] * x_scales[b]);
    }
    return acc;
}

void tiny_llm_rmsnorm(float* out, const float* x, const float* weight, int dim, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < dim; ++i) {
        ss += x[i] * x[i];
    }
    const float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void tiny_llm_rope_apply(float* vec, int n_heads, int head_dim, int pos, float rope_theta) {
    for (int i = 0; i < head_dim; i += 2) {
        const float freq = 1.0f / powf(rope_theta, (float)i / (float)head_dim);
        const float angle = (float)pos * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        for (int h = 0; h < n_heads; ++h) {
            float* v = vec + h * head_dim + i;
            const float v0 = v[0];
            const float v1 = v[1];
            v[0] = v0 * c - v1 * s;
            v[1] = v0 * s + v1 * c;
        }
    }
}

void tiny_llm_rope_precompute(float* cos_tbl,
                              float* sin_tbl,
                              int max_seq_len,
                              int head_dim,
                              float rope_theta) {
    const int half = head_dim / 2;
    for (int p = 0; p < max_seq_len; ++p) {
        for (int i = 0; i < half; ++i) {
            const float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
            const float angle = (float)p * freq;
            cos_tbl[p * half + i] = cosf(angle);
            sin_tbl[p * half + i] = sinf(angle);
        }
    }
}

void tiny_llm_rope_apply_cached(float* vec,
                                int n_heads,
                                int head_dim,
                                int pos,
                                const float* cos_tbl,
                                const float* sin_tbl) {
    const int half = head_dim / 2;
    const float* c_row = cos_tbl + pos * half;
    const float* s_row = sin_tbl + pos * half;
    for (int i = 0; i < half; ++i) {
        const float c = c_row[i];
        const float s = s_row[i];
        for (int h = 0; h < n_heads; ++h) {
            float* v = vec + h * head_dim + 2 * i;
            const float v0 = v[0];
            const float v1 = v[1];
            v[0] = v0 * c - v1 * s;
            v[1] = v0 * s + v1 * c;
        }
    }
}

void tiny_llm_softmax(float* x, int n) {
    if (n <= 0) return;
    float max_val = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = tiny_llm_fast_expf(x[i] - max_val);
        sum += x[i];
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] *= inv_sum;
    }
}

void tiny_llm_swiglu_inplace(float* gate, const float* up, int n) {
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + tiny_llm_fast_expf(-g));
        gate[i] = silu * up[i];
    }
}

float tiny_llm_quantize_kv_int4(const float* src, uint8_t* dst_packed, int kv_dim) {
    float max_abs = 0.0f;
    for (int i = 0; i < kv_dim; ++i) {
        const float v = fabsf(src[i]);
        if (v > max_abs) max_abs = v;
    }
    const float scale = max_abs / 7.0f;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    const int pairs = kv_dim / 2;
    for (int j = 0; j < pairs; ++j) {
        int q0 = (int)lrintf(src[2 * j + 0] * inv_scale);
        int q1 = (int)lrintf(src[2 * j + 1] * inv_scale);
        if (q0 > 7) q0 = 7;
        if (q0 < -8) q0 = -8;
        if (q1 > 7) q1 = 7;
        if (q1 < -8) q1 = -8;
        dst_packed[j] = (uint8_t)(((q0 + 8) & 0x0FU) | (((q1 + 8) & 0x0FU) << 4));
    }
    return scale;
}

float tiny_llm_dot_f32_kv_int4(const float* q,
                               const uint8_t* k_packed,
                               int head_dim,
                               int head_offset) {
    const uint8_t* kp = k_packed + (head_offset / 2);
    const int pairs = head_dim / 2;
    float dot = 0.0f;
    for (int j = 0; j < pairs; ++j) {
        const uint8_t byte = kp[j];
        dot += q[2 * j + 0] * (float)((int)(byte & 0x0FU) - 8);
        dot += q[2 * j + 1] * (float)((int)(byte >> 4) - 8);
    }
    return dot;
}

void tiny_llm_acc_f32_kv_int4(float* out,
                              float weight,
                              const uint8_t* v_packed,
                              int head_dim,
                              int head_offset) {
    const uint8_t* vp = v_packed + (head_offset / 2);
    const int pairs = head_dim / 2;
    for (int j = 0; j < pairs; ++j) {
        const uint8_t byte = vp[j];
        out[2 * j + 0] += weight * (float)((int)(byte & 0x0FU) - 8);
        out[2 * j + 1] += weight * (float)((int)(byte >> 4) - 8);
    }
}

float tiny_llm_quantize_kv_vec(const float* src, int8_t* dst, int kv_dim) {
    float max_abs = 0.0f;
    for (int i = 0; i < kv_dim; ++i) {
        float v = fabsf(src[i]);
        if (v > max_abs) max_abs = v;
    }
    const float scale = max_abs / 127.0f;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (int i = 0; i < kv_dim; ++i) {
        int q = (int)lrintf(src[i] * inv_scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
    return scale;
}
