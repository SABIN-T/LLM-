#include "tiny_llm_simd.h"
#include "tiny_llm_format.h"

#include <math.h>
#include <string.h>

#if defined(TINY_LLM_USE_ESP32S3_PIE) && TINY_LLM_USE_ESP32S3_PIE
extern void tiny_llm_dot_s8_grouped_pie(const int8_t* a,
                                        const int8_t* b_vec,
                                        int32_t* out_dots,
                                        int n_blocks32);
#endif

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

void tiny_llm_dequant_row_f32(const uint8_t* raw_row,
                              uint32_t quant_type,
                              float* out_f32,
                              int dim) {
    const int n_blocks = dim / (int)TLLM_GROUP_SIZE;
    const uint8_t* p = raw_row;
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t s16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        const float scale = tllm_f16_to_f32(s16);
        p += 2;

        float* dst = out_f32 + b * 32;
        if (quant_type == TLLM_QUANT_Q4_0) {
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

void tiny_llm_softmax(float* x, int n) {
    if (n <= 0) return;
    float max_val = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = expf(x[i] - max_val);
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
        const float silu = g / (1.0f + expf(-g));
        gate[i] = silu * up[i];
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
