#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Compute `n_blocks32` independent 32-element signed int8 dot products:
 *   out_dots[b] = sum_{i=0..31} a[b*32 + i] * b_vec[b*32 + i]
 *
 * `a` and `b_vec` MUST be 16-byte aligned!
 * On ESP32-S3, implemented in IRAM Xtensa LX7 PIE 128-bit SIMD assembly
 * (`ee.vld.128.ip` + `ee.vmulas.s8.accx` + `loopnez`).
 */
void tiny_llm_dot_s8_grouped(const int8_t* a,
                             const int8_t* b_vec,
                             int32_t* out_dots,
                             int n_blocks32);

/** Quantize an FP32 activation row of length `dim` (multiple of 32) into Q8_0 blocks. */
void tiny_llm_quantize_row_q8(const float* x,
                              int8_t* q_out,
                              float* scales_out,
                              int dim);

/** Unpack one Q4_0 weight row into 16-byte aligned signed int8[-8..+7] + FP32 block scales. */
void tiny_llm_unpack_q4_row(const uint8_t* raw_row,
                            int8_t* w_s8_out,
                            float* w_scales_out,
                            int dim);

/** Unpack one Q8_0 weight row into 16-byte aligned signed int8[-127..+127] + FP32 block scales. */
void tiny_llm_unpack_q8_row(const uint8_t* raw_row,
                            int8_t* w_s8_out,
                            float* w_scales_out,
                            int dim);

/** Dequantize one Q4_0 or Q8_0 row directly to FP32 (used for token embedding lookup). */
void tiny_llm_dequant_row_f32(const uint8_t* raw_row,
                              uint32_t quant_type,
                              float* out_f32,
                              int dim);

/** Compute scaled dot product between an unpacked int8 weight row and a Q8_0 activation row. */
float tiny_llm_dot_unpacked_s8_q8(const int8_t* w_s8,
                                  const float* w_scales,
                                  const int8_t* x_s8,
                                  const float* x_scales,
                                  int32_t* scratch_dots,
                                  int n_blocks32);

/** RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]. */
void tiny_llm_rmsnorm(float* out, const float* x, const float* weight, int dim, float eps);

/** Apply interleaved even/odd RoPE rotation in-place for a single position `pos`. */
void tiny_llm_rope_apply(float* vec, int n_heads, int head_dim, int pos, float rope_theta);

/** Numerically stable in-place Softmax over `n` floats. */
void tiny_llm_softmax(float* x, int n);

/** SwiGLU activation: gate[i] = silu(gate[i]) * up[i]. */
void tiny_llm_swiglu_inplace(float* gate, const float* up, int n);

/** Quantize a single K or V vector of length `kv_dim` to symmetric INT8 + 1 FP32 scale. */
float tiny_llm_quantize_kv_vec(const float* src, int8_t* dst, int kv_dim);

#ifdef __cplusplus
}
#endif
