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

/**
 * Dual-row x-stationary grouped INT8 dot product (Oido v2 style):
 * loads `x` once into vector registers and accumulates against both `w0` and `w1`.
 */
void tiny_llm_dot_s8_dual_row(const int8_t* w0,
                              const int8_t* w1,
                              const int8_t* x,
                              int32_t* out0,
                              int32_t* out1,
                              int n_blocks32);

/** Deterministic fast expf() using a 64-entry LUT on [0, ln(2)) (~15 cycles, < 5e-4 err). */
float tiny_llm_fast_expf(float x);

/** In-place orthonormal 32-point Fast Walsh-Hadamard Transform per group of 32 floats. */
void tiny_llm_fwht_32_row(float* x, int dim);

/** Quantize an FP32 activation row of length `dim` (multiple of 32) into Q8_0 blocks. */
void tiny_llm_quantize_row_q8(const float* x,
                              int8_t* q_out,
                              float* scales_out,
                              int dim);

/** Unpack one Q4_0 / Q4_H weight row into 16-byte aligned signed int8[-8..+7] + FP32 block scales. */
void tiny_llm_unpack_q4_row(const uint8_t* raw_row,
                            int8_t* w_s8_out,
                            float* w_scales_out,
                            int dim);

/** Unpack one 1.58-bit ternary (TQ1_58) weight row into signed int8[-1,0,+1] + FP32 scales. */
void tiny_llm_unpack_tq158_row(const uint8_t* raw_row,
                               int8_t* w_s8_out,
                               float* w_scales_out,
                               int dim);

/** Unpack one 5-trit/byte ternary (TQ1_0, 28 B / 128 weights) row into int8[-1,0,+1] + FP32 scales. */
void tiny_llm_unpack_tq10_row(const uint8_t* raw_row,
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

/** Precompute RoPE cos/sin tables of shape [max_seq_len * (head_dim / 2)]. */
void tiny_llm_rope_precompute(float* cos_tbl,
                              float* sin_tbl,
                              int max_seq_len,
                              int head_dim,
                              float rope_theta);

/** Apply interleaved even/odd RoPE rotation in-place using precomputed cos/sin tables. */
void tiny_llm_rope_apply_cached(float* vec,
                                int n_heads,
                                int head_dim,
                                int pos,
                                const float* cos_tbl,
                                const float* sin_tbl);

/** Numerically stable in-place Softmax over `n` floats. */
void tiny_llm_softmax(float* x, int n);

/** SwiGLU activation: gate[i] = silu(gate[i]) * up[i]. */
void tiny_llm_swiglu_inplace(float* gate, const float* up, int n);

/** Quantize a single K or V vector of length `kv_dim` to symmetric INT8 + 1 FP32 scale. */
float tiny_llm_quantize_kv_vec(const float* src, int8_t* dst, int kv_dim);

/** Quantize a single K or V vector of length `kv_dim` (even) to packed INT4 [-8..+7] (50% RAM). */
float tiny_llm_quantize_kv_int4(const float* src, uint8_t* dst_packed, int kv_dim);

/** Compute unscaled dot product between FP32 query head and packed INT4 key head. */
float tiny_llm_dot_f32_kv_int4(const float* q,
                               const uint8_t* k_packed,
                               int head_dim,
                               int head_offset);

/** Accumulate weighted packed INT4 value head into FP32 output head buffer. */
void tiny_llm_acc_f32_kv_int4(float* out,
                              float weight,
                              const uint8_t* v_packed,
                              int head_dim,
                              int head_offset);

#ifdef __cplusplus
}
#endif
