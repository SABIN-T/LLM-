/*
 * ESP32-S3 Xtensa LX7 PIE 128-bit SIMD Kernel for Grouped INT8 Dot Products.
 *
 * Signature:
 *   void tiny_llm_dot_s8_grouped_pie(const int8_t* a,      // a2 (16-byte aligned)
 *                                    const int8_t* b,      // a3 (16-byte aligned)
 *                                    int32_t* out_dots,    // a4
 *                                    int n_blocks32);      // a5 (>= 1)
 *
 * Computes `n_blocks32` independent 32-element signed int8 dot products using
 * 128-bit PIE vector loads (`ee.vld.128.ip`) and 16-way signed INT8 MAC into the
 * 40-bit ACCX accumulator (`ee.vmulas.s8.accx`) inside a zero-overhead hardware loop.
 *
 * Placed in .iram1 for zero flash-cache wait states.
 */

    .section .iram1,"ax"
    .global tiny_llm_dot_s8_grouped_pie
    .type   tiny_llm_dot_s8_grouped_pie, @function
    .align  4

tiny_llm_dot_s8_grouped_pie:
    entry   sp, 32

    /* Zero-overhead hardware loop over `a5` blocks of 32 int8 elements */
    loopnez a5, .L_end_grouped
    ee.zero.accx

    /* Load 32 bytes (2 x 128-bit) from each aligned operand and MAC into ACCX */
    ee.vld.128.ip       q0, a2, 16
    ee.vld.128.ip       q1, a3, 16
    ee.vmulas.s8.accx   q0, q1

    ee.vld.128.ip       q2, a2, 16
    ee.vld.128.ip       q3, a3, 16
    ee.vmulas.s8.accx   q2, q3

    /* Read lower 32 bits of ACCX (exact: max |32 * 127 * 127| = 516,128 << 2^31) */
    rur.accx_0          a6
    s32i.n              a6, a4, 0
    addi.n              a4, a4, 4

.L_end_grouped:
    retw.n

    .size tiny_llm_dot_s8_grouped_pie, . - tiny_llm_dot_s8_grouped_pie

/*
 * Dual-row x-stationary PIE SIMD kernel (Oido v2 style):
 *   void tiny_llm_dot_s8_dual_row_pie(const int8_t* w0,   // a2 (16-byte aligned)
 *                                     const int8_t* w1,   // a3 (16-byte aligned)
 *                                     const int8_t* x,    // a4 (16-byte aligned)
 *                                     int32_t* out0,      // a5
 *                                     int32_t* out1,      // a6
 *                                     int n_blocks32);    // a7 (>= 1)
 *
 * Loads each 32-byte block of `x` ONCE into q0/q1 and reuses it across both w0 and w1,
 * halving activation vector loads in GEMV/GEMM.
 */
    .global tiny_llm_dot_s8_dual_row_pie
    .type   tiny_llm_dot_s8_dual_row_pie, @function
    .align  4

tiny_llm_dot_s8_dual_row_pie:
    entry   sp, 32

    loopnez a7, .L_end_dual
    /* Load x[0..31] once */
    ee.vld.128.ip       q0, a4, 16
    ee.vld.128.ip       q1, a4, 16

    /* Row 0 dot x */
    ee.zero.accx
    ee.vld.128.ip       q2, a2, 16
    ee.vmulas.s8.accx   q0, q2
    ee.vld.128.ip       q3, a2, 16
    ee.vmulas.s8.accx   q1, q3
    rur.accx_0          a8
    s32i.n              a8, a5, 0
    addi.n              a5, a5, 4

    /* Row 1 dot x (reusing q0/q1 already in registers) */
    ee.zero.accx
    ee.vld.128.ip       q4, a3, 16
    ee.vmulas.s8.accx   q0, q4
    ee.vld.128.ip       q5, a3, 16
    ee.vmulas.s8.accx   q1, q5
    rur.accx_0          a8
    s32i.n              a8, a6, 0
    addi.n              a6, a6, 4

.L_end_dual:
    retw.n

    .size tiny_llm_dot_s8_dual_row_pie, . - tiny_llm_dot_s8_dual_row_pie
