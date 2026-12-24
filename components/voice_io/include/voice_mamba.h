#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * MambaLite-Micro: Pure-C Fused Selective SSM for ESP32-S3 (arXiv:2509.05488v1)
 *
 * Implements Algorithm 2 ("Fused Implementation"):
 *   Computes A_bar = exp(dt * A) and B_bar * u = dt * B * u ON-THE-FLY
 *   without materializing 4D (B, D, L, N) tensors, cutting peak RAM by ~83%
 *   (from O(BDLN) down to O(DN)).
 *
 * Used on Core 0 for ultra-fast streaming Keyword Spotting / Intent Detection
 * from 40-bin log-Mel frames (< 24 KB RAM).
 * ============================================================================ */

#define VOICE_MAMBA_MAGIC    0x424D414DU  /* "MAMB" little-endian */
#define VOICE_MAMBA_VERSION  1U
#define VOICE_MAMBA_MAX_CLS  8U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t d_in;        /* e.g. 40 log-Mel bins */
    uint32_t d_model;     /* e.g. 32 */
    uint32_t d_state;     /* e.g. 8 */
    uint32_t d_conv;      /* e.g. 4 */
    uint32_t n_classes;   /* e.g. 4 (silence, wake, question, stop) */
    uint32_t reserved;
} VoiceMambaHeader;

typedef struct VoiceMamba VoiceMamba;

/** Create a compact default MambaLite-Micro KWS instance (d_in=40, d_model=32, d_state=8). */
VoiceMamba* voice_mamba_create_default(void);

/** Load a trained `.mamba` binary exported by `tools/voice_train/train_export_mamba_kws.py`. */
bool voice_mamba_load(VoiceMamba** out_m, const char* file_path);

/** Reset streaming causal conv & SSM recurrent state `h`. */
void voice_mamba_reset(VoiceMamba* m);

/**
 * Run one streaming time step over a single `d_in`-dim log-Mel frame.
 * Computes fused selective SSM recurrence on-the-fly and writes `n_classes` logits.
 * Returns argmax class index.
 */
int32_t voice_mamba_step(VoiceMamba* m, const float* mel_in, float* out_logits);

size_t voice_mamba_num_classes(const VoiceMamba* m);
size_t voice_mamba_ram_bytes(const VoiceMamba* m);
void   voice_mamba_destroy(VoiceMamba* m);

#ifdef __cplusplus
}
#endif
