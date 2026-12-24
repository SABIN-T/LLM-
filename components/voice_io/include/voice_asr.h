#pragma once

#include "voice_io_config.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CTC English character alphabet (29 classes):
 *   0 = <blank>, 1..26 = 'a'..'z', 27 = ' ', 28 = '\'' */
#define VOICE_ASR_NUM_CLASSES 29U

typedef struct {
    uint32_t magic;            /* VMOD_MAGIC ("VMOD") */
    uint32_t version;          /* VMOD_VERSION (1) */
    uint32_t n_mels;           /* 40 */
    uint32_t channels;         /* 128 (multiple of 32 for PIE SIMD!) */
    uint32_t n_blocks;         /* e.g. 6 causal depthwise-separable Conv1D blocks */
    uint32_t kernel_size;      /* 5 */
    uint32_t n_classes;        /* 29 */
    uint32_t stride;           /* 2 (20 ms output frame rate) */
} VoiceAsrHeader;

typedef struct {
    const char* model_path;       /**< Host-PC file path (if non-NULL) */
    const char* partition_label;  /**< ESP-IDF flash partition (default: "voice_models") */
} VoiceAsrConfig;

typedef struct VoiceAsr VoiceAsr;

/** Initialize streaming INT8 Causal Conv-CTC ASR (loads weights into PSRAM). */
bool voice_asr_init(VoiceAsr** out_asr, const VoiceAsrConfig* cfg);
void voice_asr_free(VoiceAsr* asr);

/** Reset streaming ring buffers and CTC decoder state before a new utterance. */
void voice_asr_reset(VoiceAsr* asr);

/**
 * Feed one 10 ms log-Mel frame (`40` floats) while user is speaking.
 * Internally subsamples by `stride` (2) and updates the live CTC transcript.
 */
void voice_asr_feed_frame(VoiceAsr* asr, const float* mel_40);

/**
 * Copy the finalized greedy-decoded ASCII transcript into `out_text`
 * (collapses consecutive repeats and CTC blanks, trims whitespace).
 * Returns length written.
 */
size_t voice_asr_finalize(VoiceAsr* asr, char* out_text, size_t out_cap);

/** Return PSRAM/RAM bytes used by the ASR engine. */
size_t voice_asr_ram_bytes(const VoiceAsr* asr);

/**
 * Kroko-style contextual biasing vocabulary (arXiv:2610.38739v1):
 * stores up to 64 textbook domain terms and snaps near-miss ASR words
 * (length >= 5, matching first char, edit distance <= 2) on finalize().
 */
void voice_asr_clear_context(VoiceAsr* asr);
bool voice_asr_add_context_word(VoiceAsr* asr, const char* word);
size_t voice_asr_context_count(const VoiceAsr* asr);

/** Standalone helper to verify CTC greedy collapse logic in unit tests. */
size_t voice_asr_ctc_collapse(const int32_t* class_ids,
                              size_t n_frames,
                              char* out_text,
                              size_t out_cap);

#ifdef __cplusplus
}
#endif
