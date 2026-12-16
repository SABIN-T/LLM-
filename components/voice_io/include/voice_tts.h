#pragma once

#include "voice_io_config.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Callback receiving chunks of synthesized 16 kHz, 16-bit signed mono PCM audio. */
typedef void (*VoiceTtsPcmCallback)(const int16_t* samples, size_t n_samples, void* user_ctx);

typedef struct {
    float pitch_hz;      /**< Base speaker pitch F0 in Hz (default: 220.0f — 20yo female voice) */
    float formant_scale; /**< Vocal tract formant scale (default: 1.16f for young female voice) */
    float speed;         /**< Speaking rate multiplier (1.0f = normal, 1.2f = faster) */
    float volume;        /**< Output gain in [0.1f, 1.0f] (default: 0.78f) */
} VoiceTtsConfig;

typedef struct VoiceTts VoiceTts;

VoiceTtsConfig voice_tts_default_config(void);
VoiceTts* voice_tts_create(const VoiceTtsConfig* cfg);
void voice_tts_destroy(VoiceTts* tts);

/** Dynamically adjust vocal pitch (Hz) and speaking speed for behavioral emotional prosody. */
void voice_tts_set_prosody(VoiceTts* tts, float pitch_hz, float speed);

/**
 * Synthesize arbitrary English text (a single word, clause, or full sentence)
 * into 16 kHz 16-bit mono PCM and stream frames to `on_pcm`.
 * Returns total PCM samples generated.
 */
size_t voice_tts_synthesize(VoiceTts* tts,
                            const char* text,
                            VoiceTtsPcmCallback on_pcm,
                            void* user_ctx);

/**
 * Streaming word-buffer helper: feed LLM tokens incrementally; as soon as a complete
 * word/clause delimiter (' ', '.', ',', '!', '?') arrives, immediately synthesizes it
 * so speech output begins while Core 1 is still decoding later tokens.
 */
void voice_tts_stream_reset(VoiceTts* tts);
size_t voice_tts_stream_push(VoiceTts* tts,
                             const char* token_piece,
                             VoiceTtsPcmCallback on_pcm,
                             void* user_ctx);
size_t voice_tts_stream_flush(VoiceTts* tts,
                              VoiceTtsPcmCallback on_pcm,
                              void* user_ctx);

#ifdef __cplusplus
}
#endif
