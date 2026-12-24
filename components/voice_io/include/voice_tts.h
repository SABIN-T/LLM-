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

/** PersonaPlex-inspired hybrid voice profiles (0 KB extra PSRAM). */
typedef enum {
    VOICE_PERSONA_NATF_MENTOR = 0, /**< Sweet Indian-English female calm study mentor */
    VOICE_PERSONA_NATF_COACH  = 1, /**< Bright Indian-English female exam coach */
    VOICE_PERSONA_NATF_GENTLE = 2, /**< Soft gentle revision tutor */
    VOICE_PERSONA_NATM_PROF   = 3  /**< Warm male physics professor */
} VoicePersonaId;

typedef struct VoiceTts VoiceTts;

VoiceTtsConfig voice_tts_default_config(void);
VoiceTts* voice_tts_create(const VoiceTtsConfig* cfg);
void voice_tts_destroy(VoiceTts* tts);

/** Dynamically adjust vocal pitch (Hz) and speaking speed for behavioral emotional prosody. */
void voice_tts_set_prosody(VoiceTts* tts, float pitch_hz, float speed);

/** Apply a named PersonaPlex voice conditioning profile (pitch, formant scale, pace). */
void voice_tts_set_persona(VoiceTts* tts, VoicePersonaId persona);
VoicePersonaId voice_tts_get_persona(const VoiceTts* tts);

/** Instant full-duplex barge-in abort flag (checked every 16 ms audio chunk). */
void voice_tts_request_abort(VoiceTts* tts);
void voice_tts_clear_abort(VoiceTts* tts);
bool voice_tts_was_aborted(const VoiceTts* tts);

/**
 * Strip <think>...</think> blocks & markdown, and convert Physics/math notation
 * into natural spoken English suitable for TTS playback.
 */
size_t voice_tts_normalize_spoken_math(const char* in_text, char* out_buf, size_t out_cap);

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
