#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Offline Wake-Word Engine for ESP32-S3 (Core 0)
 *
 * Dual-backend design:
 *   1. CONFIG_USE_ESP_SR_WAKENET enabled:
 *        Runs Espressif ESP-SR WakeNet9 (~450 KB PSRAM, ~1.1 MB Flash) directly
 *        on 16 kHz PCM hops for neural hands-free wake-word detection.
 *   2. Default built-in fallback (zero external dependencies, ~12 KB RAM):
 *        Runs a compact 40-bin Mel-Spectrogram template matcher (supports
 *        1-utterance enrollment of any custom wake phrase like "Hey Buddy")
 *        PLUS transcript wake-phrase gate with a 10-second follow-up window.
 * ============================================================================ */

#define VOICE_WAKE_MAX_FRAMES  60   /* 60 * 20 ms = 1.2 s template window */
#define VOICE_WAKE_MEL_BINS    40

typedef struct VoiceWakeWord VoiceWakeWord;

VoiceWakeWord* voice_wake_create(void);
void           voice_wake_destroy(VoiceWakeWord* ww);

/** Enable or disable wake-word gating (when disabled, VAD listens continuously). */
void voice_wake_set_enabled(VoiceWakeWord* ww, bool enabled);
bool voice_wake_is_enabled(const VoiceWakeWord* ww);

/** Begin recording a custom wake-word Mel template (e.g. "Hey Buddy") over the next speech burst. */
void voice_wake_start_enroll(VoiceWakeWord* ww);
bool voice_wake_is_enrolling(const VoiceWakeWord* ww);
bool voice_wake_has_template(const VoiceWakeWord* ww);

/**
 * Feed one 20 ms hop (PCM + 40-bin log-Mel) on Core 0.
 * Returns true if the wake word was detected on this hop (or if WakeNet9 triggered).
 */
bool voice_wake_feed(VoiceWakeWord* ww,
                     const int16_t* pcm_hop,
                     size_t n_samples,
                     const float* mel40,
                     bool speech_active);

/**
 * Open or check the conversational follow-up window (e.g. 10 s after an answer,
 * so the student can ask follow-ups without repeating the wake word).
 */
void voice_wake_open_window(VoiceWakeWord* ww, int64_t now_us, int64_t duration_us);
bool voice_wake_is_awake(const VoiceWakeWord* ww, int64_t now_us);

/**
 * Check if an ASR transcript begins with a known wake prefix ("hey buddy",
 * "hey assistant", "assistant", "buddy") and return pointer past the prefix.
 * Returns NULL if no wake prefix matched.
 */
const char* voice_wake_strip_text_trigger(const char* transcript);

/** Report RAM footprint in bytes for `stats` telemetry. */
size_t voice_wake_ram_bytes(const VoiceWakeWord* ww);

#ifdef __cplusplus
}
#endif
