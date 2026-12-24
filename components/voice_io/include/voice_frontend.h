#pragma once

#include "voice_io_config.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    VAD_SILENCE = 0,
    VAD_SPEECH_START,
    VAD_SPEECH_ACTIVE,
    VAD_SPEECH_END
} VoiceVadState;

typedef struct VoiceFrontend VoiceFrontend;

/** Allocate and initialize FFT twiddles, Hann window, 40-bin Mel filterbank, and adaptive VAD. */
VoiceFrontend* voice_frontend_create(void);
void voice_frontend_destroy(VoiceFrontend* vf);

/** Reset adaptive VAD state (call after TTS finishes speaking). */
void voice_frontend_reset_vad(VoiceFrontend* vf);

/**
 * Process one 10 ms hop (`VOICE_FRAME_HOP_SAMPLES` = 160 int16 PCM samples).
 * Outputs `VOICE_NUM_MEL_BINS` (40) log-Mel features into `out_mel40`
 * and returns the updated VAD state (triggers VAD_SPEECH_END after ~300 ms silence).
 */
VoiceVadState voice_frontend_process_hop(VoiceFrontend* vf,
                                         const int16_t* pcm_160,
                                         float* out_mel40);

/** Expose radix-2 512-point real-input FFT magnitude-squared spectrum (257 bins) for testing. */
void voice_fft512_power(const float* in_512, float* out_pow257);

/** Return the RMS level (dBFS) of the most recent processed 10 ms hop. */
float voice_frontend_last_rms_db(const VoiceFrontend* vf);

/**
 * Full-duplex PersonaPlex barge-in detector: monitors mic energy during TTS playback
 * and returns true when sustained user speech clears the echo margin (60 ms confirm).
 */
bool voice_frontend_check_barge_in(VoiceFrontend* vf,
                                   const int16_t* pcm_160,
                                   float speaker_rms_db);

#ifdef __cplusplus
}
#endif
