#pragma once

#include "voice_io_config.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int mic_bclk_gpio;
    int mic_ws_gpio;
    int mic_sd_gpio;
    int spk_bclk_gpio;
    int spk_ws_gpio;
    int spk_din_gpio;
} VoiceI2sPins;

VoiceI2sPins voice_i2s_default_pins(void);

/** Initialize I2S0 RX (INMP441) and I2S1 TX (MAX98357A) at 16 kHz mono. */
bool voice_i2s_init(const VoiceI2sPins* pins);
void voice_i2s_deinit(void);

/** Read `n_samples` of 16-bit signed mono PCM from INMP441 (blocks up to timeout_ms). */
size_t voice_i2s_read_mic(int16_t* dst, size_t n_samples, uint32_t timeout_ms);

/** Write `n_samples` of 16-bit signed mono PCM to MAX98357A speaker amp. */
size_t voice_i2s_write_spk(const int16_t* src, size_t n_samples, uint32_t timeout_ms);

/** Mute/unmute mic capture during TTS playback to prevent acoustic feedback. */
void voice_i2s_set_mic_muted(bool muted);

#ifdef __cplusplus
}
#endif
