#include "voice_i2s.h"

#if defined(ESP_PLATFORM)
#include "driver/i2s_std.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"

#include <string.h>

static const char* TAG = "VOICE_I2S";

static i2s_chan_handle_t s_rx_chan = NULL;
static i2s_chan_handle_t s_tx_chan = NULL;
static volatile bool     s_mic_muted = false;
static float             s_dc_prev_x = 0.0f;
static float             s_dc_prev_y = 0.0f;

VoiceI2sPins voice_i2s_default_pins(void) {
    VoiceI2sPins p;
    p.mic_bclk_gpio = VOICE_MIC_BCLK_GPIO;
    p.mic_ws_gpio   = VOICE_MIC_WS_GPIO;
    p.mic_sd_gpio   = VOICE_MIC_SD_GPIO;
    p.spk_bclk_gpio = VOICE_SPK_BCLK_GPIO;
    p.spk_ws_gpio   = VOICE_SPK_WS_GPIO;
    p.spk_din_gpio  = VOICE_SPK_DIN_GPIO;
    return p;
}

bool voice_i2s_init(const VoiceI2sPins* user_pins) {
    VoiceI2sPins pins = user_pins ? *user_pins : voice_i2s_default_pins();

    /* 1. I2S0 RX for INMP441 MEMS Mic (32-bit slot, mono left channel @ 16 kHz) */
    i2s_chan_config_t rx_chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    rx_chan_cfg.dma_desc_num  = 6;
    rx_chan_cfg.dma_frame_num = VOICE_FRAME_HOP_SAMPLES;
    if (i2s_new_channel(&rx_chan_cfg, NULL, &s_rx_chan) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to create I2S0 RX channel");
        return false;
    }

    i2s_std_config_t rx_std_cfg = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(VOICE_SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = (gpio_num_t)pins.mic_bclk_gpio,
            .ws   = (gpio_num_t)pins.mic_ws_gpio,
            .dout = I2S_GPIO_UNUSED,
            .din  = (gpio_num_t)pins.mic_sd_gpio,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    if (i2s_channel_init_std_mode(s_rx_chan, &rx_std_cfg) != ESP_OK ||
        i2s_channel_enable(s_rx_chan) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to init/enable I2S0 RX");
        voice_i2s_deinit();
        return false;
    }

    /* 2. I2S1 TX for MAX98357A Speaker Amp (16-bit mono @ 16 kHz) */
    i2s_chan_config_t tx_chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_MASTER);
    tx_chan_cfg.dma_desc_num  = 6;
    tx_chan_cfg.dma_frame_num = 256;
    if (i2s_new_channel(&tx_chan_cfg, &s_tx_chan, NULL) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to create I2S1 TX channel");
        voice_i2s_deinit();
        return false;
    }

    i2s_std_config_t tx_std_cfg = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(VOICE_SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = (gpio_num_t)pins.spk_bclk_gpio,
            .ws   = (gpio_num_t)pins.spk_ws_gpio,
            .dout = (gpio_num_t)pins.spk_din_gpio,
            .din  = I2S_GPIO_UNUSED,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    if (i2s_channel_init_std_mode(s_tx_chan, &tx_std_cfg) != ESP_OK ||
        i2s_channel_enable(s_tx_chan) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to init/enable I2S1 TX");
        voice_i2s_deinit();
        return false;
    }

    ESP_LOGI(TAG, "I2S initialized (INMP441 RX GPIO %d/%d/%d, MAX98357A TX GPIO %d/%d/%d)",
             pins.mic_bclk_gpio, pins.mic_ws_gpio, pins.mic_sd_gpio,
             pins.spk_bclk_gpio, pins.spk_ws_gpio, pins.spk_din_gpio);
    return true;
}

void voice_i2s_deinit(void) {
    if (s_rx_chan) {
        i2s_channel_disable(s_rx_chan);
        i2s_del_channel(s_rx_chan);
        s_rx_chan = NULL;
    }
    if (s_tx_chan) {
        i2s_channel_disable(s_tx_chan);
        i2s_del_channel(s_tx_chan);
        s_tx_chan = NULL;
    }
}

void voice_i2s_set_mic_muted(bool muted) {
    s_mic_muted = muted;
}

size_t voice_i2s_read_mic(int16_t* dst, size_t n_samples, uint32_t timeout_ms) {
    if (!s_rx_chan || !dst || n_samples == 0) return 0;

    /* INMP441 outputs 24-bit left-justified in a 32-bit word -> downshift >> 14 + DC HPF */
    int32_t raw32[VOICE_FRAME_HOP_SAMPLES];
    size_t total = 0;

    while (total < n_samples) {
        size_t chunk = n_samples - total;
        if (chunk > VOICE_FRAME_HOP_SAMPLES) chunk = VOICE_FRAME_HOP_SAMPLES;
        size_t bytes_read = 0;
        if (i2s_channel_read(s_rx_chan, raw32, chunk * sizeof(int32_t),
                             &bytes_read, pdMS_TO_TICKS(timeout_ms)) != ESP_OK) {
            break;
        }
        const size_t got = bytes_read / sizeof(int32_t);
        if (got == 0) break;

        for (size_t i = 0; i < got; ++i) {
            if (s_mic_muted) {
                dst[total + i] = 0;
                continue;
            }
            const float x = (float)(raw32[i] >> 14);
            const float y = x - s_dc_prev_x + 0.995f * s_dc_prev_y;
            s_dc_prev_x = x;
            s_dc_prev_y = y;
            int32_t s = (int32_t)y;
            if (s > 32767) s = 32767;
            if (s < -32768) s = -32768;
            dst[total + i] = (int16_t)s;
        }
        total += got;
    }
    return total;
}

size_t voice_i2s_write_spk(const int16_t* src, size_t n_samples, uint32_t timeout_ms) {
    if (!s_tx_chan || !src || n_samples == 0) return 0;
    size_t bytes_written = 0;
    if (i2s_channel_write(s_tx_chan, src, n_samples * sizeof(int16_t),
                          &bytes_written, pdMS_TO_TICKS(timeout_ms)) != ESP_OK) {
        return 0;
    }
    return bytes_written / sizeof(int16_t);
}
#endif
