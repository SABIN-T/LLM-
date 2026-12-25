#include "voice_wakeword.h"

#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(ESP_PLATFORM) && defined(CONFIG_USE_ESP_SR_WAKENET)
#include "esp_wn_iface.h"
#include "esp_wn_models.h"
#endif

struct VoiceWakeWord {
    bool    enabled;
    bool    enrolling;
    bool    has_template;
    int64_t awake_until_us;

    /* Rolling Mel ring buffer & enrolled template (~19 KB total, 0 KB if WakeNet disabled) */
    float   tmpl[VOICE_WAKE_MAX_FRAMES][VOICE_WAKE_MEL_BINS];
    size_t  tmpl_len;
    float   ring[VOICE_WAKE_MAX_FRAMES][VOICE_WAKE_MEL_BINS];
    size_t  ring_head;
    size_t  ring_count;
    size_t  enroll_len;
    uint32_t cooldown_hops;

#if defined(ESP_PLATFORM) && defined(CONFIG_USE_ESP_SR_WAKENET)
    const esp_wn_iface_t* wn_iface;
    model_iface_data_t*   wn_data;
#endif
};

static void normalize_mel_frame(const float* in, float* out) {
    float mean = 0.0f;
    for (int i = 0; i < VOICE_WAKE_MEL_BINS; ++i) mean += in[i];
    mean /= (float)VOICE_WAKE_MEL_BINS;

    float norm2 = 0.0f;
    for (int i = 0; i < VOICE_WAKE_MEL_BINS; ++i) {
        float v = in[i] - mean;
        out[i] = v;
        norm2 += v * v;
    }
    float inv = (norm2 > 1e-6f) ? (1.0f / sqrtf(norm2)) : 0.0f;
    for (int i = 0; i < VOICE_WAKE_MEL_BINS; ++i) out[i] *= inv;
}

static float cosine_frame(const float* a, const float* b) {
    float dot = 0.0f;
    for (int i = 0; i < VOICE_WAKE_MEL_BINS; ++i) dot += a[i] * b[i];
    return dot;
}

VoiceWakeWord* voice_wake_create(void) {
    VoiceWakeWord* ww = (VoiceWakeWord*)calloc(1, sizeof(VoiceWakeWord));
    if (!ww) return NULL;
    ww->enabled = false; /* Opt-in via `wake on` or always-on with ESP-SR WakeNet */

#if defined(ESP_PLATFORM) && defined(CONFIG_USE_ESP_SR_WAKENET)
    srmodel_list_t* models = esp_srmodel_init("model");
    if (models) {
        char* model_name = esp_srmodel_filter(models, ESP_WN_PREFIX, NULL);
        if (model_name) {
            ww->wn_iface = esp_wn_handle_from_name(model_name);
            if (ww->wn_iface) {
                ww->wn_data = ww->wn_iface->create(model_name, DET_MODE_90);
                if (ww->wn_data) {
                    ww->enabled = true;
                }
            }
        }
    }
#endif
    return ww;
}

void voice_wake_destroy(VoiceWakeWord* ww) {
    if (!ww) return;
#if defined(ESP_PLATFORM) && defined(CONFIG_USE_ESP_SR_WAKENET)
    if (ww->wn_iface && ww->wn_data) {
        ww->wn_iface->destroy(ww->wn_data);
    }
#endif
    free(ww);
}

void voice_wake_set_enabled(VoiceWakeWord* ww, bool enabled) {
    if (ww) ww->enabled = enabled;
}

bool voice_wake_is_enabled(const VoiceWakeWord* ww) {
    return ww ? ww->enabled : false;
}

void voice_wake_start_enroll(VoiceWakeWord* ww) {
    if (!ww) return;
    ww->enrolling = true;
    ww->enroll_len = 0;
    ww->has_template = false;
}

bool voice_wake_is_enrolling(const VoiceWakeWord* ww) {
    return ww ? ww->enrolling : false;
}

bool voice_wake_has_template(const VoiceWakeWord* ww) {
    return ww ? ww->has_template : false;
}

void voice_wake_open_window(VoiceWakeWord* ww, int64_t now_us, int64_t duration_us) {
    if (!ww) return;
    ww->awake_until_us = now_us + duration_us;
}

bool voice_wake_is_awake(const VoiceWakeWord* ww, int64_t now_us) {
    if (!ww || !ww->enabled) return true;
    return now_us <= ww->awake_until_us;
}

bool voice_wake_feed(VoiceWakeWord* ww,
                     const int16_t* pcm_hop,
                     size_t n_samples,
                     const float* mel40,
                     bool speech_active) {
    if (!ww) return false;
    (void)pcm_hop;
    (void)n_samples;

#if defined(ESP_PLATFORM) && defined(CONFIG_USE_ESP_SR_WAKENET)
    if (ww->wn_iface && ww->wn_data && pcm_hop && n_samples > 0) {
        wakenet_state_t st = ww->wn_iface->detect(ww->wn_data, (int16_t*)pcm_hop);
        if (st == WAKENET_DETECTED) {
            return true;
        }
    }
#endif

    if (!mel40) return false;

    /* Enrollment capture mode */
    if (ww->enrolling) {
        if (speech_active) {
            if (ww->enroll_len < VOICE_WAKE_MAX_FRAMES) {
                normalize_mel_frame(mel40, ww->tmpl[ww->enroll_len++]);
            }
        } else if (ww->enroll_len >= 12) {
            ww->tmpl_len = ww->enroll_len;
            ww->enrolling = false;
            ww->has_template = true;
            ww->enabled = true;
        }
        return false;
    }

    if (!ww->enabled || !ww->has_template || ww->tmpl_len < 12) {
        return false;
    }

    normalize_mel_frame(mel40, ww->ring[ww->ring_head]);
    ww->ring_head = (ww->ring_head + 1) % VOICE_WAKE_MAX_FRAMES;
    if (ww->ring_count < VOICE_WAKE_MAX_FRAMES) ww->ring_count++;

    if (ww->cooldown_hops > 0) {
        ww->cooldown_hops--;
        return false;
    }
    if (!speech_active || ww->ring_count < ww->tmpl_len) {
        return false;
    }

    /* Subsampled normalized Mel correlation against enrolled wake-word template */
    const size_t L = ww->tmpl_len;
    const size_t start = (ww->ring_head + VOICE_WAKE_MAX_FRAMES - L) % VOICE_WAKE_MAX_FRAMES;
    float sum = 0.0f;
    size_t steps = 0;
    for (size_t i = 0; i < L; i += 2) {
        const size_t ridx = (start + i) % VOICE_WAKE_MAX_FRAMES;
        sum += cosine_frame(ww->ring[ridx], ww->tmpl[i]);
        steps++;
    }
    const float avg_sim = (steps > 0) ? (sum / (float)steps) : 0.0f;
    if (avg_sim >= 0.72f) {
        ww->cooldown_hops = 50; /* 1.0 s cooldown */
        return true;
    }
    return false;
}

const char* voice_wake_strip_text_trigger(const char* transcript) {
    if (!transcript) return NULL;
    static const char* const kPrefixes[] = {
        "hey vana ", "hi vana ", "ok vana ", "vana ",
        "hey buddy ", "hey assistant ", "hi buddy ", "ok buddy ", "buddy ", "assistant "
    };
    const size_t n = sizeof(kPrefixes) / sizeof(kPrefixes[0]);
    for (size_t i = 0; i < n; ++i) {
        const char* p = kPrefixes[i];
        const size_t plen = strlen(p);
        bool match = true;
        for (size_t j = 0; j < plen; ++j) {
            if (tolower((unsigned char)transcript[j]) != (unsigned char)p[j]) {
                match = false;
                break;
            }
        }
        if (match) return transcript + plen;
    }
    return NULL;
}

size_t voice_wake_ram_bytes(const VoiceWakeWord* ww) {
    if (!ww) return 0;
    size_t base = sizeof(VoiceWakeWord);
#if defined(ESP_PLATFORM) && defined(CONFIG_USE_ESP_SR_WAKENET)
    if (ww->wn_data) base += 450U * 1024U;
#endif
    return base;
}
