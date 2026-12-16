#include "voice_frontend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define FFT_N        VOICE_FFT_SIZE
#define FFT_BINS     (FFT_N / 2 + 1) /* 257 */
#define MEL_LOW_HZ   80.0f
#define MEL_HIGH_HZ  7600.0f

typedef struct {
    uint16_t start_bin;
    uint16_t num_bins;
    float*   weights;
} MelFilter;

struct VoiceFrontend {
    float     ring_pcm[VOICE_FRAME_WIN_SAMPLES];  /* Sliding 25 ms PCM window */
    float     prev_sample;                        /* Pre-emphasis state */
    float     hann[VOICE_FRAME_WIN_SAMPLES];
    float     fft_in[FFT_N];
    float     pow_spec[FFT_BINS];
    MelFilter mel_filters[VOICE_NUM_MEL_BINS];
    float*    mel_weight_arena;

    /* Adaptive energy VAD state */
    float     noise_floor_db;
    bool      vad_in_speech;
    uint16_t  speech_frames;
    uint16_t  silence_frames;
};

static float hz_to_mel(float hz) {
    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

static float mel_to_hz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

/* In-place radix-2 Cooley-Tukey FFT on 512 complex samples (re[], im[]). */
static void fft512_complex(float* re, float* im) {
    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 0; i < FFT_N; ++i) {
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
        int m = FFT_N >> 1;
        while (m >= 1 && j >= m) {
            j -= m;
            m >>= 1;
        }
        j += m;
    }

    /* Butterfly stages */
    for (int len = 2; len <= FFT_N; len <<= 1) {
        const float angle = -2.0f * (float)M_PI / (float)len;
        const float wlen_r = cosf(angle);
        const float wlen_i = sinf(angle);
        const int half = len >> 1;

        for (int i = 0; i < FFT_N; i += len) {
            float wr = 1.0f;
            float wi = 0.0f;
            for (int k = 0; k < half; ++k) {
                const int u = i + k;
                const int v = u + half;
                const float vr = re[v] * wr - im[v] * wi;
                const float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

void voice_fft512_power(const float* in_512, float* out_pow257) {
    float re[FFT_N];
    float im[FFT_N];
    memcpy(re, in_512, sizeof(re));
    memset(im, 0, sizeof(im));
    fft512_complex(re, im);
    for (int k = 0; k < FFT_BINS; ++k) {
        out_pow257[k] = re[k] * re[k] + im[k] * im[k];
    }
}

VoiceFrontend* voice_frontend_create(void) {
    VoiceFrontend* vf = (VoiceFrontend*)calloc(1, sizeof(VoiceFrontend));
    if (!vf) return NULL;

    for (int i = 0; i < VOICE_FRAME_WIN_SAMPLES; ++i) {
        vf->hann[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / (float)(VOICE_FRAME_WIN_SAMPLES - 1));
    }

    /* Precompute 40 sparse triangular Mel filterbanks */
    const float mel_lo = hz_to_mel(MEL_LOW_HZ);
    const float mel_hi = hz_to_mel(MEL_HIGH_HZ);
    float bin_pts[VOICE_NUM_MEL_BINS + 2];
    for (int m = 0; m < VOICE_NUM_MEL_BINS + 2; ++m) {
        const float mel = mel_lo + (mel_hi - mel_lo) * (float)m / (float)(VOICE_NUM_MEL_BINS + 1);
        const float hz  = mel_to_hz(mel);
        bin_pts[m] = (hz * (float)FFT_N) / (float)VOICE_SAMPLE_RATE_HZ;
    }

    size_t total_weights = 0;
    for (int m = 0; m < VOICE_NUM_MEL_BINS; ++m) {
        int b0 = (int)floorf(bin_pts[m]);
        int b2 = (int)ceilf(bin_pts[m + 2]);
        if (b0 < 0) b0 = 0;
        if (b2 >= FFT_BINS) b2 = FFT_BINS - 1;
        vf->mel_filters[m].start_bin = (uint16_t)b0;
        vf->mel_filters[m].num_bins  = (uint16_t)((b2 >= b0) ? (b2 - b0 + 1) : 0);
        total_weights += vf->mel_filters[m].num_bins;
    }

    vf->mel_weight_arena = (float*)calloc(total_weights > 0 ? total_weights : 1, sizeof(float));
    if (!vf->mel_weight_arena) {
        free(vf);
        return NULL;
    }

    float* wptr = vf->mel_weight_arena;
    for (int m = 0; m < VOICE_NUM_MEL_BINS; ++m) {
        vf->mel_filters[m].weights = wptr;
        const float left   = bin_pts[m];
        const float center = bin_pts[m + 1];
        const float right  = bin_pts[m + 2];
        const int b0 = vf->mel_filters[m].start_bin;
        for (int j = 0; j < vf->mel_filters[m].num_bins; ++j) {
            const float k = (float)(b0 + j);
            float w = 0.0f;
            if (k >= left && k <= center && center > left) {
                w = (k - left) / (center - left);
            } else if (k > center && k <= right && right > center) {
                w = (right - k) / (right - center);
            }
            wptr[j] = w;
        }
        wptr += vf->mel_filters[m].num_bins;
    }

    vf->noise_floor_db = -55.0f;
    voice_frontend_reset_vad(vf);
    return vf;
}

void voice_frontend_destroy(VoiceFrontend* vf) {
    if (!vf) return;
    free(vf->mel_weight_arena);
    free(vf);
}

void voice_frontend_reset_vad(VoiceFrontend* vf) {
    if (!vf) return;
    vf->vad_in_speech  = false;
    vf->speech_frames  = 0;
    vf->silence_frames = 0;
}

VoiceVadState voice_frontend_process_hop(VoiceFrontend* vf,
                                         const int16_t* pcm_160,
                                         float* out_mel40) {
    if (!vf || !pcm_160 || !out_mel40) return VAD_SILENCE;

    /* 1. Shift 25 ms sliding window by 10 ms hop and apply pre-emphasis (0.97) */
    const int keep = VOICE_FRAME_WIN_SAMPLES - VOICE_FRAME_HOP_SAMPLES; /* 240 */
    memmove(vf->ring_pcm, vf->ring_pcm + VOICE_FRAME_HOP_SAMPLES, (size_t)keep * sizeof(float));

    float frame_energy = 0.0f;
    for (int i = 0; i < VOICE_FRAME_HOP_SAMPLES; ++i) {
        const float x = (float)pcm_160[i] * (1.0f / 32768.0f);
        frame_energy += x * x;
        const float pe = x - 0.97f * vf->prev_sample;
        vf->prev_sample = x;
        vf->ring_pcm[keep + i] = pe;
    }

    /* 2. Hann window + zero-pad to 512 + power spectrum */
    for (int i = 0; i < VOICE_FRAME_WIN_SAMPLES; ++i) {
        vf->fft_in[i] = vf->ring_pcm[i] * vf->hann[i];
    }
    memset(vf->fft_in + VOICE_FRAME_WIN_SAMPLES, 0,
           (FFT_N - VOICE_FRAME_WIN_SAMPLES) * sizeof(float));
    voice_fft512_power(vf->fft_in, vf->pow_spec);

    /* 3. 40-bin log-Mel filterbank */
    for (int m = 0; m < VOICE_NUM_MEL_BINS; ++m) {
        const MelFilter* mf = &vf->mel_filters[m];
        float acc = 0.0f;
        const float* sp = vf->pow_spec + mf->start_bin;
        for (int j = 0; j < mf->num_bins; ++j) {
            acc += sp[j] * mf->weights[j];
        }
        out_mel40[m] = logf(acc + 1e-6f);
    }

    /* 4. Adaptive Noise-Floor VAD (End-of-Speech after 300 ms = 30 silent hops) */
    const float rms_db = 10.0f * log10f(frame_energy / (float)VOICE_FRAME_HOP_SAMPLES + 1e-10f);
    const float speech_thresh_db = (vf->noise_floor_db + 11.0f > -40.0f)
                                       ? (vf->noise_floor_db + 11.0f)
                                       : -40.0f;
    const bool is_voiced = (rms_db > speech_thresh_db);

    if (!vf->vad_in_speech) {
        if (is_voiced) {
            vf->speech_frames++;
            if (vf->speech_frames >= 4) {  /* 40 ms onset confirmation */
                vf->vad_in_speech  = true;
                vf->silence_frames = 0;
                return VAD_SPEECH_START;
            }
        } else {
            vf->speech_frames = 0;
            /* Track background noise floor slowly */
            vf->noise_floor_db = 0.98f * vf->noise_floor_db + 0.02f * rms_db;
            if (vf->noise_floor_db < -65.0f) vf->noise_floor_db = -65.0f;
            if (vf->noise_floor_db > -25.0f) vf->noise_floor_db = -25.0f;
        }
        return VAD_SILENCE;
    }

    /* Currently inside speech utterance */
    if (is_voiced) {
        vf->silence_frames = 0;
        return VAD_SPEECH_ACTIVE;
    }

    vf->silence_frames++;
    if (vf->silence_frames >= 30) {  /* 300 ms trailing silence -> endpoint! */
        vf->vad_in_speech  = false;
        vf->speech_frames  = 0;
        vf->silence_frames = 0;
        return VAD_SPEECH_END;
    }
    return VAD_SPEECH_ACTIVE;
}
