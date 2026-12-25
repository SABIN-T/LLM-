#include "voice_tts.h"

#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * Compact Offline English 3-Formant Klatt-Style Synthesizer (16 kHz, 16-bit)
 * RAM footprint: < 4 KB | Flash footprint: < 12 KB | Latency: < 10 ms/word
 * ============================================================================ */

typedef enum {
    PH_SIL = 0,
    /* Vowels */
    PH_IY, PH_IH, PH_EH, PH_AE, PH_AA, PH_AO, PH_UH, PH_UW, PH_AH, PH_ER,
    PH_EY, PH_AY, PH_OW,
    /* Nasals & Liquids & Glides */
    PH_M, PH_N, PH_L, PH_R, PH_W, PH_Y,
    /* Voiced Fricatives & Stops */
    PH_V, PH_Z, PH_DH, PH_B, PH_D, PH_G,
    /* Unvoiced Fricatives & Stops */
    PH_F, PH_S, PH_SH, PH_TH, PH_HH, PH_P, PH_T, PH_K, PH_CH,
    PH_COUNT
} PhonemeId;

typedef struct {
    float f1, f2, f3;   /* Formant center frequencies (Hz) */
    float b1, b2, b3;   /* Formant bandwidths (Hz) */
    float voice_amp;    /* Glottal pulse excitation amplitude */
    float noise_amp;    /* Aspiration / frication noise amplitude */
    uint16_t dur_ms;    /* Nominal duration in ms */
} PhonemeParams;

static const PhonemeParams kPhonemeTable[PH_COUNT] = {
    /* PH_SIL */ { 300, 1200, 2400,  80, 120, 180, 0.00f, 0.00f,  75 },
    /* PH_IY  */ { 280, 2250, 2900,  55,  90, 140, 0.90f, 0.00f,  95 },
    /* PH_IH  */ { 400, 1950, 2550,  60,  90, 140, 0.88f, 0.00f,  75 },
    /* PH_EH  */ { 550, 1770, 2490,  65, 100, 150, 0.90f, 0.00f,  85 },
    /* PH_AE  */ { 690, 1660, 2490,  75, 110, 160, 0.95f, 0.00f,  95 },
    /* PH_AA  */ { 730, 1090, 2440,  75, 100, 160, 0.95f, 0.00f, 100 },
    /* PH_AO  */ { 570,  840, 2410,  70,  95, 150, 0.92f, 0.00f,  95 },
    /* PH_UH  */ { 440, 1020, 2240,  65,  95, 150, 0.85f, 0.00f,  75 },
    /* PH_UW  */ { 310,  870, 2240,  55,  85, 140, 0.88f, 0.00f,  95 },
    /* PH_AH  */ { 520, 1190, 2390,  70, 100, 150, 0.82f, 0.00f,  65 },
    /* PH_ER  */ { 490, 1350, 1690,  65,  95, 120, 0.88f, 0.00f,  95 },
    /* PH_EY  */ { 480, 2050, 2650,  65,  95, 145, 0.92f, 0.00f, 105 },
    /* PH_AY  */ { 660, 1550, 2500,  70, 105, 155, 0.94f, 0.00f, 110 },
    /* PH_OW  */ { 450,  900, 2350,  65,  90, 145, 0.92f, 0.00f, 105 },
    /* PH_M   */ { 280, 1100, 2200,  80, 140, 200, 0.50f, 0.00f,  70 },
    /* PH_N   */ { 280, 1600, 2400,  80, 140, 200, 0.50f, 0.00f,  65 },
    /* PH_L   */ { 360, 1050, 2550,  70, 110, 170, 0.72f, 0.00f,  70 },
    /* PH_R   */ { 420, 1300, 1650,  70, 100, 130, 0.72f, 0.00f,  65 },
    /* PH_W   */ { 300,  700, 2200,  65,  90, 160, 0.75f, 0.00f,  65 },
    /* PH_Y   */ { 280, 2150, 2900,  65,  95, 150, 0.75f, 0.00f,  65 },
    /* PH_V   */ { 300, 1300, 2300,  90, 160, 240, 0.40f, 0.25f,  65 },
    /* PH_Z   */ { 300, 1700, 3800,  90, 160, 280, 0.42f, 0.35f,  70 },
    /* PH_DH  */ { 320, 1500, 2500,  90, 150, 220, 0.45f, 0.18f,  55 },
    /* PH_B   */ { 220,  900, 2100,  90, 150, 220, 0.35f, 0.12f,  50 },
    /* PH_D   */ { 240, 1750, 2600,  90, 150, 220, 0.35f, 0.15f,  50 },
    /* PH_G   */ { 240, 1400, 2200,  90, 150, 220, 0.35f, 0.15f,  52 },
    /* PH_F   */ { 400, 1400, 2800, 150, 250, 400, 0.00f, 0.45f,  75 },
    /* PH_S   */ { 500, 2000, 4500, 150, 250, 400, 0.00f, 0.65f,  85 },
    /* PH_SH  */ { 450, 1900, 2800, 140, 220, 320, 0.00f, 0.60f,  85 },
    /* PH_TH  */ { 400, 1600, 2600, 150, 250, 380, 0.00f, 0.38f,  70 },
    /* PH_HH  */ { 500, 1500, 2500, 140, 220, 300, 0.00f, 0.35f,  60 },
    /* PH_P   */ { 300, 1000, 2200, 140, 220, 300, 0.00f, 0.32f,  52 },
    /* PH_T   */ { 350, 1800, 3200, 140, 220, 350, 0.00f, 0.40f,  52 },
    /* PH_K   */ { 350, 1450, 2400, 140, 220, 320, 0.00f, 0.38f,  55 },
    /* PH_CH  */ { 400, 1950, 2900, 140, 220, 320, 0.00f, 0.58f,  75 },
};

typedef struct {
    float y1, y2;
} BiquadState;

struct VoiceTts {
    VoiceTtsConfig cfg;
    VoicePersonaId persona;
    volatile bool  abort_requested;
    bool           in_think_block;
    char           tag_tail[16];
    BiquadState    res1, res2, res3;
    float          glottal_phase;
    float          vibrato_phase;
    float          warmth_lp;
    uint32_t       noise_rng;
    PhonemeParams  prev_params;
    char           stream_buf[128];
    size_t         stream_len;
};

static inline float next_noise(uint32_t* rng) {
    uint32_t x = *rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *rng = x;
    return ((float)(int32_t)(x & 0xFFFFU) / 32768.0f) - 1.0f;
}

static inline float biquad_resonator(BiquadState* st, float x, float freq, float bw) {
    const float sr = (float)VOICE_SAMPLE_RATE_HZ;
    const float r  = expf(-(float)M_PI * bw / sr);
    const float c  = -r * r;
    const float b  = 2.0f * r * cosf(2.0f * (float)M_PI * freq / sr);
    const float a  = 1.0f - b - c;
    const float y  = a * x + b * st->y1 + c * st->y2;
    st->y2 = st->y1;
    st->y1 = y;
    return y;
}

/* Built-in exception table for digits & common irregular assistant words */
typedef struct {
    const char* word;
    const char* pron;  /* Simple phonetic spelling fed to rule G2P */
} WordPron;

static const WordPron kExceptions[] = {
    {"0", "zero"}, {"1", "wun"}, {"2", "too"}, {"3", "three"}, {"4", "for"},
    {"5", "faiv"}, {"6", "siks"}, {"7", "seven"}, {"8", "eit"}, {"9", "nain"},
    {"wifi", "waifai"}, {"the", "dhah"}, {"is", "iz"}, {"are", "ar"},
    {"you", "yoo"}, {"your", "yor"}, {"have", "hav"}, {"don't", "dont"},
    {"dont", "dont"}, {"sorry", "sari"}, {"memory", "memori"},
    {"password", "paswerd"}, {"code", "kod"}, {"phone", "fon"},
    {"schedule", "skejool"}, {"scheduled", "skejoolt"}, {"thursday", "therzdei"},
    {"tuesday", "toozdei"}, {"wednesday", "wenzdei"}, {"monday", "mandai"},
    {"friday", "fraidei"}, {"degrees", "digreez"}, {"celsius", "selsias"},
    {"am", "ei em"}, {"pm", "pee em"}, {"esp32", "ee es pee thertee too"},
    {"quantum", "kwantam"}, {"photon", "foton"}, {"electron", "elektron"},
    {"proton", "proton"}, {"neutron", "nootron"}, {"bohr", "bor"},
    {"planck", "plank"}, {"schrodinger", "shroedinger"}, {"heisenberg", "haizenberg"},
    {"hamiltonian", "hamiltonian"}, {"lagrangian", "lagranjian"}, {"eigenvalue", "aigenvalyoo"},
    {"maxwell", "makswel"}, {"boltzmann", "boltsman"}, {"entropy", "entropi"},
    {"fermi", "fermi"}, {"dirac", "dirak"}, {"pauli", "powli"},
    {"lorentz", "lorents"}, {"joule", "jool"}, {"hertz", "herts"},
    {"kelvin", "kelvin"}, {"newton", "nooton"}, {"coulomb", "koolom"},
    {"faraday", "faradei"}, {"tesla", "tesla"}, {"lambda", "lambda"},
    {"omega", "omega"}, {"alpha", "alfa"}, {"beta", "beta"},
    {"gamma", "gamma"}, {"delta", "delta"}, {"sigma", "sigma"},
    {"theta", "theta"}, {"psi", "sai"}, {"phi", "fai"},
    {"ev", "elektron volts"}, {"hbar", "eich bar"},
    {NULL, NULL}
};

static size_t word_to_phonemes(const char* word, PhonemeId* out, size_t cap) {
    /* Normalize lowercase */
    char clean[48];
    size_t clen = 0;
    for (size_t i = 0; word[i] && clen + 1 < sizeof(clean); ++i) {
        char c = (char)tolower((unsigned char)word[i]);
        if (isalnum((unsigned char)c) || c == '\'') clean[clen++] = c;
    }
    clean[clen] = '\0';
    if (clen == 0) return 0;

    /* Check exception dictionary */
    const char* src = clean;
    for (int i = 0; kExceptions[i].word != NULL; ++i) {
        if (strcmp(clean, kExceptions[i].word) == 0) {
            src = kExceptions[i].pron;
            break;
        }
    }

    size_t n = 0;
    const size_t slen = strlen(src);
    for (size_t i = 0; i < slen && n < cap; ++i) {
        const char c  = src[i];
        const char c2 = (i + 1 < slen) ? src[i + 1] : '\0';

        /* Digit expansion inside mixed alphanumeric tokens (e.g., "H2O" / "E1") */
        if (c >= '0' && c <= '9') {
            char dstr[2] = {c, '\0'};
            n += word_to_phonemes(dstr, out + n, cap - n);
            continue;
        }

        /* Common English digraphs */
        if (c == 's' && c2 == 'h') { out[n++] = PH_SH; ++i; continue; }
        if (c == 'c' && c2 == 'h') { out[n++] = PH_CH; ++i; continue; }
        if (c == 't' && c2 == 'h') { out[n++] = PH_TH; ++i; continue; }
        if (c == 'd' && c2 == 'h') { out[n++] = PH_DH; ++i; continue; }
        if (c == 'p' && c2 == 'h') { out[n++] = PH_F;  ++i; continue; }
        if (c == 'e' && c2 == 'e') { out[n++] = PH_IY; ++i; continue; }
        if (c == 'o' && c2 == 'o') { out[n++] = PH_UW; ++i; continue; }
        if (c == 'a' && c2 == 'i') { out[n++] = PH_AY; ++i; continue; }
        if (c == 'e' && c2 == 'i') { out[n++] = PH_EY; ++i; continue; }
        if (c == 'e' && c2 == 'r') { out[n++] = PH_ER; ++i; continue; }
        if (c == 'o' && c2 == 'w') { out[n++] = PH_OW; ++i; continue; }
        if (c == ' ')              { out[n++] = PH_SIL; continue; }

        switch (c) {
            case 'a': out[n++] = PH_AE; break;
            case 'e': if (i + 1 < slen) out[n++] = PH_EH; break; /* skip silent final e */
            case 'i': out[n++] = PH_IH; break;
            case 'o': out[n++] = PH_AO; break;
            case 'u': out[n++] = PH_AH; break;
            case 'b': out[n++] = PH_B;  break;
            case 'c': out[n++] = (c2 == 'e' || c2 == 'i') ? PH_S : PH_K; break;
            case 'd': out[n++] = PH_D;  break;
            case 'f': out[n++] = PH_F;  break;
            case 'g': out[n++] = PH_G;  break;
            case 'h': out[n++] = PH_HH; break;
            case 'j': out[n++] = PH_CH; break;
            case 'k': out[n++] = PH_K;  break;
            case 'l': out[n++] = PH_L;  break;
            case 'm': out[n++] = PH_M;  break;
            case 'n': out[n++] = PH_N;  break;
            case 'p': out[n++] = PH_P;  break;
            case 'q': out[n++] = PH_K;  break;
            case 'r': out[n++] = PH_R;  break;
            case 's': out[n++] = PH_S;  break;
            case 't': out[n++] = PH_T;  break;
            case 'v': out[n++] = PH_V;  break;
            case 'w': out[n++] = PH_W;  break;
            case 'x': if (n + 1 < cap) { out[n++] = PH_K; out[n++] = PH_S; } break;
            case 'y': out[n++] = (i == 0) ? PH_Y : PH_IY; break;
            case 'z': out[n++] = PH_Z;  break;
            default: break;
        }
    }
    return n;
}

static size_t synth_phoneme(VoiceTts* tts,
                            PhonemeId pid,
                            float f0_hz,
                            VoiceTtsPcmCallback on_pcm,
                            void* user_ctx) {
    const PhonemeParams target = kPhonemeTable[pid];
    const float speed = (tts->cfg.speed > 0.4f) ? tts->cfg.speed : 1.0f;
    size_t n_samples = (size_t)((float)target.dur_ms * (float)VOICE_SAMPLE_RATE_HZ / (1000.0f * speed));
    if (n_samples < 64) n_samples = 64;

    int16_t chunk[256];
    size_t chunk_pos = 0;
    const size_t trans_samples = (n_samples / 4 > 160) ? 160 : (n_samples / 4);
    const float dt = 1.0f / (float)VOICE_SAMPLE_RATE_HZ;
    const float gain = 14000.0f * tts->cfg.volume;

    const float fscale = (tts->cfg.formant_scale >= 0.85f && tts->cfg.formant_scale <= 1.35f)
                             ? tts->cfg.formant_scale : 1.16f;

    for (size_t i = 0; i < n_samples; ++i) {
        if (tts->abort_requested) break;
        /* Smooth linear formant coarticulation transition over first 25% of phoneme */
        float alpha = (trans_samples > 0 && i < trans_samples)
                          ? ((float)i / (float)trans_samples)
                          : 1.0f;
        float f1 = (tts->prev_params.f1 + alpha * (target.f1 - tts->prev_params.f1)) * fscale;
        float f2 = (tts->prev_params.f2 + alpha * (target.f2 - tts->prev_params.f2)) * fscale;
        float f3 = (tts->prev_params.f3 + alpha * (target.f3 - tts->prev_params.f3)) * fscale;
        if (f1 > 6800.0f) f1 = 6800.0f;
        if (f2 > 6800.0f) f2 = 6800.0f;
        if (f3 > 7200.0f) f3 = 7200.0f;
        const float b1 = (tts->prev_params.b1 + alpha * (target.b1 - tts->prev_params.b1)) * 1.08f;
        const float b2 = (tts->prev_params.b2 + alpha * (target.b2 - tts->prev_params.b2)) * 1.08f;
        const float b3 = (tts->prev_params.b3 + alpha * (target.b3 - tts->prev_params.b3)) * 1.08f;

        /* Soft young-female glottal pulse + subtle 5.4 Hz natural vocal micro-vibrato */
        tts->vibrato_phase += 5.4f * dt;
        if (tts->vibrato_phase >= 1.0f) tts->vibrato_phase -= 1.0f;
        const float f0_mod = f0_hz * (1.0f + 0.0065f * sinf(6.283185f * tts->vibrato_phase));
        tts->glottal_phase += f0_mod * dt;
        if (tts->glottal_phase >= 1.0f) tts->glottal_phase -= 1.0f;
        const float glottal = (tts->glottal_phase < 0.52f)
                                  ? sinf((float)M_PI * (tts->glottal_phase / 0.52f))
                                  : -0.18f * sinf((float)M_PI * ((tts->glottal_phase - 0.52f) / 0.48f));
        const float breath = (target.voice_amp > 0.5f) ? (0.04f * next_noise(&tts->noise_rng)) : 0.0f;
        const float src = glottal * target.voice_amp + breath + next_noise(&tts->noise_rng) * target.noise_amp;

        /* 3-formant parallel/cascade hybrid bank + warm 1-pole lip-radiation smoothing */
        const float y1 = biquad_resonator(&tts->res1, src, f1, b1);
        const float y2 = biquad_resonator(&tts->res2, y1 + 0.35f * src, f2, b2);
        const float y3 = biquad_resonator(&tts->res3, y2 + 0.15f * src, f3, b3);

        /* 4 ms (64-sample) raised-cosine edge taper eliminates click artifacts */
        float env = 1.0f;
        if (pid == PH_SIL) {
            env = 0.0f;
        } else {
            const size_t edge = (n_samples >= 128U) ? 64U : (n_samples / 2U);
            if (edge > 0U && i < edge) {
                env = 0.5f - 0.5f * cosf((float)M_PI * (float)i / (float)edge);
            } else if (edge > 0U && i + edge >= n_samples) {
                const size_t rem = n_samples - 1U - i;
                env = 0.5f - 0.5f * cosf((float)M_PI * (float)rem / (float)edge);
            }
        }
        const float raw_s = (0.55f * y1 + 0.35f * y2 + 0.20f * y3) * env * gain;
        tts->warmth_lp = 0.72f * raw_s + 0.28f * tts->warmth_lp;
        float sample = tts->warmth_lp;
        if (sample > 32767.0f) sample = 32767.0f;
        if (sample < -32767.0f) sample = -32767.0f;
        chunk[chunk_pos++] = (int16_t)sample;

        if (chunk_pos == 256) {
            if (on_pcm && !tts->abort_requested) on_pcm(chunk, chunk_pos, user_ctx);
            chunk_pos = 0;
            if (tts->abort_requested) break;
        }
    }

    if (chunk_pos > 0 && on_pcm && !tts->abort_requested) {
        on_pcm(chunk, chunk_pos, user_ctx);
    }
    tts->prev_params = target;
    return n_samples;
}

VoiceTtsConfig voice_tts_default_config(void) {
    VoiceTtsConfig cfg;
    cfg.pitch_hz      = 214.0f;  /* Warm, sweet Indian-English young female fundamental F0 */
    cfg.formant_scale = 1.13f;   /* Soft natural female vocal-tract formant scaling */
    cfg.speed         = 0.86f;   /* Unhurried, clear conversational speaking pace */
    cfg.volume        = 0.80f;
    return cfg;
}

VoiceTts* voice_tts_create(const VoiceTtsConfig* user_cfg) {
    VoiceTts* tts = (VoiceTts*)calloc(1, sizeof(VoiceTts));
    if (!tts) return NULL;
    tts->cfg             = user_cfg ? *user_cfg : voice_tts_default_config();
    tts->persona         = VOICE_PERSONA_NATF_MENTOR;
    tts->abort_requested = false;
    tts->in_think_block  = false;
    tts->noise_rng       = 0x12345678U;
    tts->prev_params     = kPhonemeTable[PH_SIL];
    return tts;
}

void voice_tts_destroy(VoiceTts* tts) {
    free(tts);
}

void voice_tts_set_prosody(VoiceTts* tts, float pitch_hz, float speed) {
    if (!tts) return;
    if (pitch_hz >= 140.0f && pitch_hz <= 300.0f) tts->cfg.pitch_hz = pitch_hz;
    if (speed >= 0.6f && speed <= 1.6f) tts->cfg.speed = speed;
}

void voice_tts_set_persona(VoiceTts* tts, VoicePersonaId persona) {
    if (!tts) return;
    tts->persona = persona;
    switch (persona) {
        case VOICE_PERSONA_NATF_COACH:
            tts->cfg.pitch_hz      = 228.0f;
            tts->cfg.formant_scale = 1.15f;
            tts->cfg.speed         = 0.94f;
            break;
        case VOICE_PERSONA_NATF_GENTLE:
            tts->cfg.pitch_hz      = 206.0f;
            tts->cfg.formant_scale = 1.12f;
            tts->cfg.speed         = 0.80f;
            break;
        case VOICE_PERSONA_NATM_PROF:
            tts->cfg.pitch_hz      = 148.0f;
            tts->cfg.formant_scale = 0.96f;
            tts->cfg.speed         = 0.88f;
            break;
        case VOICE_PERSONA_NATF_MENTOR:
        default:
            tts->persona           = VOICE_PERSONA_NATF_MENTOR;
            tts->cfg.pitch_hz      = 214.0f;
            tts->cfg.formant_scale = 1.13f;
            tts->cfg.speed         = 0.86f;
            break;
    }
}

VoicePersonaId voice_tts_get_persona(const VoiceTts* tts) {
    return tts ? tts->persona : VOICE_PERSONA_NATF_MENTOR;
}

void voice_tts_request_abort(VoiceTts* tts) {
    if (tts) tts->abort_requested = true;
}

void voice_tts_clear_abort(VoiceTts* tts) {
    if (tts) tts->abort_requested = false;
}

bool voice_tts_was_aborted(const VoiceTts* tts) {
    return tts ? tts->abort_requested : false;
}

static size_t append_spoken_str(char* out, size_t pos, size_t cap, const char* s) {
    if (!out || !s || pos + 1 >= cap) return pos;
    for (size_t i = 0; s[i] != '\0' && pos + 1 < cap; ++i) {
        if (s[i] == ' ' && pos > 0 && out[pos - 1] == ' ') continue;
        out[pos++] = s[i];
    }
    out[pos] = '\0';
    return pos;
}

size_t voice_tts_normalize_spoken_math(const char* in_text, char* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (!in_text) return 0;

    size_t pos = 0;
    bool in_think = false;
    const size_t n = strlen(in_text);
    for (size_t i = 0; i < n && pos + 1 < out_cap; ) {
        if (!in_think && strncmp(in_text + i, "<think>", 7) == 0) {
            in_think = true;
            i += 7;
            continue;
        }
        if (in_think) {
            if (strncmp(in_text + i, "</think>", 8) == 0) {
                in_think = false;
                i += 8;
            } else {
                ++i;
            }
            continue;
        }
        if (strncmp(in_text + i, "^dag", 4) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, " dagger");
            i += 4;
            continue;
        }
        if (strncmp(in_text + i, "^2", 2) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, " squared");
            i += 2;
            continue;
        }
        if (strncmp(in_text + i, "^3", 2) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, " cubed");
            i += 2;
            continue;
        }
        if (strncmp(in_text + i, "sqrt(", 5) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, "square root of ");
            i += 5;
            continue;
        }
        if (strncmp(in_text + i, "sin(", 4) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, "sine of ");
            i += 4;
            continue;
        }
        if (strncmp(in_text + i, "cos(", 4) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, "cosine of ");
            i += 4;
            continue;
        }
        if (strncmp(in_text + i, "tan(", 4) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, "tangent of ");
            i += 4;
            continue;
        }
        if (strncmp(in_text + i, "ln(", 3) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, "natural log of ");
            i += 3;
            continue;
        }
        if (strncmp(in_text + i, "exp(", 4) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, "exponential of ");
            i += 4;
            continue;
        }
        if (strncmp(in_text + i, "m/s", 3) == 0 && !isalnum((unsigned char)in_text[i + 3])) {
            pos = append_spoken_str(out_buf, pos, out_cap, "meters per second");
            i += 3;
            continue;
        }
        if (strncmp(in_text + i, "MeV", 3) == 0 && !isalnum((unsigned char)in_text[i + 3])) {
            pos = append_spoken_str(out_buf, pos, out_cap, "mega electron volts");
            i += 3;
            continue;
        }
        if (strncmp(in_text + i, "1/2", 3) == 0 && !isalnum((unsigned char)in_text[i + 3])) {
            pos = append_spoken_str(out_buf, pos, out_cap, "one half");
            i += 3;
            continue;
        }
        if (strncmp(in_text + i, "hbar", 4) == 0 &&
            (i == 0 || !isalnum((unsigned char)in_text[i - 1])) &&
            !isalnum((unsigned char)in_text[i + 4])) {
            pos = append_spoken_str(out_buf, pos, out_cap, "h bar");
            i += 4;
            continue;
        }
        if (strncmp(in_text + i, "eV", 2) == 0 &&
            (i == 0 || !isalnum((unsigned char)in_text[i - 1])) &&
            !isalnum((unsigned char)in_text[i + 2])) {
            pos = append_spoken_str(out_buf, pos, out_cap, "electron volts");
            i += 2;
            continue;
        }
        if (strncmp(in_text + i, "->", 2) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, " yields ");
            i += 2;
            continue;
        }
        if (strncmp(in_text + i, ">=", 2) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, " greater than or equal to ");
            i += 2;
            continue;
        }
        if (strncmp(in_text + i, "<=", 2) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, " less than or equal to ");
            i += 2;
            continue;
        }
        if (strncmp(in_text + i, "!=", 2) == 0) {
            pos = append_spoken_str(out_buf, pos, out_cap, " not equal to ");
            i += 2;
            continue;
        }
        const char ch = in_text[i];
        if (ch == '~') { pos = append_spoken_str(out_buf, pos, out_cap, " approximately "); ++i; continue; }
        if (ch == '=') { pos = append_spoken_str(out_buf, pos, out_cap, " equals "); ++i; continue; }
        if (ch == '/') { pos = append_spoken_str(out_buf, pos, out_cap, " over "); ++i; continue; }
        if (ch == '*') {
            if (i + 1 < n && in_text[i + 1] == '*') { i += 2; continue; }
            pos = append_spoken_str(out_buf, pos, out_cap, " times ");
            ++i;
            continue;
        }
        if (ch == '+') { pos = append_spoken_str(out_buf, pos, out_cap, " plus "); ++i; continue; }
        if (ch == '-' && i + 1 < n && (isdigit((unsigned char)in_text[i + 1]) || in_text[i + 1] == ' ')) {
            pos = append_spoken_str(out_buf, pos, out_cap, " minus ");
            ++i;
            continue;
        }
        if (ch == '`' || ch == '#' || ch == '|' || ch == '(' || ch == ')') {
            pos = append_spoken_str(out_buf, pos, out_cap, " ");
            ++i;
            continue;
        }
        if (ch == '_') { pos = append_spoken_str(out_buf, pos, out_cap, " "); ++i; continue; }
        if (ch == '\r' || ch == '\n') { pos = append_spoken_str(out_buf, pos, out_cap, " "); ++i; continue; }
        if (ch == ' ' && (pos == 0 || out_buf[pos - 1] == ' ')) { ++i; continue; }
        out_buf[pos++] = ch;
        out_buf[pos] = '\0';
        ++i;
    }
    while (pos > 0 && out_buf[pos - 1] == ' ') out_buf[--pos] = '\0';
    return pos;
}

size_t voice_tts_synthesize(VoiceTts* tts,
                            const char* text,
                            VoiceTtsPcmCallback on_pcm,
                            void* user_ctx) {
    if (!tts || !text || tts->abort_requested) return 0;

    char spoken[512];
    const size_t spoken_len = voice_tts_normalize_spoken_math(text, spoken, sizeof(spoken));
    if (spoken_len == 0) return 0;

    PhonemeId seq[256];
    size_t seq_len = 0;

    const char* p = spoken;
    while (*p && seq_len + 16 < 256) {
        while (*p && isspace((unsigned char)*p)) ++p;
        if (!*p) break;

        char word[48];
        size_t wlen = 0;
        bool ends_sentence = false;
        while (*p && !isspace((unsigned char)*p)) {
            if (*p == '.' || *p == '!' || *p == '?') ends_sentence = true;
            if (wlen + 1 < sizeof(word)) word[wlen++] = *p;
            ++p;
        }
        word[wlen] = '\0';

        seq_len += word_to_phonemes(word, seq + seq_len, 256 - seq_len);
        if (seq_len < 256) {
            seq[seq_len++] = PH_SIL;
            if (ends_sentence && seq_len < 256) seq[seq_len++] = PH_SIL;
        }
    }

    size_t total_samples = 0;
    const bool is_question = (spoken_len > 0 && spoken[spoken_len - 1] == '?');
    for (size_t i = 0; i < seq_len; ++i) {
        if (tts->abort_requested) break;
        /* Warm melodic Indian-English prosody: gentle wave intonation + soft rising question cadence */
        const float progress = (seq_len > 1) ? ((float)i / (float)(seq_len - 1)) : 0.0f;
        const float wave     = 0.035f * sinf(progress * 6.283185f);
        const float contour  = is_question ? (0.98f + 0.11f * progress + wave) : (1.03f - 0.09f * progress + wave);
        const float f0 = tts->cfg.pitch_hz * contour;
        total_samples += synth_phoneme(tts, seq[i], f0, on_pcm, user_ctx);
    }
    return total_samples;
}

void voice_tts_stream_reset(VoiceTts* tts) {
    if (!tts) return;
    tts->stream_len     = 0;
    tts->stream_buf[0]  = '\0';
    tts->in_think_block = false;
    tts->tag_tail[0]    = '\0';
}

size_t voice_tts_stream_push(VoiceTts* tts,
                             const char* token_piece,
                             VoiceTtsPcmCallback on_pcm,
                             void* user_ctx) {
    if (!tts || !token_piece || tts->abort_requested) return 0;
    size_t samples = 0;

    for (size_t i = 0; token_piece[i] != '\0'; ++i) {
        if (tts->abort_requested) break;
        const char ch = token_piece[i];

        /* Maintain tiny rolling tail to detect <think> and </think> across token chunks */
        size_t tlen = strlen(tts->tag_tail);
        if (tlen + 1 >= sizeof(tts->tag_tail)) {
            memmove(tts->tag_tail, tts->tag_tail + 1, tlen - 1);
            tlen--;
        }
        tts->tag_tail[tlen++] = ch;
        tts->tag_tail[tlen]   = '\0';

        if (!tts->in_think_block && tlen >= 7 && strcmp(tts->tag_tail + tlen - 7, "<think>") == 0) {
            tts->in_think_block = true;
            /* Strip any partial "<think" already appended into stream_buf */
            if (tts->stream_len >= 6) {
                tts->stream_len -= 6;
                tts->stream_buf[tts->stream_len] = '\0';
            } else {
                tts->stream_len = 0;
                tts->stream_buf[0] = '\0';
            }
            continue;
        }
        if (tts->in_think_block) {
            if (tlen >= 8 && strcmp(tts->tag_tail + tlen - 8, "</think>") == 0) {
                tts->in_think_block = false;
                tts->stream_len = 0;
                tts->stream_buf[0] = '\0';
            }
            continue;
        }

        if (tts->stream_len + 1 < sizeof(tts->stream_buf)) {
            tts->stream_buf[tts->stream_len++] = ch;
            tts->stream_buf[tts->stream_len]    = '\0';
        }
        /* Flush as soon as a complete word or punctuation boundary arrives! */
        if ((ch == ' ' || ch == '.' || ch == ',' || ch == '!' || ch == '?' || ch == '\n') &&
            tts->stream_len >= 2) {
            samples += voice_tts_synthesize(tts, tts->stream_buf, on_pcm, user_ctx);
            tts->stream_len    = 0;
            tts->stream_buf[0] = '\0';
        }
    }
    return samples;
}

size_t voice_tts_stream_flush(VoiceTts* tts,
                              VoiceTtsPcmCallback on_pcm,
                              void* user_ctx) {
    if (!tts || tts->stream_len == 0 || tts->abort_requested || tts->in_think_block) return 0;
    const size_t samples = voice_tts_synthesize(tts, tts->stream_buf, on_pcm, user_ctx);
    tts->stream_len    = 0;
    tts->stream_buf[0] = '\0';
    return samples;
}
