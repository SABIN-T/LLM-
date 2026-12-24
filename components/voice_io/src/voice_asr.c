#include "voice_asr.h"
#include "tiny_llm_simd.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASR_MAX_CTX_WORDS 64
#define ASR_MAX_CTX_LEN   32

#if defined(ESP_PLATFORM)
#include "esp_heap_caps.h"
#include "esp_partition.h"
#endif

#define ASR_MAX_TRANSCRIPT 256

typedef struct {
    float*  dw_weight;  /* [channels * kernel_size] */
    float*  dw_bias;    /* [channels] */
    float*  pw_scales;  /* [channels] */
    int8_t* pw_weight;  /* [channels * channels] 16-byte aligned for PIE SIMD */
    float*  pw_bias;    /* [channels] */
    float*  dw_ring;    /* [kernel_size * channels] causal streaming history */
    uint32_t ring_pos;
} AsrBlock;

struct VoiceAsr {
    VoiceAsrHeader hdr;
    size_t         ram_bytes;

    /* Stem causal Conv1D (n_mels -> channels, kernel=3, stride=2) */
    float   stem_scale;
    int8_t* stem_weight;  /* [channels * 3 * n_mels] */
    float*  stem_bias;    /* [channels] */
    float*  stem_ring;    /* [3 * n_mels] */
    uint32_t frame_count;

    AsrBlock* blocks;

    /* CTC classification head (channels -> n_classes) */
    float* head_weight;   /* [n_classes * channels] */
    float* head_bias;     /* [n_classes] */

    /* Reusable scratchpads (aligned for PIE SIMD) */
    float*   buf_a;       /* [channels] */
    float*   buf_b;       /* [channels] */
    int8_t*  act_q8;      /* [channels] 16-byte aligned */
    float*   act_scales;  /* [channels / 32] */
    int32_t* dot_scratch; /* [channels / 32] */

    /* Streaming CTC greedy decoder state */
    int32_t last_class;
    char    transcript[ASR_MAX_TRANSCRIPT];
    size_t  transcript_len;

    /* Kroko-style contextual biasing table for textbook terms */
    char    ctx_words[ASR_MAX_CTX_WORDS][ASR_MAX_CTX_LEN];
    size_t  ctx_count;
};

static void* asr_alloc_aligned(size_t bytes, size_t* counter) {
    if (bytes == 0) return NULL;
    void* ptr = NULL;
#if defined(ESP_PLATFORM)
    ptr = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!ptr) ptr = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT);
#elif defined(_WIN32)
    ptr = _aligned_malloc(bytes, 16);
#else
    if (posix_memalign(&ptr, 16, bytes) != 0) ptr = NULL;
#endif
    if (ptr) {
        memset(ptr, 0, bytes);
        if (counter) *counter += bytes;
    }
    return ptr;
}

static void asr_free_aligned(void* ptr) {
    if (!ptr) return;
#if defined(ESP_PLATFORM)
    heap_caps_free(ptr);
#elif defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static char class_to_char(int32_t cls) {
    if (cls >= 1 && cls <= 26) return (char)('a' + (cls - 1));
    if (cls == 27) return ' ';
    if (cls == 28) return '\'';
    return '\0';
}

size_t voice_asr_ctc_collapse(const int32_t* class_ids,
                              size_t n_frames,
                              char* out_text,
                              size_t out_cap) {
    if (!out_text || out_cap == 0) return 0;
    size_t out_len = 0;
    int32_t prev = 0;  /* blank */

    for (size_t i = 0; i < n_frames; ++i) {
        const int32_t c = class_ids[i];
        if (c != 0 && c != prev) {
            const char ch = class_to_char(c);
            if (ch != '\0' && out_len + 1 < out_cap) {
                /* Avoid leading or double spaces */
                if (!(ch == ' ' && (out_len == 0 || out_text[out_len - 1] == ' '))) {
                    out_text[out_len++] = ch;
                }
            }
        }
        prev = c;
    }
    while (out_len > 0 && out_text[out_len - 1] == ' ') {
        --out_len;
    }
    out_text[out_len] = '\0';
    return out_len;
}

void voice_asr_free(VoiceAsr* asr) {
    if (!asr) return;
    asr_free_aligned(asr->stem_weight);
    asr_free_aligned(asr->stem_bias);
    asr_free_aligned(asr->stem_ring);
    if (asr->blocks) {
        for (uint32_t b = 0; b < asr->hdr.n_blocks; ++b) {
            asr_free_aligned(asr->blocks[b].dw_weight);
            asr_free_aligned(asr->blocks[b].dw_bias);
            asr_free_aligned(asr->blocks[b].pw_scales);
            asr_free_aligned(asr->blocks[b].pw_weight);
            asr_free_aligned(asr->blocks[b].pw_bias);
            asr_free_aligned(asr->blocks[b].dw_ring);
        }
        free(asr->blocks);
    }
    asr_free_aligned(asr->head_weight);
    asr_free_aligned(asr->head_bias);
    asr_free_aligned(asr->buf_a);
    asr_free_aligned(asr->buf_b);
    asr_free_aligned(asr->act_q8);
    asr_free_aligned(asr->act_scales);
    asr_free_aligned(asr->dot_scratch);
    free(asr);
}

typedef struct {
    FILE* fp;
#if defined(ESP_PLATFORM)
    const esp_partition_t* part;
#endif
    size_t offset;
} VmodReader;

static bool vmod_read(VmodReader* r, void* dst, size_t len) {
    if (r->fp) {
        if (fread(dst, 1, len, r->fp) != len) return false;
        r->offset += len;
        return true;
    }
#if defined(ESP_PLATFORM)
    if (r->part) {
        if (esp_partition_read(r->part, r->offset, dst, len) != ESP_OK) return false;
        r->offset += len;
        return true;
    }
#endif
    return false;
}

bool voice_asr_init(VoiceAsr** out_asr, const VoiceAsrConfig* cfg) {
    if (!out_asr) return false;
    *out_asr = NULL;

    VmodReader reader;
    memset(&reader, 0, sizeof(reader));

    if (cfg && cfg->model_path && cfg->model_path[0] != '\0') {
        reader.fp = fopen(cfg->model_path, "rb");
        if (!reader.fp) return false;
    } else {
#if defined(ESP_PLATFORM)
        const char* label = (cfg && cfg->partition_label && cfg->partition_label[0])
                                ? cfg->partition_label
                                : VOICE_MODEL_PARTITION;
        reader.part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, label);
        if (!reader.part) return false;
#else
        return false;
#endif
    }

    VoiceAsr* asr = (VoiceAsr*)calloc(1, sizeof(VoiceAsr));
    if (!asr) {
        if (reader.fp) fclose(reader.fp);
        return false;
    }

    if (!vmod_read(&reader, &asr->hdr, sizeof(VoiceAsrHeader)) ||
        asr->hdr.magic != VMOD_MAGIC || asr->hdr.version != VMOD_VERSION ||
        asr->hdr.n_mels != VOICE_NUM_MEL_BINS ||
        asr->hdr.channels == 0 || (asr->hdr.channels % 32U) != 0 ||
        asr->hdr.kernel_size == 0 || asr->hdr.kernel_size > 15 ||
        asr->hdr.n_classes != VOICE_ASR_NUM_CLASSES || asr->hdr.stride == 0) {
        if (reader.fp) fclose(reader.fp);
        voice_asr_free(asr);
        return false;
    }

    const uint32_t C = asr->hdr.channels;
    const uint32_t K = asr->hdr.kernel_size;
    const uint32_t M = asr->hdr.n_mels;
    const uint32_t B = asr->hdr.n_blocks;

    /* Load stem weights */
    const size_t stem_w_bytes = (size_t)C * 3U * M;
    asr->stem_weight = (int8_t*)asr_alloc_aligned(stem_w_bytes, &asr->ram_bytes);
    asr->stem_bias   = (float*)asr_alloc_aligned((size_t)C * sizeof(float), &asr->ram_bytes);
    asr->stem_ring   = (float*)asr_alloc_aligned(3U * M * sizeof(float), &asr->ram_bytes);

    bool ok = asr->stem_weight && asr->stem_bias && asr->stem_ring &&
              vmod_read(&reader, &asr->stem_scale, sizeof(float)) &&
              vmod_read(&reader, asr->stem_weight, stem_w_bytes) &&
              vmod_read(&reader, asr->stem_bias, (size_t)C * sizeof(float));

    /* Load causal depthwise-separable Conv1D blocks */
    asr->blocks = (AsrBlock*)calloc(B, sizeof(AsrBlock));
    ok = ok && (asr->blocks != NULL);
    for (uint32_t i = 0; ok && i < B; ++i) {
        AsrBlock* blk = &asr->blocks[i];
        blk->dw_weight = (float*)asr_alloc_aligned((size_t)C * K * sizeof(float), &asr->ram_bytes);
        blk->dw_bias   = (float*)asr_alloc_aligned((size_t)C * sizeof(float), &asr->ram_bytes);
        blk->pw_scales = (float*)asr_alloc_aligned((size_t)C * sizeof(float), &asr->ram_bytes);
        blk->pw_weight = (int8_t*)asr_alloc_aligned((size_t)C * C, &asr->ram_bytes);
        blk->pw_bias   = (float*)asr_alloc_aligned((size_t)C * sizeof(float), &asr->ram_bytes);
        blk->dw_ring   = (float*)asr_alloc_aligned((size_t)K * C * sizeof(float), &asr->ram_bytes);

        ok = blk->dw_weight && blk->dw_bias && blk->pw_scales &&
             blk->pw_weight && blk->pw_bias && blk->dw_ring &&
             vmod_read(&reader, blk->dw_weight, (size_t)C * K * sizeof(float)) &&
             vmod_read(&reader, blk->dw_bias, (size_t)C * sizeof(float)) &&
             vmod_read(&reader, blk->pw_scales, (size_t)C * sizeof(float)) &&
             vmod_read(&reader, blk->pw_weight, (size_t)C * C) &&
             vmod_read(&reader, blk->pw_bias, (size_t)C * sizeof(float));
    }

    /* Load CTC head */
    asr->head_weight = (float*)asr_alloc_aligned((size_t)asr->hdr.n_classes * C * sizeof(float), &asr->ram_bytes);
    asr->head_bias   = (float*)asr_alloc_aligned((size_t)asr->hdr.n_classes * sizeof(float), &asr->ram_bytes);
    ok = ok && asr->head_weight && asr->head_bias &&
         vmod_read(&reader, asr->head_weight, (size_t)asr->hdr.n_classes * C * sizeof(float)) &&
         vmod_read(&reader, asr->head_bias, (size_t)asr->hdr.n_classes * sizeof(float));

    if (reader.fp) fclose(reader.fp);

    /* Allocate streaming scratchpads */
    asr->buf_a       = (float*)asr_alloc_aligned((size_t)C * sizeof(float), &asr->ram_bytes);
    asr->buf_b       = (float*)asr_alloc_aligned((size_t)C * sizeof(float), &asr->ram_bytes);
    asr->act_q8      = (int8_t*)asr_alloc_aligned(C, &asr->ram_bytes);
    asr->act_scales  = (float*)asr_alloc_aligned((size_t)(C / 32U) * sizeof(float), &asr->ram_bytes);
    asr->dot_scratch = (int32_t*)asr_alloc_aligned((size_t)(C / 32U) * sizeof(int32_t), &asr->ram_bytes);

    if (!ok || !asr->buf_a || !asr->buf_b || !asr->act_q8 || !asr->act_scales || !asr->dot_scratch) {
        voice_asr_free(asr);
        return false;
    }

    voice_asr_reset(asr);
    *out_asr = asr;
    return true;
}

void voice_asr_reset(VoiceAsr* asr) {
    if (!asr) return;
    memset(asr->stem_ring, 0, 3U * asr->hdr.n_mels * sizeof(float));
    for (uint32_t b = 0; b < asr->hdr.n_blocks; ++b) {
        memset(asr->blocks[b].dw_ring, 0,
               (size_t)asr->hdr.kernel_size * asr->hdr.channels * sizeof(float));
        asr->blocks[b].ring_pos = 0;
    }
    asr->frame_count    = 0;
    asr->last_class     = 0;
    asr->transcript_len = 0;
    asr->transcript[0]  = '\0';
}

static inline float relu6(float x) {
    if (x < 0.0f) return 0.0f;
    return (x > 6.0f) ? 6.0f : x;
}

void voice_asr_feed_frame(VoiceAsr* asr, const float* mel_40) {
    if (!asr || !mel_40) return;

    const uint32_t M = asr->hdr.n_mels;
    const uint32_t C = asr->hdr.channels;
    const uint32_t K = asr->hdr.kernel_size;
    const int n_blk32 = (int)(C / 32U);

    /* Shift 3-frame causal stem buffer */
    memmove(asr->stem_ring, asr->stem_ring + M, 2U * M * sizeof(float));
    memcpy(asr->stem_ring + 2U * M, mel_40, M * sizeof(float));
    asr->frame_count++;

    /* Stride-2 temporal subsampling (run network every 20 ms) */
    if ((asr->frame_count % asr->hdr.stride) != 0U) {
        return;
    }

    /* 1. Causal stem Conv1D: [3 * 40] -> [C] + ReLU6 */
    for (uint32_t oc = 0; oc < C; ++oc) {
        const int8_t* w = asr->stem_weight + (size_t)oc * (3U * M);
        float acc = asr->stem_bias[oc];
        for (uint32_t i = 0; i < 3U * M; ++i) {
            acc += asr->stem_ring[i] * ((float)w[i] * asr->stem_scale);
        }
        asr->buf_a[oc] = relu6(acc);
    }

    /* 2. Causal Residual Depthwise-Separable Conv1D blocks */
    for (uint32_t b = 0; b < asr->hdr.n_blocks; ++b) {
        AsrBlock* blk = &asr->blocks[b];
        const uint32_t cur_slot = blk->ring_pos;
        memcpy(blk->dw_ring + (size_t)cur_slot * C, asr->buf_a, (size_t)C * sizeof(float));

        /* 2a. Causal depthwise conv (kernel_size taps backwards in time) */
        for (uint32_t c = 0; c < C; ++c) {
            const float* dw_w = blk->dw_weight + (size_t)c * K;
            float acc = blk->dw_bias[c];
            for (uint32_t k = 0; k < K; ++k) {
                /* k=0 oldest, k=K-1 newest (causal) */
                const uint32_t lag = (K - 1U) - k;
                const uint32_t slot = (cur_slot + K - lag) % K;
                acc += blk->dw_ring[(size_t)slot * C + c] * dw_w[k];
            }
            asr->buf_b[c] = relu6(acc);
        }
        blk->ring_pos = (cur_slot + 1U) % K;

        /* 2b. Quantize activations & run PIE SIMD pointwise INT8 1x1 conv + residual */
        tiny_llm_quantize_row_q8(asr->buf_b, asr->act_q8, asr->act_scales, (int)C);
        for (uint32_t oc = 0; oc < C; ++oc) {
            const int8_t* pw_row = blk->pw_weight + (size_t)oc * C;
            tiny_llm_dot_s8_grouped(pw_row, asr->act_q8, asr->dot_scratch, n_blk32);
            float dot = 0.0f;
            for (int g = 0; g < n_blk32; ++g) {
                dot += (float)asr->dot_scratch[g] * asr->act_scales[g];
            }
            const float out_val = dot * blk->pw_scales[oc] + blk->pw_bias[oc];
            /* Residual skip + ReLU6 */
            asr->buf_a[oc] = relu6(asr->buf_a[oc] + out_val);
        }
    }

    /* 3. CTC classifier argmax + Oido v2 blank-frame shortcut (margin > 14.0f) */
    int32_t best_cls = 0;
    float best_val = -1e30f;
    float blank_val = -1e30f;
    float best_non_blank = -1e30f;
    for (uint32_t cls = 0; cls < asr->hdr.n_classes; ++cls) {
        const float* hw = asr->head_weight + (size_t)cls * C;
        float v = asr->head_bias[cls];
        for (uint32_t c = 0; c < C; ++c) {
            v += asr->buf_a[c] * hw[c];
        }
        if (cls == 0U) {
            blank_val = v;
        } else if (v > best_non_blank) {
            best_non_blank = v;
        }
        if (v > best_val) {
            best_val = v;
            best_cls = (int32_t)cls;
        }
    }
    if (best_cls == 0 && (blank_val - best_non_blank) > 14.0f) {
        asr->last_class = 0;
        return;
    }

    if (best_cls != 0 && best_cls != asr->last_class) {
        const char ch = class_to_char(best_cls);
        if (ch != '\0' && asr->transcript_len + 1 < ASR_MAX_TRANSCRIPT) {
            if (!(ch == ' ' && (asr->transcript_len == 0 ||
                                asr->transcript[asr->transcript_len - 1] == ' '))) {
                asr->transcript[asr->transcript_len++] = ch;
                asr->transcript[asr->transcript_len] = '\0';
            }
        }
    }
    asr->last_class = best_cls;
}

static int edit_distance_bounded(const char* a, size_t la, const char* b, size_t lb) {
    if (la > 31) la = 31;
    if (lb > 31) lb = 31;
    int prev[32], curr[32];
    for (size_t j = 0; j <= lb; ++j) prev[j] = (int)j;
    for (size_t i = 1; i <= la; ++i) {
        curr[0] = (int)i;
        for (size_t j = 1; j <= lb; ++j) {
            const int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int m = prev[j] + 1;
            if (curr[j - 1] + 1 < m) m = curr[j - 1] + 1;
            if (prev[j - 1] + cost < m) m = prev[j - 1] + cost;
            curr[j] = m;
        }
        memcpy(prev, curr, (lb + 1) * sizeof(int));
    }
    return prev[lb];
}

void voice_asr_clear_context(VoiceAsr* asr) {
    if (!asr) return;
    asr->ctx_count = 0U;
}

bool voice_asr_add_context_word(VoiceAsr* asr, const char* word) {
    if (!asr || !word) return false;
    char norm[ASR_MAX_CTX_LEN];
    size_t n = 0;
    for (size_t i = 0; word[i] != '\0' && n + 1 < ASR_MAX_CTX_LEN; ++i) {
        const unsigned char c = (unsigned char)word[i];
        if (isalpha(c)) norm[n++] = (char)tolower(c);
        else break;
    }
    norm[n] = '\0';
    if (n < 5) return false;
    for (size_t i = 0; i < asr->ctx_count; ++i) {
        if (strcmp(asr->ctx_words[i], norm) == 0) return true;
    }
    if (asr->ctx_count >= ASR_MAX_CTX_WORDS) return false;
    strcpy(asr->ctx_words[asr->ctx_count++], norm);
    return true;
}

size_t voice_asr_context_count(const VoiceAsr* asr) {
    return asr ? asr->ctx_count : 0U;
}

size_t voice_asr_finalize(VoiceAsr* asr, char* out_text, size_t out_cap) {
    if (!asr || !out_text || out_cap == 0) return 0;
    size_t len = asr->transcript_len;
    while (len > 0 && asr->transcript[len - 1] == ' ') {
        --len;
    }
    if (len >= out_cap) len = out_cap - 1;
    memcpy(out_text, asr->transcript, len);
    out_text[len] = '\0';

    /* Apply Kroko-style contextual biasing pass over decoded words */
    if (asr->ctx_count > 0 && len >= 5) {
        char out_biased[ASR_MAX_TRANSCRIPT];
        size_t o_pos = 0;
        size_t i = 0;
        while (i < len && o_pos + 1 < sizeof(out_biased)) {
            if (out_text[i] == ' ') {
                out_biased[o_pos++] = out_text[i++];
                continue;
            }
            const size_t w_start = i;
            while (i < len && out_text[i] != ' ') ++i;
            const size_t w_len = i - w_start;
            const char* chosen = out_text + w_start;
            size_t chosen_len = w_len;

            if (w_len >= 5) {
                int best_d = 3;
                for (size_t k = 0; k < asr->ctx_count; ++k) {
                    const char* cw = asr->ctx_words[k];
                    if (cw[0] != out_text[w_start]) continue;
                    const size_t cl = strlen(cw);
                    const int diff_l = (cl > w_len) ? (int)(cl - w_len) : (int)(w_len - cl);
                    if (diff_l > 2) continue;
                    const int d = edit_distance_bounded(out_text + w_start, w_len, cw, cl);
                    if (d > 0 && d < best_d) {
                        best_d = d;
                        chosen = cw;
                        chosen_len = cl;
                    }
                }
            }
            if (o_pos + chosen_len >= sizeof(out_biased) || o_pos + chosen_len >= out_cap) {
                break;
            }
            memcpy(out_biased + o_pos, chosen, chosen_len);
            o_pos += chosen_len;
        }
        out_biased[o_pos] = '\0';
        memcpy(out_text, out_biased, o_pos + 1);
        len = o_pos;
    }
    return len;
}

size_t voice_asr_ram_bytes(const VoiceAsr* asr) {
    return asr ? asr->ram_bytes : 0;
}
