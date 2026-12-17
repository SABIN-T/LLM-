#include "tiny_llm.h"
#include "tiny_llm_format.h"
#include "tiny_llm_simd.h"
#include "tiny_llm_tokenizer_priv.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(ESP_PLATFORM)
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#else
#include <time.h>
#endif

typedef struct {
    size_t wq_off;
    size_t wk_off;
    size_t wv_off;
    size_t wo_off;
    size_t w1_off;
    size_t w3_off;
    size_t w2_off;
} LayerOffsets;

struct TinyLlmContext {
    TllmHeader    hdr;
    uint32_t      head_dim;
    uint32_t      kv_dim;
    uint32_t      n_rep;
    uint32_t      max_batch;
    uint32_t      tile_rows;
    size_t        model_size_bytes;
    size_t        psram_bytes;
    bool          weights_in_psram;

    /* Backing weight reader: either host FILE*, ESP-IDF flash partition, or PSRAM buffer */
    FILE*         host_fp;
#if defined(ESP_PLATFORM)
    const esp_partition_t* flash_part;
#endif
    uint8_t*      resident_blob;

    /* Embedded BPE tokenizer */
    TinyTokenizer* tok;

    /* FP32 RMSNorm weights (loaded once into PSRAM) */
    float*        rms_att;     /* [n_layers * dim] */
    float*        rms_ffn;     /* [n_layers * dim] */
    float*        rms_final;   /* [dim] */

    /* Byte offsets into weight file/partition */
    size_t        tok_emb_off;
    size_t        lm_head_off;
    LayerOffsets* layers;

    /* INT8 KV Cache in PSRAM */
    int8_t*       k_cache;     /* [n_layers * max_seq_len * kv_dim] */
    int8_t*       v_cache;     /* [n_layers * max_seq_len * kv_dim] */
    float*        k_scales;    /* [n_layers * max_seq_len] */
    float*        v_scales;    /* [n_layers * max_seq_len] */

    /* Batched Prefill & Activation Buffers in PSRAM */
    float*        x_buf;       /* [max_batch * dim] */
    float*        x_norm;      /* [max_batch * dim] */
    float*        q_buf;       /* [max_batch * dim] */
    float*        k_tmp;       /* [max_batch * kv_dim] */
    float*        v_tmp;       /* [max_batch * kv_dim] */
    float*        h1_buf;      /* [max_batch * hidden_dim] */
    float*        h3_buf;      /* [max_batch * hidden_dim] */
    int8_t*       x_q8;        /* [max_batch * max(dim, hidden_dim)] 16-byte aligned */
    float*        x_scales;    /* [max_batch * (max(dim, hidden_dim)/32)] */
    float*        att_scores;  /* [max_seq_len] */
    float*        logits;      /* [vocab_size] */

    /* Flash tile read buffer (PSRAM/SRAM) + hot Internal SRAM row-unpack scratchpads */
    uint8_t*      tile_buf;    /* [tile_rows * max_row_bytes] */
    int8_t*       w_s8_sram;   /* [max(dim, hidden_dim)] 16-byte aligned in SRAM */
    float*        w_sc_sram;   /* [max(dim, hidden_dim)/32] in SRAM */
    int32_t*      dot_sram;    /* [max(dim, hidden_dim)/32] in SRAM */
};

/* ---------- Platform Allocation & Timing Helpers ---------- */

static void* alloc_aligned_psram(size_t bytes, size_t* counter) {
    if (bytes == 0) return NULL;
    void* ptr = NULL;
#if defined(ESP_PLATFORM)
    ptr = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!ptr) {
        ptr = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT);
    }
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

static void* alloc_aligned_sram(size_t bytes) {
    if (bytes == 0) return NULL;
    void* ptr = NULL;
#if defined(ESP_PLATFORM)
    ptr = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!ptr) {
        ptr = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT);
    }
#elif defined(_WIN32)
    ptr = _aligned_malloc(bytes, 16);
#else
    if (posix_memalign(&ptr, 16, bytes) != 0) ptr = NULL;
#endif
    if (ptr) memset(ptr, 0, bytes);
    return ptr;
}

static void free_aligned_mem(void* ptr) {
    if (!ptr) return;
#if defined(ESP_PLATFORM)
    heap_caps_free(ptr);
#elif defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static double now_ms(void) {
#if defined(ESP_PLATFORM)
    return (double)esp_timer_get_time() * 0.001;
#elif defined(_WIN32)
    return ((double)clock() * 1000.0) / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static bool read_model_bytes(const TinyLlmContext* ctx, size_t offset, void* dst, size_t len) {
    if (ctx->resident_blob) {
        if (offset + len > ctx->model_size_bytes) return false;
        memcpy(dst, ctx->resident_blob + offset, len);
        return true;
    }
    if (ctx->host_fp) {
        if (fseek(ctx->host_fp, (long)offset, SEEK_SET) != 0) return false;
        return fread(dst, 1, len, ctx->host_fp) == len;
    }
#if defined(ESP_PLATFORM)
    if (ctx->flash_part) {
        return esp_partition_read(ctx->flash_part, offset, dst, len) == ESP_OK;
    }
#endif
    return false;
}

/* ---------- Batched Flash-Streamed Matrix Multiplication ---------- */

static bool matmul_stream_batch(TinyLlmContext* ctx,
                                size_t mat_offset,
                                uint32_t out_dim,
                                uint32_t in_dim,
                                uint32_t batch_size,
                                const int8_t* x_q8,
                                const float* x_scales,
                                float* y_out) {
    const uint32_t quant_type = ctx->hdr.quant_type;
    const size_t row_bytes    = tllm_quant_row_bytes(in_dim, quant_type);
    const int n_blocks32      = (int)(in_dim / TLLM_GROUP_SIZE);
    const uint32_t tile_rows  = ctx->tile_rows;

    for (uint32_t r0 = 0; r0 < out_dim; r0 += tile_rows) {
        const uint32_t count = (r0 + tile_rows <= out_dim) ? tile_rows : (out_dim - r0);
        const size_t chunk_bytes = (size_t)count * row_bytes;
        const size_t chunk_off   = mat_offset + (size_t)r0 * row_bytes;

        const uint8_t* raw_tile = NULL;
        if (ctx->resident_blob) {
            raw_tile = ctx->resident_blob + chunk_off;
        } else {
            if (!read_model_bytes(ctx, chunk_off, ctx->tile_buf, chunk_bytes)) {
                return false;
            }
            raw_tile = ctx->tile_buf;
        }

        /* Unpack each weight row ONCE into 16-byte aligned Internal SRAM, then reuse across
         * ALL `batch_size` prompt tokens (amortizes flash I/O + nibble unpack by batch_size). */
        for (uint32_t dr = 0; dr < count; ++dr) {
            const uint32_t row = r0 + dr;
            const uint8_t* raw_row = raw_tile + (size_t)dr * row_bytes;

            if (quant_type == TLLM_QUANT_Q4_0) {
                tiny_llm_unpack_q4_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
            } else {
                tiny_llm_unpack_q8_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
            }

            for (uint32_t t = 0; t < batch_size; ++t) {
                const int8_t* xt  = x_q8 + (size_t)t * in_dim;
                const float*  xst = x_scales + (size_t)t * (size_t)n_blocks32;
                y_out[(size_t)t * out_dim + row] = tiny_llm_dot_unpacked_s8_q8(
                    ctx->w_s8_sram, ctx->w_sc_sram, xt, xst, ctx->dot_sram, n_blocks32);
            }
        }
    }
    return true;
}

/* ---------- Unified Forward Pass (B = 1 decode or B > 1 batched prefill) ---------- */

static bool forward_batch(TinyLlmContext* ctx,
                          const int32_t* tokens,
                          uint32_t batch_size,
                          uint32_t pos_start,
                          bool compute_logits) {
    const uint32_t dim        = ctx->hdr.dim;
    const uint32_t hidden_dim = ctx->hdr.hidden_dim;
    const uint32_t kv_dim     = ctx->kv_dim;
    const uint32_t n_heads    = ctx->hdr.n_heads;
    const uint32_t head_dim   = ctx->head_dim;
    const uint32_t n_layers   = ctx->hdr.n_layers;
    const uint32_t n_blocks_d = dim / TLLM_GROUP_SIZE;
    const uint32_t n_blocks_h = hidden_dim / TLLM_GROUP_SIZE;
    const size_t emb_row_bytes = tllm_quant_row_bytes(dim, ctx->hdr.quant_type);
    const float inv_sqrt_hd   = 1.0f / sqrtf((float)head_dim);

    if (batch_size == 0 || batch_size > ctx->max_batch ||
        pos_start + batch_size > ctx->hdr.max_seq_len) {
        return false;
    }

    /* 1. Token embedding lookup */
    for (uint32_t t = 0; t < batch_size; ++t) {
        int32_t tid = tokens[t];
        if (tid < 0 || (uint32_t)tid >= ctx->hdr.vocab_size) tid = 0;
        const size_t row_off = ctx->tok_emb_off + (size_t)tid * emb_row_bytes;
        if (!read_model_bytes(ctx, row_off, ctx->tile_buf, emb_row_bytes)) {
            return false;
        }
        tiny_llm_dequant_row_f32(ctx->tile_buf, ctx->hdr.quant_type,
                                 ctx->x_buf + (size_t)t * dim, (int)dim);
    }

    /* 2. Transformer layers */
    for (uint32_t l = 0; l < n_layers; ++l) {
        const float* rms_att_w = ctx->rms_att + (size_t)l * dim;
        const float* rms_ffn_w = ctx->rms_ffn + (size_t)l * dim;

        /* 2a. Pre-Attention RMSNorm + Q8 activation quantization */
        for (uint32_t t = 0; t < batch_size; ++t) {
            tiny_llm_rmsnorm(ctx->x_norm + (size_t)t * dim,
                             ctx->x_buf + (size_t)t * dim,
                             rms_att_w, (int)dim, ctx->hdr.rms_eps);
            tiny_llm_quantize_row_q8(ctx->x_norm + (size_t)t * dim,
                                     ctx->x_q8 + (size_t)t * dim,
                                     ctx->x_scales + (size_t)t * n_blocks_d,
                                     (int)dim);
        }

        /* 2b. Q, K, V projections (batched flash streaming) */
        if (!matmul_stream_batch(ctx, ctx->layers[l].wq_off, dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->q_buf)) return false;
        if (!matmul_stream_batch(ctx, ctx->layers[l].wk_off, kv_dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->k_tmp)) return false;
        if (!matmul_stream_batch(ctx, ctx->layers[l].wv_off, kv_dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->v_tmp)) return false;

        /* 2c. RoPE + INT8 KV cache update */
        const size_t layer_kv_base = (size_t)l * ctx->hdr.max_seq_len;
        for (uint32_t t = 0; t < batch_size; ++t) {
            const uint32_t pos = pos_start + t;
            float* qt = ctx->q_buf + (size_t)t * dim;
            float* kt = ctx->k_tmp + (size_t)t * kv_dim;
            float* vt = ctx->v_tmp + (size_t)t * kv_dim;

            tiny_llm_rope_apply(qt, (int)n_heads, (int)head_dim, (int)pos, ctx->hdr.rope_theta);
            tiny_llm_rope_apply(kt, (int)ctx->hdr.n_kv_heads, (int)head_dim, (int)pos, ctx->hdr.rope_theta);

            const size_t cache_slot = layer_kv_base + pos;
            ctx->k_scales[cache_slot] = tiny_llm_quantize_kv_vec(
                kt, ctx->k_cache + cache_slot * kv_dim, (int)kv_dim);
            ctx->v_scales[cache_slot] = tiny_llm_quantize_kv_vec(
                vt, ctx->v_cache + cache_slot * kv_dim, (int)kv_dim);
        }

        /* 2d. Causal Grouped-Query Attention (INT8 KV cache -> FP32 context) */
        for (uint32_t t = 0; t < batch_size; ++t) {
            const uint32_t pos = pos_start + t;
            const float* qt    = ctx->q_buf + (size_t)t * dim;
            float* att_out     = ctx->x_norm + (size_t)t * dim;

            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t kv_h = h / ctx->n_rep;
                const float* qh     = qt + (size_t)h * head_dim;

                for (uint32_t p = 0; p <= pos; ++p) {
                    const size_t slot = layer_kv_base + p;
                    const int8_t* kp  = ctx->k_cache + slot * kv_dim + (size_t)kv_h * head_dim;
                    const float ks    = ctx->k_scales[slot];
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        dot += qh[d] * (float)kp[d];
                    }
                    ctx->att_scores[p] = (dot * ks) * inv_sqrt_hd;
                }

                tiny_llm_softmax(ctx->att_scores, (int)(pos + 1));

                float* oh = att_out + (size_t)h * head_dim;
                memset(oh, 0, (size_t)head_dim * sizeof(float));
                for (uint32_t p = 0; p <= pos; ++p) {
                    const size_t slot = layer_kv_base + p;
                    const float w_att = ctx->att_scores[p] * ctx->v_scales[slot];
                    const int8_t* vp  = ctx->v_cache + slot * kv_dim + (size_t)kv_h * head_dim;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        oh[d] += w_att * (float)vp[d];
                    }
                }
            }
        }

        /* 2e. Attention output projection wo + residual */
        for (uint32_t t = 0; t < batch_size; ++t) {
            tiny_llm_quantize_row_q8(ctx->x_norm + (size_t)t * dim,
                                     ctx->x_q8 + (size_t)t * dim,
                                     ctx->x_scales + (size_t)t * n_blocks_d,
                                     (int)dim);
        }
        if (!matmul_stream_batch(ctx, ctx->layers[l].wo_off, dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->q_buf)) return false;
        for (size_t i = 0; i < (size_t)batch_size * dim; ++i) {
            ctx->x_buf[i] += ctx->q_buf[i];
        }

        /* 2f. Pre-FFN RMSNorm + SwiGLU FFN (w1, w3, w2) + residual */
        for (uint32_t t = 0; t < batch_size; ++t) {
            tiny_llm_rmsnorm(ctx->x_norm + (size_t)t * dim,
                             ctx->x_buf + (size_t)t * dim,
                             rms_ffn_w, (int)dim, ctx->hdr.rms_eps);
            tiny_llm_quantize_row_q8(ctx->x_norm + (size_t)t * dim,
                                     ctx->x_q8 + (size_t)t * dim,
                                     ctx->x_scales + (size_t)t * n_blocks_d,
                                     (int)dim);
        }
        if (!matmul_stream_batch(ctx, ctx->layers[l].w1_off, hidden_dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->h1_buf)) return false;
        if (!matmul_stream_batch(ctx, ctx->layers[l].w3_off, hidden_dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->h3_buf)) return false;

        tiny_llm_swiglu_inplace(ctx->h1_buf, ctx->h3_buf, (int)(batch_size * hidden_dim));

        for (uint32_t t = 0; t < batch_size; ++t) {
            tiny_llm_quantize_row_q8(ctx->h1_buf + (size_t)t * hidden_dim,
                                     ctx->x_q8 + (size_t)t * hidden_dim,
                                     ctx->x_scales + (size_t)t * n_blocks_h,
                                     (int)hidden_dim);
        }
        if (!matmul_stream_batch(ctx, ctx->layers[l].w2_off, dim, hidden_dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->q_buf)) return false;
        for (size_t i = 0; i < (size_t)batch_size * dim; ++i) {
            ctx->x_buf[i] += ctx->q_buf[i];
        }

#if defined(ESP_PLATFORM)
        /* Keep FreeRTOS watchdog & peer audio core responsive between layers */
        taskYIELD();
#endif
    }

    /* 3. Final RMSNorm + LM Head (only for last position in the batch) */
    if (compute_logits) {
        const float* x_last = ctx->x_buf + (size_t)(batch_size - 1U) * dim;
        tiny_llm_rmsnorm(ctx->x_norm, x_last, ctx->rms_final, (int)dim, ctx->hdr.rms_eps);
        tiny_llm_quantize_row_q8(ctx->x_norm, ctx->x_q8, ctx->x_scales, (int)dim);
        if (!matmul_stream_batch(ctx, ctx->lm_head_off, ctx->hdr.vocab_size, dim, 1,
                                 ctx->x_q8, ctx->x_scales, ctx->logits)) {
            return false;
        }
    }

    return true;
}

/* ---------- Sampling ---------- */

static uint32_t xorshift32(uint32_t* state) {
    uint32_t x = *state;
    if (x == 0U) x = 2463534242U;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void apply_repetition_penalty(float* logits, uint32_t vocab_size,
                                     const int32_t* recent_ids, size_t n_recent,
                                     float rep_pen) {
    if (rep_pen <= 1.001f || !recent_ids || n_recent == 0) return;
    for (size_t i = 0; i < n_recent; ++i) {
        const int32_t tid = recent_ids[i];
        if (tid >= 0 && (uint32_t)tid < vocab_size) {
            if (logits[tid] > 0.0f) logits[tid] /= rep_pen;
            else                    logits[tid] *= rep_pen;
        }
    }
}

static int32_t sample_logits(float* logits, uint32_t vocab_size, float temperature,
                             uint32_t top_k, float top_p, float rep_pen,
                             const int32_t* recent_ids, size_t n_recent,
                             uint32_t* rng_state) {
    apply_repetition_penalty(logits, vocab_size, recent_ids, n_recent, rep_pen);

    if (temperature <= 1e-5f || top_k <= 1U) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = (int32_t)i;
            }
        }
        return best_id;
    }

    if (top_k > 64U) top_k = 64U;
    if (top_k > vocab_size) top_k = vocab_size;

    int32_t top_ids[64];
    float top_vals[64];
    uint32_t count = 0;

    for (uint32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (count < top_k || v > top_vals[count - 1]) {
            uint32_t pos = count;
            if (pos == top_k) pos = top_k - 1;
            else ++count;
            while (pos > 0 && v > top_vals[pos - 1]) {
                top_vals[pos] = top_vals[pos - 1];
                top_ids[pos]  = top_ids[pos - 1];
                --pos;
            }
            top_vals[pos] = v;
            top_ids[pos]  = (int32_t)i;
        }
    }

    for (uint32_t i = 0; i < count; ++i) {
        top_vals[i] /= temperature;
    }
    tiny_llm_softmax(top_vals, (int)count);

    /* Nucleus (Top-P) cutoff for coherent, non-garbled generative phrasing */
    uint32_t cutoff = count;
    float kept_prob = 1.0f;
    if (top_p > 0.05f && top_p < 0.999f) {
        float acc = 0.0f;
        for (uint32_t i = 0; i < count; ++i) {
            acc += top_vals[i];
            if (acc >= top_p) {
                cutoff    = i + 1U;
                kept_prob = acc;
                break;
            }
        }
    }

    const float r = ((float)(xorshift32(rng_state) & 0x00FFFFFFU) / 16777216.0f) * kept_prob;
    float cdf = 0.0f;
    for (uint32_t i = 0; i < cutoff; ++i) {
        cdf += top_vals[i];
        if (r <= cdf) return top_ids[i];
    }
    return top_ids[cutoff - 1];
}

/* ---------- Public API ---------- */

TinyLlmConfig tiny_llm_default_config(void) {
    TinyLlmConfig cfg;
    cfg.model_path        = NULL;
    cfg.partition_label   = "llm_weights";
    cfg.preload_to_psram  = false;
    cfg.max_prefill_batch = 48;
    cfg.tile_rows         = 32;
    return cfg;
}

TinyLlmGenParams tiny_llm_default_gen_params(void) {
    TinyLlmGenParams p;
    p.max_new_tokens      = 80;
    p.temperature         = 0.42f;
    p.top_k               = 32;
    p.top_p               = 0.90f;
    p.repetition_penalty  = 1.15f;
    p.seed                = 0U;   /* Dynamic timer seed for fresh, non-repetitive answers */
    p.use_batched_prefill = true;
    return p;
}

void tiny_llm_free(TinyLlmHandle* h) {
    if (!h) return;
    if (h->host_fp) fclose(h->host_fp);
    tiny_tokenizer_free(h->tok);
    free(h->layers);
    free_aligned_mem(h->resident_blob);
    free_aligned_mem(h->rms_att);
    free_aligned_mem(h->rms_ffn);
    free_aligned_mem(h->rms_final);
    free_aligned_mem(h->k_cache);
    free_aligned_mem(h->v_cache);
    free_aligned_mem(h->k_scales);
    free_aligned_mem(h->v_scales);
    free_aligned_mem(h->x_buf);
    free_aligned_mem(h->x_norm);
    free_aligned_mem(h->q_buf);
    free_aligned_mem(h->k_tmp);
    free_aligned_mem(h->v_tmp);
    free_aligned_mem(h->h1_buf);
    free_aligned_mem(h->h3_buf);
    free_aligned_mem(h->x_q8);
    free_aligned_mem(h->x_scales);
    free_aligned_mem(h->att_scores);
    free_aligned_mem(h->logits);
    free_aligned_mem(h->tile_buf);
    free_aligned_mem(h->w_s8_sram);
    free_aligned_mem(h->w_sc_sram);
    free_aligned_mem(h->dot_sram);
    free(h);
}

bool tiny_llm_init(TinyLlmHandle** out_handle, const TinyLlmConfig* user_cfg) {
    if (!out_handle) return false;
    *out_handle = NULL;

    TinyLlmConfig cfg = user_cfg ? *user_cfg : tiny_llm_default_config();
    if (cfg.max_prefill_batch == 0) cfg.max_prefill_batch = 48;
    if (cfg.tile_rows == 0) cfg.tile_rows = 32;

    TinyLlmContext* ctx = (TinyLlmContext*)calloc(1, sizeof(TinyLlmContext));
    if (!ctx) return false;
    ctx->max_batch = cfg.max_prefill_batch;
    ctx->tile_rows = cfg.tile_rows;

    /* 1. Open model backing source (host file or ESP32-S3 raw flash partition) */
    if (cfg.model_path && cfg.model_path[0] != '\0') {
        ctx->host_fp = fopen(cfg.model_path, "rb");
        if (!ctx->host_fp) {
            tiny_llm_free(ctx);
            return false;
        }
        fseek(ctx->host_fp, 0, SEEK_END);
        ctx->model_size_bytes = (size_t)ftell(ctx->host_fp);
        fseek(ctx->host_fp, 0, SEEK_SET);
    } else {
#if defined(ESP_PLATFORM)
        const char* label = (cfg.partition_label && cfg.partition_label[0]) ? cfg.partition_label : "llm_weights";
        ctx->flash_part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, label);
        if (!ctx->flash_part) {
            tiny_llm_free(ctx);
            return false;
        }
        ctx->model_size_bytes = ctx->flash_part->size;
#else
        tiny_llm_free(ctx);
        return false;
#endif
    }

    /* 2. Read & validate 64-byte TLLM header */
    if (!read_model_bytes(ctx, 0, &ctx->hdr, sizeof(TllmHeader))) {
        tiny_llm_free(ctx);
        return false;
    }
    if (ctx->hdr.magic != TLLM_MAGIC || ctx->hdr.version != TLLM_VERSION ||
        (ctx->hdr.quant_type != TLLM_QUANT_Q4_0 && ctx->hdr.quant_type != TLLM_QUANT_Q8_0) ||
        ctx->hdr.group_size != TLLM_GROUP_SIZE ||
        ctx->hdr.dim == 0 || (ctx->hdr.dim % TLLM_GROUP_SIZE) != 0 ||
        ctx->hdr.hidden_dim == 0 || (ctx->hdr.hidden_dim % TLLM_GROUP_SIZE) != 0 ||
        ctx->hdr.n_heads == 0 || ctx->hdr.n_kv_heads == 0 ||
        (ctx->hdr.n_heads % ctx->hdr.n_kv_heads) != 0 ||
        (ctx->hdr.dim % ctx->hdr.n_heads) != 0) {
        tiny_llm_free(ctx);
        return false;
    }

    ctx->head_dim = ctx->hdr.dim / ctx->hdr.n_heads;
    ctx->kv_dim   = ctx->hdr.n_kv_heads * ctx->head_dim;
    ctx->n_rep    = ctx->hdr.n_heads / ctx->hdr.n_kv_heads;

    /* 3. Load embedded tokenizer */
    if (ctx->hdr.weights_offset <= ctx->hdr.tokenizer_offset) {
        tiny_llm_free(ctx);
        return false;
    }
    const size_t tok_bytes = ctx->hdr.weights_offset - ctx->hdr.tokenizer_offset;
    uint8_t* tok_tmp = (uint8_t*)malloc(tok_bytes);
    if (!tok_tmp || !read_model_bytes(ctx, ctx->hdr.tokenizer_offset, tok_tmp, tok_bytes)) {
        free(tok_tmp);
        tiny_llm_free(ctx);
        return false;
    }
    ctx->tok = tiny_tokenizer_load(tok_tmp, tok_bytes, ctx->hdr.vocab_size);
    free(tok_tmp);
    if (!ctx->tok) {
        tiny_llm_free(ctx);
        return false;
    }
    ctx->psram_bytes += tiny_tokenizer_allocated_bytes(ctx->tok);

    /* 4. Compute exact tensor offsets and load FP32 RMSNorm weights */
    const uint32_t dim        = ctx->hdr.dim;
    const uint32_t hidden_dim = ctx->hdr.hidden_dim;
    const uint32_t n_layers   = ctx->hdr.n_layers;
    const uint32_t qt         = ctx->hdr.quant_type;

    ctx->rms_att   = (float*)alloc_aligned_psram((size_t)n_layers * dim * sizeof(float), &ctx->psram_bytes);
    ctx->rms_ffn   = (float*)alloc_aligned_psram((size_t)n_layers * dim * sizeof(float), &ctx->psram_bytes);
    ctx->rms_final = (float*)alloc_aligned_psram((size_t)dim * sizeof(float), &ctx->psram_bytes);
    ctx->layers    = (LayerOffsets*)calloc(n_layers, sizeof(LayerOffsets));
    if (!ctx->rms_att || !ctx->rms_ffn || !ctx->rms_final || !ctx->layers) {
        tiny_llm_free(ctx);
        return false;
    }

    size_t cursor = ctx->hdr.weights_offset;
    for (uint32_t l = 0; l < n_layers; ++l) {
        if (!read_model_bytes(ctx, cursor, ctx->rms_att + (size_t)l * dim, (size_t)dim * sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += (size_t)dim * sizeof(float);
        if (!read_model_bytes(ctx, cursor, ctx->rms_ffn + (size_t)l * dim, (size_t)dim * sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += (size_t)dim * sizeof(float);
    }
    if (!read_model_bytes(ctx, cursor, ctx->rms_final, (size_t)dim * sizeof(float))) {
        tiny_llm_free(ctx);
        return false;
    }
    cursor += (size_t)dim * sizeof(float);

    const size_t row_d = tllm_quant_row_bytes(dim, qt);
    const size_t row_h = tllm_quant_row_bytes(hidden_dim, qt);

    ctx->tok_emb_off = cursor;
    cursor += (size_t)ctx->hdr.vocab_size * row_d;

    for (uint32_t l = 0; l < n_layers; ++l) {
        ctx->layers[l].wq_off = cursor; cursor += (size_t)dim * row_d;
        ctx->layers[l].wk_off = cursor; cursor += (size_t)ctx->kv_dim * row_d;
        ctx->layers[l].wv_off = cursor; cursor += (size_t)ctx->kv_dim * row_d;
        ctx->layers[l].wo_off = cursor; cursor += (size_t)dim * row_d;
        ctx->layers[l].w1_off = cursor; cursor += (size_t)hidden_dim * row_d;
        ctx->layers[l].w3_off = cursor; cursor += (size_t)hidden_dim * row_d;
        ctx->layers[l].w2_off = cursor; cursor += (size_t)dim * row_h;
    }

    if (ctx->hdr.flags & TLLM_FLAG_TIED_EMB) {
        ctx->lm_head_off = ctx->tok_emb_off;
    } else {
        ctx->lm_head_off = cursor;
        cursor += (size_t)ctx->hdr.vocab_size * row_d;
    }
    ctx->model_size_bytes = cursor;

    /* Optional PSRAM-resident preload for 6M-8M fallback models */
    if (cfg.preload_to_psram && ctx->model_size_bytes <= 5U * 1024U * 1024U) {
        uint8_t* blob = (uint8_t*)alloc_aligned_psram(ctx->model_size_bytes, &ctx->psram_bytes);
        if (blob && read_model_bytes(ctx, 0, blob, ctx->model_size_bytes)) {
            ctx->resident_blob = blob;
            ctx->weights_in_psram = true;
        } else {
            free_aligned_mem(blob);
        }
    }

    /* 5. Allocate INT8 KV cache + Batched Prefill Scratchpads in PSRAM */
    const uint32_t max_in = (hidden_dim > dim) ? hidden_dim : dim;
    const size_t max_row_bytes = (row_h > row_d) ? row_h : row_d;
    const size_t kv_slots = (size_t)n_layers * ctx->hdr.max_seq_len;

    ctx->k_cache    = (int8_t*)alloc_aligned_psram(kv_slots * ctx->kv_dim, &ctx->psram_bytes);
    ctx->v_cache    = (int8_t*)alloc_aligned_psram(kv_slots * ctx->kv_dim, &ctx->psram_bytes);
    ctx->k_scales   = (float*)alloc_aligned_psram(kv_slots * sizeof(float), &ctx->psram_bytes);
    ctx->v_scales   = (float*)alloc_aligned_psram(kv_slots * sizeof(float), &ctx->psram_bytes);

    ctx->x_buf      = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
    ctx->x_norm     = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
    ctx->q_buf      = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
    ctx->k_tmp      = (float*)alloc_aligned_psram((size_t)ctx->max_batch * ctx->kv_dim * sizeof(float), &ctx->psram_bytes);
    ctx->v_tmp      = (float*)alloc_aligned_psram((size_t)ctx->max_batch * ctx->kv_dim * sizeof(float), &ctx->psram_bytes);
    ctx->h1_buf     = (float*)alloc_aligned_psram((size_t)ctx->max_batch * hidden_dim * sizeof(float), &ctx->psram_bytes);
    ctx->h3_buf     = (float*)alloc_aligned_psram((size_t)ctx->max_batch * hidden_dim * sizeof(float), &ctx->psram_bytes);
    ctx->x_q8       = (int8_t*)alloc_aligned_psram((size_t)ctx->max_batch * max_in, &ctx->psram_bytes);
    ctx->x_scales   = (float*)alloc_aligned_psram((size_t)ctx->max_batch * (max_in / TLLM_GROUP_SIZE) * sizeof(float), &ctx->psram_bytes);
    ctx->att_scores = (float*)alloc_aligned_psram((size_t)ctx->hdr.max_seq_len * sizeof(float), &ctx->psram_bytes);
    ctx->logits     = (float*)alloc_aligned_psram((size_t)ctx->hdr.vocab_size * sizeof(float), &ctx->psram_bytes);
    ctx->tile_buf   = (uint8_t*)alloc_aligned_psram((size_t)ctx->tile_rows * max_row_bytes, &ctx->psram_bytes);

    /* Hot row-unpack buffers in fast Internal SRAM (~1.2 KB) */
    ctx->w_s8_sram  = (int8_t*)alloc_aligned_sram(max_in);
    ctx->w_sc_sram  = (float*)alloc_aligned_sram((max_in / TLLM_GROUP_SIZE) * sizeof(float));
    ctx->dot_sram   = (int32_t*)alloc_aligned_sram((max_in / TLLM_GROUP_SIZE) * sizeof(int32_t));

    if (!ctx->k_cache || !ctx->v_cache || !ctx->k_scales || !ctx->v_scales ||
        !ctx->x_buf || !ctx->x_norm || !ctx->q_buf || !ctx->k_tmp || !ctx->v_tmp ||
        !ctx->h1_buf || !ctx->h3_buf || !ctx->x_q8 || !ctx->x_scales ||
        !ctx->att_scores || !ctx->logits || !ctx->tile_buf ||
        !ctx->w_s8_sram || !ctx->w_sc_sram || !ctx->dot_sram) {
        tiny_llm_free(ctx);
        return false;
    }

    *out_handle = ctx;
    return true;
}

const TllmHeader* tiny_llm_get_header(const TinyLlmHandle* h) {
    return h ? &h->hdr : NULL;
}

size_t tiny_llm_psram_bytes(const TinyLlmHandle* h) {
    return h ? h->psram_bytes : 0;
}

size_t tiny_llm_build_rag_prompt(const char* const* facts,
                                 size_t n_facts,
                                 const char* question,
                                 char* out_buf,
                                 size_t out_cap) {
    if (!out_buf || out_cap == 0 || !question) return 0;
    size_t pos = 0;

    int n = snprintf(out_buf + pos, out_cap - pos, "<|facts|>\n");
    if (n < 0 || (size_t)n >= out_cap - pos) return 0;
    pos += (size_t)n;

    if (n_facts == 0 || !facts) {
        n = snprintf(out_buf + pos, out_cap - pos, "- (none)\n");
        if (n < 0 || (size_t)n >= out_cap - pos) return 0;
        pos += (size_t)n;
    } else {
        for (size_t i = 0; i < n_facts; ++i) {
            if (!facts[i]) continue;
            n = snprintf(out_buf + pos, out_cap - pos, "- %s\n", facts[i]);
            if (n < 0 || (size_t)n >= out_cap - pos) return 0;
            pos += (size_t)n;
        }
    }

    n = snprintf(out_buf + pos, out_cap - pos, "<|q|>%s\n<|a|>", question);
    if (n < 0 || (size_t)n >= out_cap - pos) return 0;
    pos += (size_t)n;
    return pos;
}

size_t tiny_llm_encode(const TinyLlmHandle* h,
                       const char* text,
                       int32_t* out_ids,
                       size_t max_ids,
                       bool add_bos) {
    if (!h || !h->tok) return 0;
    return tiny_tokenizer_encode(h->tok, text, out_ids, max_ids, add_bos);
}

const char* tiny_llm_decode_token(const TinyLlmHandle* h, int32_t token_id) {
    if (!h || !h->tok || token_id < 6) return "";
    return tiny_tokenizer_piece(h->tok, token_id);
}

bool tiny_llm_prefill_logits(TinyLlmHandle* h,
                             const int32_t* tokens,
                             size_t n_tokens,
                             bool batched,
                             float* out_logits) {
    if (!h || !tokens || n_tokens == 0 || n_tokens > h->hdr.max_seq_len) return false;

    if (!batched) {
        for (size_t i = 0; i < n_tokens; ++i) {
            const bool is_last = (i + 1 == n_tokens);
            if (!forward_batch(h, &tokens[i], 1, (uint32_t)i, is_last)) return false;
        }
    } else {
        size_t pos = 0;
        while (pos < n_tokens) {
            size_t chunk = n_tokens - pos;
            if (chunk > h->max_batch) chunk = h->max_batch;
            const bool is_last = (pos + chunk == n_tokens);
            if (!forward_batch(h, &tokens[pos], (uint32_t)chunk, (uint32_t)pos, is_last)) {
                return false;
            }
            pos += chunk;
        }
    }

    if (out_logits) {
        memcpy(out_logits, h->logits, (size_t)h->hdr.vocab_size * sizeof(float));
    }
    return true;
}

bool tiny_llm_generate(TinyLlmHandle* h,
                       const char* prompt,
                       const TinyLlmGenParams* user_params,
                       TinyLlmTokenCallback on_token,
                       void* user_ctx,
                       char* out_text,
                       size_t out_cap,
                       TinyLlmStats* out_stats) {
    if (!h || !prompt) return false;
    if (out_text && out_cap > 0) out_text[0] = '\0';

    TinyLlmGenParams params = user_params ? *user_params : tiny_llm_default_gen_params();
    const uint32_t max_seq = h->hdr.max_seq_len;
    int32_t* prompt_ids = (int32_t*)malloc((size_t)max_seq * sizeof(int32_t));
    if (!prompt_ids) return false;

    const size_t n_prompt = tiny_llm_encode(h, prompt, prompt_ids, max_seq - 1U, true);
    if (n_prompt == 0) {
        free(prompt_ids);
        return false;
    }

    const double t0 = now_ms();
    const bool ok_prefill = tiny_llm_prefill_logits(h, prompt_ids, n_prompt,
                                                    params.use_batched_prefill, NULL);
    const double t_prefill_end = now_ms();
    free(prompt_ids);
    if (!ok_prefill) return false;

    const int32_t eos_id = (int32_t)tiny_tokenizer_special_id(h->tok, TLLM_SPEC_EOS);
    uint32_t rng_state = params.seed;
    if (rng_state == 0U) {
        rng_state = ((uint32_t)(t_prefill_end * 1000.0) ^ 0x9E3779B9U) | 1U;
    }
    uint32_t pos = (uint32_t)n_prompt;
    uint32_t generated = 0;
    size_t out_pos = 0;
    int32_t recent_ids[96];
    size_t  n_recent = 0;

    int32_t next_id = sample_logits(h->logits, h->hdr.vocab_size,
                                    params.temperature, params.top_k, params.top_p,
                                    params.repetition_penalty, recent_ids, n_recent, &rng_state);
    const double t_first_tok = now_ms();

    while (generated < params.max_new_tokens && pos < max_seq) {
        if (next_id == eos_id || next_id < 0) {
            break;
        }
        ++generated;
        if (n_recent < 96U) {
            recent_ids[n_recent++] = next_id;
        }
        const char* piece = tiny_llm_decode_token(h, next_id);

        if (out_text && out_cap > 0 && piece[0] != '\0') {
            const size_t plen = strlen(piece);
            if (out_pos + plen < out_cap) {
                memcpy(out_text + out_pos, piece, plen);
                out_pos += plen;
                out_text[out_pos] = '\0';
            }
        }
        if (on_token && !on_token(piece, next_id, user_ctx)) {
            break;
        }

        if (generated >= params.max_new_tokens || pos + 1U >= max_seq) {
            break;
        }

        if (!forward_batch(h, &next_id, 1, pos, true)) {
            break;
        }
        ++pos;
        next_id = sample_logits(h->logits, h->hdr.vocab_size,
                                params.temperature, params.top_k, params.top_p,
                                params.repetition_penalty, recent_ids, n_recent, &rng_state);
    }

    const double t_end = now_ms();

    if (out_stats) {
        out_stats->prompt_tokens      = (uint32_t)n_prompt;
        out_stats->generated_tokens   = generated;
        out_stats->prefill_ms         = (float)(t_prefill_end - t0);
        out_stats->ttft_ms            = (float)(t_first_tok - t0);
        out_stats->decode_ms          = (float)(t_end - t_first_tok);
        out_stats->decode_tok_per_sec = (generated > 1U && (t_end - t_first_tok) > 0.01)
                                            ? (float)(generated - 1U) / (float)((t_end - t_first_tok) * 0.001)
                                            : 0.0f;
        out_stats->psram_used_bytes   = h->psram_bytes;
        out_stats->model_size_bytes   = h->model_size_bytes;
#if defined(TINY_LLM_USE_ESP32S3_PIE) && TINY_LLM_USE_ESP32S3_PIE
        out_stats->using_pie_simd     = true;
#else
        out_stats->using_pie_simd     = false;
#endif
        out_stats->weights_in_psram   = h->weights_in_psram;
    }

    return true;
}
