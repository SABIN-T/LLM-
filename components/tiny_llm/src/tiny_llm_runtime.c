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
#if defined(CONFIG_IDF_TARGET_ESP32S3)
#include "esp32s3/rom/cache.h"
#endif
#else
#include <time.h>
#endif

#define TINY_LLM_ZO_RANK 4U
#define TINY_LLM_NOUGAT_WIN 12U
#define TINY_LLM_MAX_EXPERTS 16U

typedef struct {
    size_t wq_off;
    size_t wk_off;
    size_t wv_off;
    size_t wo_off;
    size_t w1_off;
    size_t w3_off;
    size_t w2_off;
} LayerOffsets;

typedef struct {
    uint16_t layer;
    uint16_t expert;
    uint32_t freq;
    uint64_t last_use;
    bool     valid;
    uint8_t* data;
} ExpertCacheSlot;

struct TinyLlmContext {
    TllmHeader       hdr;
    TllmMoeExtHeader moe_hdr;
    uint32_t      head_dim;
    uint32_t      kv_dim;
    uint32_t      n_rep;
    uint32_t      max_batch;
    uint32_t      tile_rows;
    size_t        model_size_bytes;
    size_t        psram_bytes;
    bool          weights_in_psram;
    bool          use_int4_kv;
    bool          use_subln;
    bool          is_v3;
    bool          is_moe;
    bool          use_mflash_pool;
    bool          use_qk_norm;
    bool          has_think_loop;
    bool          has_rrt_lora;
    bool          has_mor_router;
    bool          has_emb_q8;
    uint32_t      emb_quant_type;
    bool          enable_lever_spec;
    bool          enable_mflash_sparse_kv;
    bool          using_xip_preload;
    bool          buffers_aliased;
    uint32_t      ffn_sub_dim;
    uint32_t      early_exit_layer;
    uint32_t      kv_block_size;
    uint32_t      kv_top_blocks;
    uint32_t      max_kv_blocks;
    uint32_t      think_loops;
    uint32_t      think_start;
    uint32_t      think_end;
    uint32_t      rrt_lora_rank;
    uint32_t      max_think_loops_alloc;
    uint32_t      active_think_loops;
    uint32_t      total_kv_layers;
    float         logit_softcap;

    /* PersonaPlex Pinned Attention-Sink System Prompt Prefix (0 B extra PSRAM) */
    int32_t       pinned_ids[64];
    uint32_t      pinned_len;
    uint32_t      pinned_think_loops;

    /* Backing weight reader: host FILE*, ESP-IDF flash partition + XIP mmap, or PSRAM */
    FILE*         host_fp;
#if defined(ESP_PLATFORM)
    const esp_partition_t*      flash_part;
    esp_partition_mmap_handle_t mmap_handle;
    const uint8_t*              mmap_ptr;
    bool                        mmap_active;
#endif
    uint8_t*      resident_blob;
    uint8_t*      hot_psram_blob;
    size_t        hot_psram_start_off;
    size_t        hot_psram_end_off;
    size_t        hot_zone_start_off;
    size_t        hot_zone_end_off;
    size_t        experts_base_off;
    size_t        expert_pack_bytes;

    /* Embedded BPE tokenizer */
    TinyTokenizer* tok;

    /* FP32 RMSNorm weights (loaded once into PSRAM) */
    float*        rms_att;        /* [n_layers * dim] */
    float*        rms_ffn;        /* [n_layers * dim] */
    float*        rms_final;      /* [dim] */
    float*        rms_att_sub;    /* Optional BitDistill SubLN [n_layers * dim] */
    float*        rms_ffn_sub;    /* Optional BitDistill SubLN [n_layers * ffn_sub_dim] */
    float*        rms_early_exit; /* Optional LEVER self-speculative exit norm [dim] */
    float*        router_w;       /* Optional MoE router weights [n_layers * n_experts * dim] */
    float*        pool_w;         /* Optional MFlashKV pool weights [n_layers * kv_dim] */
    float*        q_norm;         /* Optional Gemma-3/Qwen3 QK-Norm [n_layers * head_dim] */
    float*        k_norm;         /* Optional Gemma-3/Qwen3 QK-Norm [n_layers * head_dim] */
    float*        think_norm;     /* Optional Huginn latent-thinking norm [dim] */
    float*        think_entry_buf;/* Optional [max_batch * dim] saved entry state for loop injection */
    float*        think_prev_buf; /* Optional [max_batch * dim] saved prev-loop state for MoR blend */
    float*        rrt_A;          /* Optional Vana v4 RRT per-loop LoRA A [loops * span * rank * dim] */
    float*        rrt_B;          /* Optional Vana v4 RRT per-loop LoRA B [loops * span * rank * dim] */
    float*        rrt_h_tmp;      /* Scratch [rrt_lora_rank] */
    float*        mor_w;          /* Optional Vana v4 MoR token-level recursion router [dim] */
    float         mor_b;          /* Optional Vana v4 MoR bias */

    /* SSD-LLaMA Global LFU+LRU Contiguous Expert-Pack Cache in PSRAM */
    ExpertCacheSlot* expert_slots;
    uint32_t      n_expert_slots;
    uint64_t      cache_clock;
    uint32_t      expert_cache_hits;
    uint32_t      expert_cache_misses;
    float*        moe_acc;        /* [max_batch * dim] */
    float*        moe_out_tmp;    /* [max_batch * dim] */
    int8_t*       moe_x_q8;       /* [max_batch * expert_hidden_dim] */
    float*        moe_x_sc;       /* [max_batch * (expert_hidden_dim / 32)] */

    /* MFlashKV 4x Softmax Pool Block Summary Cache in PSRAM */
    float*        k_block_sum;    /* [n_layers * max_kv_blocks * kv_dim] */
    uint8_t*      k_block_dirty;  /* [n_layers * max_kv_blocks] */
    uint8_t*      kv_block_sel;   /* [max_kv_blocks] */
    float*        kv_block_score; /* [max_kv_blocks] */

    /* Precomputed RoPE cos/sin tables (Oido v2 / deterministic math) */
    float*        rope_cos;    /* [max_seq_len * head_dim/2] */
    float*        rope_sin;    /* [max_seq_len * head_dim/2] */

    /* Byte offsets into weight file/partition */
    size_t        tok_emb_off;
    size_t        lm_head_off;
    LayerOffsets* layers;

    /* INT8 or INT4 KV Cache in PSRAM */
    int8_t*       k_cache;     /* [n_layers * max_seq_len * kv_dim] (INT8 mode) */
    int8_t*       v_cache;
    uint8_t*      k_cache_i4;  /* [n_layers * max_seq_len * kv_dim/2] (INT4 mode) */
    uint8_t*      v_cache_i4;
    float*        k_scales;    /* [n_layers * max_seq_len] */
    float*        v_scales;    /* [n_layers * max_seq_len] */

    /* Batched Prefill & Lifetime-Aliased Activation Buffers in PSRAM */
    float*        x_buf;       /* [max_batch * dim] */
    float*        x_norm;      /* [max_batch * dim] */
    float*        q_buf;       /* Aliased with h1_buf when hidden_dim >= dim */
    float*        k_tmp;       /* Aliased with h3_buf when hidden_dim >= 2*kv_dim */
    float*        v_tmp;       /* Points inside k_tmp/h3_buf when aliased */
    float*        h1_buf;      /* [max_batch * hidden_dim] */
    float*        h3_buf;      /* [max_batch * hidden_dim] */
    int8_t*       x_q8;        /* [max_batch * max(dim, hidden_dim)] 16-byte aligned */
    float*        x_scales;    /* [max_batch * (max(dim, hidden_dim)/32)] */
    float*        att_scores;  /* [max_seq_len] */
    float*        logits;      /* [vocab_size] */

    /* Poor Man's Training (arXiv:3745772) Rank-4 Backprop-Free ZO-SGD Adapter */
    bool          zo_enabled;
    bool          zo_bypass;
    float*        zo_A;        /* [dim * TINY_LLM_ZO_RANK] */
    float*        zo_B;        /* [TINY_LLM_ZO_RANK * dim] */
    float*        zo_h_tmp;    /* [TINY_LLM_ZO_RANK] */
    float*        zo_x_tmp;    /* [dim] */
    uint32_t      zo_steps;
    uint32_t      zo_rng;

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
    if (ctx->hot_psram_blob && offset >= ctx->hot_psram_start_off &&
        offset + len <= ctx->hot_psram_end_off) {
        memcpy(dst, ctx->hot_psram_blob + (offset - ctx->hot_psram_start_off), len);
        return true;
    }
#if defined(ESP_PLATFORM)
    if (ctx->mmap_active && ctx->mmap_ptr && offset + len <= ctx->model_size_bytes) {
        memcpy(dst, ctx->mmap_ptr + offset, len);
        return true;
    }
#endif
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

static const uint8_t* get_direct_tile_ptr(const TinyLlmContext* ctx, size_t offset, size_t len) {
    if (ctx->resident_blob && offset + len <= ctx->model_size_bytes) {
        return ctx->resident_blob + offset;
    }
    if (ctx->hot_psram_blob && offset >= ctx->hot_psram_start_off &&
        offset + len <= ctx->hot_psram_end_off) {
        return ctx->hot_psram_blob + (offset - ctx->hot_psram_start_off);
    }
#if defined(ESP_PLATFORM)
    if (ctx->mmap_active && ctx->mmap_ptr && offset + len <= ctx->model_size_bytes) {
        return ctx->mmap_ptr + offset;
    }
#endif
    return NULL;
}

static inline void maybe_preload_flash_tile(const TinyLlmContext* ctx, size_t next_off, size_t next_bytes) {
#if defined(ESP_PLATFORM) && defined(CONFIG_IDF_TARGET_ESP32S3)
    if (ctx->using_xip_preload && ctx->mmap_active && ctx->mmap_ptr &&
        next_bytes > 0 && next_off + next_bytes <= ctx->model_size_bytes) {
        const size_t cap = (next_bytes > 16384U) ? 16384U : next_bytes;
        Cache_Start_DCache_Preload((uint32_t)(ctx->mmap_ptr + next_off), (uint32_t)cap, 0);
    }
#else
    (void)ctx; (void)next_off; (void)next_bytes;
#endif
}

/* ---------- Batched Flash-Streamed Matrix Multiplication ---------- */

static bool matmul_stream_batch_qt(TinyLlmContext* ctx,
                                   size_t mat_offset,
                                   uint32_t out_dim,
                                   uint32_t in_dim,
                                   uint32_t batch_size,
                                   uint32_t quant_type,
                                   const int8_t* x_q8,
                                   const float* x_scales,
                                   float* y_out) {
    const size_t row_bytes    = tllm_quant_row_bytes(in_dim, quant_type);
    const int n_blocks32      = (int)(in_dim / TLLM_GROUP_SIZE);
    const uint32_t tile_rows  = ctx->tile_rows;

    for (uint32_t r0 = 0; r0 < out_dim; r0 += tile_rows) {
        const uint32_t count = (r0 + tile_rows <= out_dim) ? tile_rows : (out_dim - r0);
        const size_t chunk_bytes = (size_t)count * row_bytes;
        const size_t chunk_off   = mat_offset + (size_t)r0 * row_bytes;

        /* Oido v2: overlap next flash tile DCache preload with PIE compute on current tile */
        if (r0 + tile_rows < out_dim) {
            const uint32_t n_count = (r0 + 2U * tile_rows <= out_dim)
                                         ? tile_rows
                                         : (out_dim - (r0 + tile_rows));
            maybe_preload_flash_tile(ctx, chunk_off + chunk_bytes, (size_t)n_count * row_bytes);
        }

        const uint8_t* raw_tile = get_direct_tile_ptr(ctx, chunk_off, chunk_bytes);
        if (!raw_tile) {
            if (!read_model_bytes(ctx, chunk_off, ctx->tile_buf, chunk_bytes)) {
                return false;
            }
            raw_tile = ctx->tile_buf;
        }

        /* Unpack each weight row ONCE into 16-byte aligned Internal SRAM, then reuse across
         * ALL `batch_size` prompt tokens (amortizes flash I/O + unpack by batch_size). */
        for (uint32_t dr = 0; dr < count; ++dr) {
            const uint32_t row = r0 + dr;
            const uint8_t* raw_row = raw_tile + (size_t)dr * row_bytes;

            if (quant_type == TLLM_QUANT_TQ1_0) {
                tiny_llm_unpack_tq10_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
            } else if (quant_type == TLLM_QUANT_TQ1_58) {
                tiny_llm_unpack_tq158_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
            } else if (quant_type == TLLM_QUANT_Q4_0 || quant_type == TLLM_QUANT_Q4_H) {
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

static bool matmul_stream_batch(TinyLlmContext* ctx,
                                size_t mat_offset,
                                uint32_t out_dim,
                                uint32_t in_dim,
                                uint32_t batch_size,
                                const int8_t* x_q8,
                                const float* x_scales,
                                float* y_out) {
    return matmul_stream_batch_qt(ctx, mat_offset, out_dim, in_dim, batch_size,
                                  ctx->hdr.quant_type, x_q8, x_scales, y_out);
}

/* Quantize activation row (applying orthonormal FWHT-32 first for Cactus Quants Q4_H). */
static void quantize_act_row(const TinyLlmContext* ctx,
                             const float* src,
                             int8_t* q_out,
                             float* sc_out,
                             int dim) {
    if (ctx->hdr.quant_type == TLLM_QUANT_Q4_H) {
        /* Rotate input into Hadamard domain once; serves every matrix row. */
        float tmp[1024];
        if (dim <= 1024) {
            memcpy(tmp, src, (size_t)dim * sizeof(float));
            tiny_llm_fwht_32_row(tmp, dim);
            tiny_llm_quantize_row_q8(tmp, q_out, sc_out, dim);
            return;
        }
        float* heap_tmp = (float*)malloc((size_t)dim * sizeof(float));
        if (heap_tmp) {
            memcpy(heap_tmp, src, (size_t)dim * sizeof(float));
            tiny_llm_fwht_32_row(heap_tmp, dim);
            tiny_llm_quantize_row_q8(heap_tmp, q_out, sc_out, dim);
            free(heap_tmp);
            return;
        }
    }
    tiny_llm_quantize_row_q8(src, q_out, sc_out, dim);
}

static void apply_zo_adapter_inplace(const TinyLlmContext* ctx, float* x_vec) {
    if (!ctx->zo_enabled || !ctx->zo_A || !ctx->zo_B || !ctx->zo_h_tmp) return;
    const uint32_t dim = ctx->hdr.dim;
    for (uint32_t r = 0; r < TINY_LLM_ZO_RANK; ++r) {
        float acc = 0.0f;
        const float* a_col = ctx->zo_A + (size_t)r * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            acc += x_vec[i] * a_col[i];
        }
        ctx->zo_h_tmp[r] = acc;
    }
    for (uint32_t i = 0; i < dim; ++i) {
        float delta = 0.0f;
        for (uint32_t r = 0; r < TINY_LLM_ZO_RANK; ++r) {
            delta += ctx->zo_h_tmp[r] * ctx->zo_B[(size_t)r * dim + i];
        }
        x_vec[i] += delta;
    }
}

/* ---------- SSD-LLaMA Global LFU+LRU Expert-Pack Cache & Subset Matmul ---------- */

static const uint8_t* fetch_expert_pack(TinyLlmContext* ctx,
                                        uint32_t layer,
                                        uint32_t expert,
                                        int32_t next_layer,
                                        int32_t next_expert) {
    const size_t pack_bytes = ctx->expert_pack_bytes;
    const uint32_t n_exp = ctx->moe_hdr.n_experts;
    const size_t off = ctx->experts_base_off + ((size_t)layer * n_exp + expert) * pack_bytes;

    /* Direct zero-copy pointer if entire model resides in PSRAM or XIP mmap */
    if (ctx->resident_blob && off + pack_bytes <= ctx->model_size_bytes) {
        ++ctx->expert_cache_hits;
        return ctx->resident_blob + off;
    }

    if (!ctx->expert_slots || ctx->n_expert_slots == 0) {
        return get_direct_tile_ptr(ctx, off, pack_bytes);
    }

    /* Periodic frequency aging keeps LFU responsive to topic shifts */
    ++ctx->cache_clock;
    if ((ctx->cache_clock & 255ULL) == 0ULL) {
        for (uint32_t s = 0; s < ctx->n_expert_slots; ++s) {
            ctx->expert_slots[s].freq >>= 1;
        }
    }

    /* 1. Cache hit lookup */
    for (uint32_t s = 0; s < ctx->n_expert_slots; ++s) {
        ExpertCacheSlot* sl = &ctx->expert_slots[s];
        if (sl->valid && sl->layer == (uint16_t)layer && sl->expert == (uint16_t)expert) {
            ++sl->freq;
            sl->last_use = ctx->cache_clock;
            ++ctx->expert_cache_hits;
            return sl->data;
        }
    }

    /* 2. Miss: choose empty slot or evict lowest LFU (tie-break: LRU) */
    uint32_t victim = 0;
    for (uint32_t s = 0; s < ctx->n_expert_slots; ++s) {
        if (!ctx->expert_slots[s].valid) {
            victim = s;
            break;
        }
        const ExpertCacheSlot* cur = &ctx->expert_slots[s];
        const ExpertCacheSlot* best = &ctx->expert_slots[victim];
        if (cur->freq < best->freq || (cur->freq == best->freq && cur->last_use < best->last_use)) {
            victim = s;
        }
    }

    /* HyPAIC Latency Hiding Buffer: trigger DCache preload for upcoming expert */
    if (next_layer >= 0 && next_expert >= 0) {
        const size_t next_off = ctx->experts_base_off +
                                ((size_t)next_layer * n_exp + (uint32_t)next_expert) * pack_bytes;
        maybe_preload_flash_tile(ctx, next_off, pack_bytes);
    }

    ExpertCacheSlot* sl = &ctx->expert_slots[victim];
    if (!read_model_bytes(ctx, off, sl->data, pack_bytes)) {
        return NULL;
    }
    sl->layer    = (uint16_t)layer;
    sl->expert   = (uint16_t)expert;
    sl->freq     = 1U;
    sl->last_use = ctx->cache_clock;
    sl->valid    = true;
    ++ctx->expert_cache_misses;
    return sl->data;
}

static void matmul_ptr_subset(TinyLlmContext* ctx,
                              const uint8_t* raw_mat,
                              uint32_t out_dim,
                              uint32_t in_dim,
                              const uint32_t* sel_toks,
                              uint32_t n_sel,
                              const int8_t* x_q8,
                              const float* x_scales,
                              bool sequential_x,
                              float* y_out) {
    const uint32_t quant_type = ctx->hdr.quant_type;
    const size_t row_bytes    = tllm_quant_row_bytes(in_dim, quant_type);
    const int n_blocks32      = (int)(in_dim / TLLM_GROUP_SIZE);

    for (uint32_t row = 0; row < out_dim; ++row) {
        const uint8_t* raw_row = raw_mat + (size_t)row * row_bytes;
        if (quant_type == TLLM_QUANT_TQ1_0) {
            tiny_llm_unpack_tq10_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
        } else if (quant_type == TLLM_QUANT_TQ1_58) {
            tiny_llm_unpack_tq158_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
        } else if (quant_type == TLLM_QUANT_Q4_0 || quant_type == TLLM_QUANT_Q4_H) {
            tiny_llm_unpack_q4_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
        } else {
            tiny_llm_unpack_q8_row(raw_row, ctx->w_s8_sram, ctx->w_sc_sram, (int)in_dim);
        }

        for (uint32_t j = 0; j < n_sel; ++j) {
            const uint32_t xi = sequential_x ? j : sel_toks[j];
            const int8_t* xt  = x_q8 + (size_t)xi * in_dim;
            const float*  xst = x_scales + (size_t)xi * (size_t)n_blocks32;
            y_out[(size_t)j * out_dim + row] = tiny_llm_dot_unpacked_s8_q8(
                ctx->w_s8_sram, ctx->w_sc_sram, xt, xst, ctx->dot_sram, n_blocks32);
        }
    }
}

static bool forward_moe_ffn(TinyLlmContext* ctx, uint32_t layer, uint32_t batch_size) {
    const uint32_t dim   = ctx->hdr.dim;
    const uint32_t eh    = ctx->moe_hdr.expert_hidden_dim;
    const uint32_t n_exp = ctx->moe_hdr.n_experts;
    const uint32_t top_k = (ctx->moe_hdr.n_experts_active > 0 && ctx->moe_hdr.n_experts_active <= n_exp)
                               ? ctx->moe_hdr.n_experts_active
                               : 1U;
    const uint32_t n_blocks_d  = dim / TLLM_GROUP_SIZE;
    const uint32_t n_blocks_eh = eh / TLLM_GROUP_SIZE;
    const size_t row_d  = tllm_quant_row_bytes(dim, ctx->hdr.quant_type);
    const size_t row_eh = tllm_quant_row_bytes(eh, ctx->hdr.quant_type);
    const float* rw     = ctx->router_w + (size_t)layer * n_exp * dim;

    if (n_exp > TINY_LLM_MAX_EXPERTS) return false;

    /* Per-token routing assignments (compact stack arrays) */
    uint8_t sel_exp[TINY_LLM_MAX_EXPERTS][64];
    float   sel_w[TINY_LLM_MAX_EXPERTS][64];
    uint32_t sel_cnt[TINY_LLM_MAX_EXPERTS];
    memset(sel_cnt, 0, sizeof(sel_cnt));

    if (batch_size > 64U) return false;

    for (uint32_t t = 0; t < batch_size; ++t) {
        const float* xt = ctx->x_norm + (size_t)t * dim;
        float r_logits[TINY_LLM_MAX_EXPERTS];
        for (uint32_t e = 0; e < n_exp; ++e) {
            const float* re = rw + (size_t)e * dim;
            float acc = 0.0f;
            for (uint32_t i = 0; i < dim; ++i) acc += xt[i] * re[i];
            r_logits[e] = acc;
        }
        tiny_llm_softmax(r_logits, (int)n_exp);

        /* Top-k expert selection + renormalization */
        uint32_t chosen[TINY_LLM_MAX_EXPERTS];
        float    c_w[TINY_LLM_MAX_EXPERTS];
        float    w_sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t best_e = 0;
            float best_p = -1.0f;
            for (uint32_t e = 0; e < n_exp; ++e) {
                bool used = false;
                for (uint32_t p = 0; p < k; ++p) {
                    if (chosen[p] == e) { used = true; break; }
                }
                if (!used && r_logits[e] > best_p) {
                    best_p = r_logits[e];
                    best_e = e;
                }
            }
            chosen[k] = best_e;
            c_w[k]    = (best_p > 0.0f) ? best_p : 0.0f;
            w_sum    += c_w[k];
        }
        const float inv_sum = (w_sum > 1e-9f) ? (1.0f / w_sum) : (1.0f / (float)top_k);
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t e = chosen[k];
            const uint32_t c = sel_cnt[e]++;
            sel_exp[e][c] = (uint8_t)t;
            sel_w[e][c]   = c_w[k] * inv_sum;
        }
    }

    memset(ctx->moe_acc, 0, (size_t)batch_size * dim * sizeof(float));

    /* SSD-LLaMA Sec. 3.3: visit each active expert ONCE per batch (grouped rows) */
    for (uint32_t e = 0; e < n_exp; ++e) {
        const uint32_t n_sel = sel_cnt[e];
        if (n_sel == 0U) continue;

        /* Find next active expert in this layer for HyPAIC prefetch hint */
        int32_t next_e = -1;
        for (uint32_t ne = e + 1U; ne < n_exp; ++ne) {
            if (sel_cnt[ne] > 0U) { next_e = (int32_t)ne; break; }
        }

        const uint8_t* pack = fetch_expert_pack(
            ctx, layer, e, (next_e >= 0) ? (int32_t)layer : -1, next_e);
        if (!pack) return false;

        const uint8_t* w1_ptr = pack;
        const uint8_t* w3_ptr = w1_ptr + (size_t)eh * row_d;
        const uint8_t* w2_ptr = w3_ptr + (size_t)eh * row_d;

        uint32_t tok_idx[64];
        for (uint32_t j = 0; j < n_sel; ++j) tok_idx[j] = sel_exp[e][j];

        matmul_ptr_subset(ctx, w1_ptr, eh, dim, tok_idx, n_sel,
                          ctx->x_q8, ctx->x_scales, false, ctx->h1_buf);
        matmul_ptr_subset(ctx, w3_ptr, eh, dim, tok_idx, n_sel,
                          ctx->x_q8, ctx->x_scales, false, ctx->h3_buf);
        tiny_llm_swiglu_inplace(ctx->h1_buf, ctx->h3_buf, (int)(n_sel * eh));

        for (uint32_t j = 0; j < n_sel; ++j) {
            float* h_row = ctx->h1_buf + (size_t)j * eh;
            if (ctx->use_subln && ctx->rms_ffn_sub) {
                tiny_llm_rmsnorm(h_row, h_row, ctx->rms_ffn_sub + (size_t)layer * ctx->ffn_sub_dim,
                                 (int)eh, ctx->hdr.rms_eps);
            }
            quantize_act_row(ctx, h_row,
                             ctx->moe_x_q8 + (size_t)j * eh,
                             ctx->moe_x_sc + (size_t)j * n_blocks_eh,
                             (int)eh);
        }

        matmul_ptr_subset(ctx, w2_ptr, dim, eh, tok_idx, n_sel,
                          ctx->moe_x_q8, ctx->moe_x_sc, true, ctx->moe_out_tmp);

        for (uint32_t j = 0; j < n_sel; ++j) {
            const uint32_t t = tok_idx[j];
            const float gw   = sel_w[e][j];
            float* dst = ctx->moe_acc + (size_t)t * dim;
            const float* src = ctx->moe_out_tmp + (size_t)j * dim;
            for (uint32_t i = 0; i < dim; ++i) dst[i] += gw * src[i];
        }
    }

    for (size_t i = 0; i < (size_t)batch_size * dim; ++i) {
        ctx->x_buf[i] += ctx->moe_acc[i];
    }
    return true;
}

/* ---------- MFlashKV 4x Softmax Pool Block Summary Helper ---------- */

static void refresh_mflash_block_summary(TinyLlmContext* ctx, uint32_t layer, uint32_t kv_layer, uint32_t blk, uint32_t pos) {
    const uint32_t B = ctx->kv_block_size;
    const uint32_t kv_dim = ctx->kv_dim;
    const uint32_t p0 = blk * B;
    uint32_t p1 = p0 + B;
    if (p1 > pos + 1U) p1 = pos + 1U;
    if (p1 <= p0) return;

    const size_t layer_kv_base = (size_t)kv_layer * ctx->hdr.max_seq_len;
    const size_t kv_i4_stride  = (size_t)(kv_dim / 2U);
    const size_t blk_idx       = (size_t)kv_layer * ctx->max_kv_blocks + blk;
    float* dst = ctx->k_block_sum + blk_idx * kv_dim;
    const float* pw = ctx->pool_w ? (ctx->pool_w + (size_t)layer * kv_dim) : NULL;

    memset(dst, 0, (size_t)kv_dim * sizeof(float));
    for (uint32_t p = p0; p < p1; ++p) {
        const size_t slot = layer_kv_base + p;
        const float ks = ctx->k_scales[slot];
        if (ctx->use_int4_kv) {
            const uint8_t* kp = ctx->k_cache_i4 + slot * kv_i4_stride;
            for (uint32_t d = 0; d < kv_dim; ++d) {
                const uint8_t byte = kp[d >> 1];
                const int q = (d & 1U) ? ((int)(byte >> 4) - 8) : ((int)(byte & 0x0FU) - 8);
                dst[d] += (float)q * ks;
            }
        } else {
            const int8_t* kp = ctx->k_cache + slot * kv_dim;
            for (uint32_t d = 0; d < kv_dim; ++d) {
                dst[d] += (float)kp[d] * ks;
            }
        }
    }
    const float inv_n = 1.0f / (float)(p1 - p0);
    for (uint32_t d = 0; d < kv_dim; ++d) {
        dst[d] *= inv_n * (pw ? pw[d] : 1.0f);
    }
    ctx->k_block_dirty[blk_idx] = 0U;
}

/* ---------- Single Layer Forward (Shared by Standard & Latent-Thinking Passes) ---------- */

static bool forward_single_layer(TinyLlmContext* ctx,
                                 uint32_t l,
                                 uint32_t kv_l,
                                 uint32_t batch_size,
                                 uint32_t pos_start) {
    const uint32_t dim        = ctx->hdr.dim;
    const uint32_t hidden_dim = ctx->hdr.hidden_dim;
    const uint32_t kv_dim     = ctx->kv_dim;
    const uint32_t n_heads    = ctx->hdr.n_heads;
    const uint32_t head_dim   = ctx->head_dim;
    const uint32_t n_blocks_d = dim / TLLM_GROUP_SIZE;
    const uint32_t n_blocks_h = hidden_dim / TLLM_GROUP_SIZE;
    const float inv_sqrt_hd   = 1.0f / sqrtf((float)head_dim);

    const float* rms_att_w = ctx->rms_att + (size_t)l * dim;
    const float* rms_ffn_w = ctx->rms_ffn + (size_t)l * dim;

    /* 2a. Pre-Attention RMSNorm + Q8 activation quantization (FWHT-32 for Q4_H) */
    for (uint32_t t = 0; t < batch_size; ++t) {
        tiny_llm_rmsnorm(ctx->x_norm + (size_t)t * dim,
                         ctx->x_buf + (size_t)t * dim,
                         rms_att_w, (int)dim, ctx->hdr.rms_eps);
        quantize_act_row(ctx,
                         ctx->x_norm + (size_t)t * dim,
                         ctx->x_q8 + (size_t)t * dim,
                         ctx->x_scales + (size_t)t * n_blocks_d,
                         (int)dim);
    }

    /* 2b. Q, K, V projections (PSRAM-pinned for v3 MoE, streamed for v1/v2) */
    if (!matmul_stream_batch(ctx, ctx->layers[l].wq_off, dim, dim, batch_size,
                             ctx->x_q8, ctx->x_scales, ctx->q_buf)) return false;
    if (!matmul_stream_batch(ctx, ctx->layers[l].wk_off, kv_dim, dim, batch_size,
                             ctx->x_q8, ctx->x_scales, ctx->k_tmp)) return false;
    if (!matmul_stream_batch(ctx, ctx->layers[l].wv_off, kv_dim, dim, batch_size,
                             ctx->x_q8, ctx->x_scales, ctx->v_tmp)) return false;

    /* 2c. Optional Gemma-3 / Qwen3 QK-Norm + Precomputed RoPE + INT8/INT4 KV cache update */
    const size_t layer_kv_base = (size_t)kv_l * ctx->hdr.max_seq_len;
    const size_t kv_i4_stride  = (size_t)(kv_dim / 2U);
    for (uint32_t t = 0; t < batch_size; ++t) {
        const uint32_t pos = pos_start + t;
        float* qt = ctx->q_buf + (size_t)t * dim;
        float* kt = ctx->k_tmp + (size_t)t * kv_dim;
        float* vt = ctx->v_tmp + (size_t)t * kv_dim;

        if (ctx->use_qk_norm && ctx->q_norm && ctx->k_norm) {
            const float* qnw = ctx->q_norm + (size_t)l * head_dim;
            const float* knw = ctx->k_norm + (size_t)l * head_dim;
            for (uint32_t h = 0; h < n_heads; ++h) {
                float* qh = qt + (size_t)h * head_dim;
                tiny_llm_rmsnorm(qh, qh, qnw, (int)head_dim, ctx->hdr.rms_eps);
            }
            for (uint32_t h = 0; h < ctx->hdr.n_kv_heads; ++h) {
                float* kh = kt + (size_t)h * head_dim;
                tiny_llm_rmsnorm(kh, kh, knw, (int)head_dim, ctx->hdr.rms_eps);
            }
        }

        tiny_llm_rope_apply_cached(qt, (int)n_heads, (int)head_dim, (int)pos, ctx->rope_cos, ctx->rope_sin);
        tiny_llm_rope_apply_cached(kt, (int)ctx->hdr.n_kv_heads, (int)head_dim, (int)pos, ctx->rope_cos, ctx->rope_sin);

        const size_t cache_slot = layer_kv_base + pos;
        if (ctx->use_int4_kv) {
            ctx->k_scales[cache_slot] = tiny_llm_quantize_kv_int4(
                kt, ctx->k_cache_i4 + cache_slot * kv_i4_stride, (int)kv_dim);
            ctx->v_scales[cache_slot] = tiny_llm_quantize_kv_int4(
                vt, ctx->v_cache_i4 + cache_slot * kv_i4_stride, (int)kv_dim);
        } else {
            ctx->k_scales[cache_slot] = tiny_llm_quantize_kv_vec(
                kt, ctx->k_cache + cache_slot * kv_dim, (int)kv_dim);
            ctx->v_scales[cache_slot] = tiny_llm_quantize_kv_vec(
                vt, ctx->v_cache + cache_slot * kv_dim, (int)kv_dim);
        }
        if (ctx->k_block_dirty && ctx->kv_block_size > 0U) {
            ctx->k_block_dirty[(size_t)kv_l * ctx->max_kv_blocks + (pos / ctx->kv_block_size)] = 1U;
        }
    }

    /* 2d. Causal Grouped-Query Attention (with optional MFlashKV sparse block selection) */
    for (uint32_t t = 0; t < batch_size; ++t) {
        const uint32_t pos = pos_start + t;
        const float* qt    = ctx->q_buf + (size_t)t * dim;
        float* att_out     = ctx->x_norm + (size_t)t * dim;
        const bool use_sparse = ctx->use_mflash_pool && ctx->enable_mflash_sparse_kv &&
                                ctx->k_block_sum && ctx->kv_block_size > 0U &&
                                (pos >= (ctx->kv_top_blocks + 3U) * ctx->kv_block_size);

        if (use_sparse) {
            const uint32_t B = ctx->kv_block_size;
            const uint32_t cur_blk = pos / B;
            for (uint32_t b = 0; b <= cur_blk; ++b) {
                if (ctx->k_block_dirty[(size_t)kv_l * ctx->max_kv_blocks + b]) {
                    refresh_mflash_block_summary(ctx, l, kv_l, b, pos);
                }
                ctx->kv_block_sel[b] = 0U;
            }
            ctx->kv_block_sel[0] = 1U;
            ctx->kv_block_sel[cur_blk] = 1U;
            if (cur_blk > 0U) ctx->kv_block_sel[cur_blk - 1U] = 1U;
            for (uint32_t b = 1U; b + 1U < cur_blk; ++b) {
                const float* ks = ctx->k_block_sum + ((size_t)kv_l * ctx->max_kv_blocks + b) * kv_dim;
                float sc = 0.0f;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kv_off = (h / ctx->n_rep) * head_dim;
                    const float* qh = qt + (size_t)h * head_dim;
                    for (uint32_t d = 0; d < head_dim; ++d) sc += qh[d] * ks[kv_off + d];
                }
                ctx->kv_block_score[b] = sc;
            }
            for (uint32_t k = 0; k < ctx->kv_top_blocks; ++k) {
                int32_t best_b = -1;
                float best_s = -1e30f;
                for (uint32_t b = 1U; b + 1U < cur_blk; ++b) {
                    if (!ctx->kv_block_sel[b] && ctx->kv_block_score[b] > best_s) {
                        best_s = ctx->kv_block_score[b];
                        best_b = (int32_t)b;
                    }
                }
                if (best_b < 0) break;
                ctx->kv_block_sel[best_b] = 1U;
            }
        }

        for (uint32_t h = 0; h < n_heads; ++h) {
            const uint32_t kv_h = h / ctx->n_rep;
            const int kv_off    = (int)(kv_h * head_dim);
            const float* qh     = qt + (size_t)h * head_dim;

            for (uint32_t p = 0; p <= pos; ++p) {
                if (use_sparse && !ctx->kv_block_sel[p / ctx->kv_block_size]) {
                    ctx->att_scores[p] = -1e30f;
                    continue;
                }
                const size_t slot = layer_kv_base + p;
                if (ctx->use_int4_kv) {
                    const uint8_t* kp = ctx->k_cache_i4 + slot * kv_i4_stride;
                    const float dot = tiny_llm_dot_f32_kv_int4(qh, kp, (int)head_dim, kv_off);
                    ctx->att_scores[p] = (dot * ctx->k_scales[slot]) * inv_sqrt_hd;
                } else {
                    const int8_t* kp  = ctx->k_cache + slot * kv_dim + (size_t)kv_off;
                    const float ks    = ctx->k_scales[slot];
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        dot += qh[d] * (float)kp[d];
                    }
                    ctx->att_scores[p] = (dot * ks) * inv_sqrt_hd;
                }
            }
            tiny_llm_softmax(ctx->att_scores, (int)(pos + 1));
            float* oh = att_out + (size_t)h * head_dim;
            memset(oh, 0, (size_t)head_dim * sizeof(float));
            for (uint32_t p = 0; p <= pos; ++p) {
                if (use_sparse && !ctx->kv_block_sel[p / ctx->kv_block_size]) continue;
                const size_t slot = layer_kv_base + p;
                const float w_att = ctx->att_scores[p] * ctx->v_scales[slot];
                if (ctx->use_int4_kv) {
                    tiny_llm_acc_f32_kv_int4(oh, w_att, ctx->v_cache_i4 + slot * kv_i4_stride,
                                             (int)head_dim, kv_off);
                } else {
                    const int8_t* vp = ctx->v_cache + slot * kv_dim + (size_t)kv_off;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        oh[d] += w_att * (float)vp[d];
                    }
                }
            }
        }
    }

    /* 2e. Optional BitDistill SubLN + Attention output projection wo + residual */
    for (uint32_t t = 0; t < batch_size; ++t) {
        float* row_ptr = ctx->x_norm + (size_t)t * dim;
        if (ctx->use_subln && ctx->rms_att_sub) {
            tiny_llm_rmsnorm(row_ptr, row_ptr, ctx->rms_att_sub + (size_t)l * dim,
                             (int)dim, ctx->hdr.rms_eps);
        }
        quantize_act_row(ctx, row_ptr,
                         ctx->x_q8 + (size_t)t * dim,
                         ctx->x_scales + (size_t)t * n_blocks_d,
                         (int)dim);
    }
    if (!matmul_stream_batch(ctx, ctx->layers[l].wo_off, dim, dim, batch_size,
                             ctx->x_q8, ctx->x_scales, ctx->q_buf)) return false;
    for (size_t i = 0; i < (size_t)batch_size * dim; ++i) {
        ctx->x_buf[i] += ctx->q_buf[i];
    }

    /* 2f. Pre-FFN RMSNorm + Dense SwiGLU OR Sparse MoE Expert-Pack FFN + residual */
    for (uint32_t t = 0; t < batch_size; ++t) {
        tiny_llm_rmsnorm(ctx->x_norm + (size_t)t * dim,
                         ctx->x_buf + (size_t)t * dim,
                         rms_ffn_w, (int)dim, ctx->hdr.rms_eps);
        quantize_act_row(ctx,
                         ctx->x_norm + (size_t)t * dim,
                         ctx->x_q8 + (size_t)t * dim,
                         ctx->x_scales + (size_t)t * n_blocks_d,
                         (int)dim);
    }
    if (ctx->is_moe) {
        if (!forward_moe_ffn(ctx, l, batch_size)) return false;
    } else {
        if (!matmul_stream_batch(ctx, ctx->layers[l].w1_off, hidden_dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->h1_buf)) return false;
        if (!matmul_stream_batch(ctx, ctx->layers[l].w3_off, hidden_dim, dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->h3_buf)) return false;

        tiny_llm_swiglu_inplace(ctx->h1_buf, ctx->h3_buf, (int)(batch_size * hidden_dim));

        for (uint32_t t = 0; t < batch_size; ++t) {
            float* h_row = ctx->h1_buf + (size_t)t * hidden_dim;
            if (ctx->use_subln && ctx->rms_ffn_sub) {
                tiny_llm_rmsnorm(h_row, h_row, ctx->rms_ffn_sub + (size_t)l * ctx->ffn_sub_dim,
                                 (int)hidden_dim, ctx->hdr.rms_eps);
            }
            quantize_act_row(ctx, h_row,
                             ctx->x_q8 + (size_t)t * hidden_dim,
                             ctx->x_scales + (size_t)t * n_blocks_h,
                             (int)hidden_dim);
        }
        if (!matmul_stream_batch(ctx, ctx->layers[l].w2_off, dim, hidden_dim, batch_size,
                                 ctx->x_q8, ctx->x_scales, ctx->q_buf)) return false;
        for (size_t i = 0; i < (size_t)batch_size * dim; ++i) {
            ctx->x_buf[i] += ctx->q_buf[i];
        }
    }

#if defined(ESP_PLATFORM)
    taskYIELD();
#endif
    return true;
}

static void apply_rrt_lora_inplace(const TinyLlmContext* ctx,
                                   uint32_t loop_r,
                                   uint32_t layer_idx,
                                   uint32_t batch_size) {
    if (!ctx->has_rrt_lora || !ctx->rrt_A || !ctx->rrt_B || !ctx->rrt_h_tmp) return;
    if (loop_r >= ctx->think_loops) return;
    const uint32_t span = ctx->think_end - ctx->think_start;
    if (layer_idx >= span) return;
    const uint32_t rank = ctx->rrt_lora_rank;
    const uint32_t dim  = ctx->hdr.dim;
    const size_t base   = ((size_t)loop_r * span + layer_idx) * (size_t)rank * dim;
    const float* A      = ctx->rrt_A + base;
    const float* B      = ctx->rrt_B + base;

    for (uint32_t t = 0U; t < batch_size; ++t) {
        float* xv = ctx->x_buf + (size_t)t * dim;
        for (uint32_t k = 0U; k < rank; ++k) {
            const float* ak = A + (size_t)k * dim;
            float acc = 0.0f;
            for (uint32_t i = 0U; i < dim; ++i) acc += xv[i] * ak[i];
            ctx->rrt_h_tmp[k] = acc;
        }
        for (uint32_t i = 0U; i < dim; ++i) {
            float delta = 0.0f;
            for (uint32_t k = 0U; k < rank; ++k) delta += ctx->rrt_h_tmp[k] * B[(size_t)k * dim + i];
            xv[i] += delta;
        }
    }
}

static void copy_kv_slot(TinyLlmContext* ctx, uint32_t src_kv_l, uint32_t dst_kv_l, uint32_t pos) {
    const size_t src_slot = (size_t)src_kv_l * ctx->hdr.max_seq_len + pos;
    const size_t dst_slot = (size_t)dst_kv_l * ctx->hdr.max_seq_len + pos;
    ctx->k_scales[dst_slot] = ctx->k_scales[src_slot];
    ctx->v_scales[dst_slot] = ctx->v_scales[src_slot];
    if (ctx->use_int4_kv) {
        const size_t stride = (size_t)(ctx->kv_dim / 2U);
        memcpy(ctx->k_cache_i4 + dst_slot * stride, ctx->k_cache_i4 + src_slot * stride, stride);
        memcpy(ctx->v_cache_i4 + dst_slot * stride, ctx->v_cache_i4 + src_slot * stride, stride);
    } else {
        const size_t stride = (size_t)ctx->kv_dim;
        memcpy(ctx->k_cache + dst_slot * stride, ctx->k_cache + src_slot * stride, stride);
        memcpy(ctx->v_cache + dst_slot * stride, ctx->v_cache + src_slot * stride, stride);
    }
    if (ctx->k_block_dirty && ctx->kv_block_size > 0U) {
        ctx->k_block_dirty[(size_t)dst_kv_l * ctx->max_kv_blocks + (pos / ctx->kv_block_size)] = 1U;
    }
}

/* ---------- Unified Forward Pass (Layer-Range Reusable for LEVER & Latent Loops) ---------- */

static bool forward_layers_range(TinyLlmContext* ctx,
                                 const int32_t* tokens,
                                 uint32_t batch_size,
                                 uint32_t pos_start,
                                 uint32_t layer_start,
                                 uint32_t layer_end) {
    const uint32_t dim         = ctx->hdr.dim;
    const uint32_t emb_qt      = ctx->emb_quant_type;
    const size_t emb_row_bytes = tllm_quant_row_bytes(dim, emb_qt);

    if (batch_size == 0 || batch_size > ctx->max_batch ||
        pos_start + batch_size > ctx->hdr.max_seq_len) {
        return false;
    }

    if (layer_start == 0) {
        for (uint32_t t = 0; t < batch_size; ++t) {
            int32_t tid = tokens[t];
            if (tid < 0 || (uint32_t)tid >= ctx->hdr.vocab_size) tid = 0;
            const size_t row_off = ctx->tok_emb_off + (size_t)tid * emb_row_bytes;
            if (!read_model_bytes(ctx, row_off, ctx->tile_buf, emb_row_bytes)) {
                return false;
            }
            tiny_llm_dequant_row_f32(ctx->tile_buf, emb_qt,
                                     ctx->x_buf + (size_t)t * dim, (int)dim);
        }
    }

    const uint32_t loops = (ctx->active_think_loops > 0U) ? ctx->active_think_loops : ctx->think_loops;
    const bool use_loop = ctx->has_think_loop && ctx->think_norm && ctx->think_entry_buf &&
                          loops > 1U && layer_start == 0U && layer_end == ctx->hdr.n_layers;

    if (use_loop) {
        const uint32_t ts = ctx->think_start;
        const uint32_t te = ctx->think_end;
        const uint32_t span = te - ts;
        for (uint32_t l = 0U; l < ts; ++l) {
            if (!forward_single_layer(ctx, l, l, batch_size, pos_start)) return false;
        }
        memcpy(ctx->think_entry_buf, ctx->x_buf, (size_t)batch_size * dim * sizeof(float));

        /* Vana v4 MoR token-level recursion gate: compute per-token g in (0, 1) */
        float mor_gates[64];
        bool skip_extra_loops = false;
        if (ctx->has_mor_router && ctx->mor_w && batch_size <= 64U) {
            for (uint32_t t = 0U; t < batch_size; ++t) {
                const float* xe = ctx->think_entry_buf + (size_t)t * dim;
                float z = ctx->mor_b;
                for (uint32_t i = 0U; i < dim; ++i) z += xe[i] * ctx->mor_w[i];
                mor_gates[t] = 1.0f / (1.0f + tiny_llm_fast_expf(-z));
            }
            if (batch_size == 1U && mor_gates[0] < 0.35f) {
                skip_extra_loops = true;
            }
        }

        for (uint32_t r = 0U; r < loops; ++r) {
            if (r > 0U && skip_extra_loops) {
                /* KV-safe zero-lag early skip: mirror r=0 KV slot into loop r's KV cache */
                for (uint32_t l = ts; l < te; ++l) {
                    const uint32_t kv_l = ctx->hdr.n_layers + (r - 1U) * span + (l - ts);
                    copy_kv_slot(ctx, l, kv_l, pos_start);
                }
                continue;
            }
            if (r > 0U && ctx->has_mor_router && ctx->think_prev_buf) {
                memcpy(ctx->think_prev_buf, ctx->x_buf, (size_t)batch_size * dim * sizeof(float));
            }
            if (r > 0U) {
                for (uint32_t t = 0U; t < batch_size; ++t) {
                    float* xr = ctx->x_buf + (size_t)t * dim;
                    float* xn = ctx->x_norm + (size_t)t * dim;
                    const float* xe = ctx->think_entry_buf + (size_t)t * dim;
                    tiny_llm_rmsnorm(xn, xr, ctx->think_norm, (int)dim, ctx->hdr.rms_eps);
                    for (uint32_t i = 0U; i < dim; ++i) {
                        xr[i] = 0.5f * (xe[i] + xn[i]);
                    }
                }
            }
            for (uint32_t l = ts; l < te; ++l) {
                const uint32_t kv_l = (r == 0U) ? l : (ctx->hdr.n_layers + (r - 1U) * span + (l - ts));
                if (!forward_single_layer(ctx, l, kv_l, batch_size, pos_start)) return false;
                if (ctx->has_rrt_lora) {
                    apply_rrt_lora_inplace(ctx, r, l - ts, batch_size);
                }
            }
            if (r > 0U && ctx->has_mor_router && ctx->think_prev_buf && batch_size <= 64U) {
                for (uint32_t t = 0U; t < batch_size; ++t) {
                    const float g = mor_gates[t];
                    const float om = 1.0f - g;
                    float* xr = ctx->x_buf + (size_t)t * dim;
                    const float* xp = ctx->think_prev_buf + (size_t)t * dim;
                    for (uint32_t i = 0U; i < dim; ++i) xr[i] = g * xr[i] + om * xp[i];
                }
            }
        }
        for (uint32_t l = te; l < ctx->hdr.n_layers; ++l) {
            if (!forward_single_layer(ctx, l, l, batch_size, pos_start)) return false;
        }
        return true;
    }

    for (uint32_t l = layer_start; l < layer_end; ++l) {
        if (!forward_single_layer(ctx, l, l, batch_size, pos_start)) return false;
    }
    return true;
}

static bool project_lm_head(TinyLlmContext* ctx, const float* h_vec, const float* norm_w, bool allow_zo) {
    const uint32_t dim = ctx->hdr.dim;
    const float* src = h_vec;
    if (allow_zo && ctx->zo_enabled && !ctx->zo_bypass && ctx->zo_steps > 0 && ctx->zo_x_tmp) {
        memcpy(ctx->zo_x_tmp, h_vec, (size_t)dim * sizeof(float));
        apply_zo_adapter_inplace(ctx, ctx->zo_x_tmp);
        src = ctx->zo_x_tmp;
    }
    tiny_llm_rmsnorm(ctx->x_norm, src, norm_w, (int)dim, ctx->hdr.rms_eps);
    if (ctx->emb_quant_type == TLLM_QUANT_Q8_0) {
        tiny_llm_quantize_row_q8(ctx->x_norm, ctx->x_q8, ctx->x_scales, (int)dim);
    } else {
        quantize_act_row(ctx, ctx->x_norm, ctx->x_q8, ctx->x_scales, (int)dim);
    }
    if (!matmul_stream_batch_qt(ctx, ctx->lm_head_off, ctx->hdr.vocab_size, dim, 1,
                                ctx->emb_quant_type, ctx->x_q8, ctx->x_scales, ctx->logits)) {
        return false;
    }
    if (ctx->logit_softcap > 0.0f) {
        const float cap = ctx->logit_softcap;
        const float inv = 1.0f / cap;
        for (uint32_t i = 0; i < ctx->hdr.vocab_size; ++i) {
            ctx->logits[i] = cap * tanhf(ctx->logits[i] * inv);
        }
    }
    return true;
}

static bool forward_batch(TinyLlmContext* ctx,
                          const int32_t* tokens,
                          uint32_t batch_size,
                          uint32_t pos_start,
                          bool compute_logits) {
    if (!forward_layers_range(ctx, tokens, batch_size, pos_start, 0U, ctx->hdr.n_layers)) {
        return false;
    }
    if (compute_logits) {
        const float* x_last = ctx->x_buf + (size_t)(batch_size - 1U) * ctx->hdr.dim;
        return project_lm_head(ctx, x_last, ctx->rms_final, true);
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
    /* Window to last 32 tokens and penalize each unique token ID at most once */
    const size_t win_start = (n_recent > 32U) ? (n_recent - 32U) : 0U;
    for (size_t i = win_start; i < n_recent; ++i) {
        const int32_t tid = recent_ids[i];
        if (tid < 0 || (uint32_t)tid >= vocab_size) continue;
        bool already_seen = false;
        for (size_t j = win_start; j < i; ++j) {
            if (recent_ids[j] == tid) { already_seen = true; break; }
        }
        if (already_seen) continue;
        if (logits[tid] > 0.0f) logits[tid] /= rep_pen;
        else                    logits[tid] *= rep_pen;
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
    cfg.model_path             = NULL;
    cfg.partition_label        = "llm_weights";
    cfg.preload_to_psram       = false;
    cfg.use_int4_kv            = false;
    cfg.enable_zo_adapter      = true;
#if defined(ESP_PLATFORM)
    cfg.hot_psram_budget_bytes    = 2U * 1024U * 1024U;
    cfg.expert_cache_budget_bytes = 2U * 1024U * 1024U;
#else
    cfg.hot_psram_budget_bytes    = 0U;
    cfg.expert_cache_budget_bytes = 512U * 1024U;
#endif
    cfg.max_prefill_batch      = 48;
    cfg.tile_rows              = 32;
    cfg.enable_lever_spec      = true;
    cfg.enable_mflash_sparse_kv = true;
    return cfg;
}

TinyLlmGenParams tiny_llm_default_gen_params(void) {
    TinyLlmGenParams p;
    p.max_new_tokens         = 80;
    p.temperature            = 0.42f;
    p.top_k                  = 32;
    p.top_p                  = 0.90f;
    p.repetition_penalty     = 1.15f;
    p.seed                   = 0U;   /* Dynamic timer seed for fresh, non-repetitive answers */
    p.use_batched_prefill    = true;
    p.lever_draft_steps      = 3U;
    p.enable_nougat_rep_guard = true;
    p.max_think_tokens       = 48U;
    p.think_loops_override   = 0U;
    return p;
}

void tiny_llm_free(TinyLlmHandle* h) {
    if (!h) return;
    if (h->host_fp) fclose(h->host_fp);
#if defined(ESP_PLATFORM)
    if (h->mmap_active) {
        esp_partition_munmap(h->mmap_handle);
        h->mmap_active = false;
    }
#endif
    tiny_tokenizer_free(h->tok);
    free(h->layers);
    if (h->expert_slots) {
        for (uint32_t s = 0; s < h->n_expert_slots; ++s) {
            free_aligned_mem(h->expert_slots[s].data);
        }
        free(h->expert_slots);
    }
    free_aligned_mem(h->resident_blob);
    free_aligned_mem(h->hot_psram_blob);
    free_aligned_mem(h->rms_att);
    free_aligned_mem(h->rms_ffn);
    free_aligned_mem(h->rms_final);
    free_aligned_mem(h->rms_att_sub);
    free_aligned_mem(h->rms_ffn_sub);
    free_aligned_mem(h->rms_early_exit);
    free_aligned_mem(h->router_w);
    free_aligned_mem(h->pool_w);
    free_aligned_mem(h->q_norm);
    free_aligned_mem(h->k_norm);
    free_aligned_mem(h->think_norm);
    free_aligned_mem(h->think_entry_buf);
    free_aligned_mem(h->think_prev_buf);
    free_aligned_mem(h->rrt_A);
    free_aligned_mem(h->rrt_B);
    free_aligned_mem(h->rrt_h_tmp);
    free_aligned_mem(h->mor_w);
    free_aligned_mem(h->moe_acc);
    free_aligned_mem(h->moe_out_tmp);
    free_aligned_mem(h->moe_x_q8);
    free_aligned_mem(h->moe_x_sc);
    free_aligned_mem(h->k_block_sum);
    free_aligned_mem(h->k_block_dirty);
    free_aligned_mem(h->kv_block_sel);
    free_aligned_mem(h->kv_block_score);
    free_aligned_mem(h->rope_cos);
    free_aligned_mem(h->rope_sin);
    free_aligned_mem(h->k_cache);
    free_aligned_mem(h->v_cache);
    free_aligned_mem(h->k_cache_i4);
    free_aligned_mem(h->v_cache_i4);
    free_aligned_mem(h->k_scales);
    free_aligned_mem(h->v_scales);
    free_aligned_mem(h->x_buf);
    free_aligned_mem(h->x_norm);
    if (!h->buffers_aliased) {
        free_aligned_mem(h->q_buf);
        free_aligned_mem(h->k_tmp);
        free_aligned_mem(h->v_tmp);
    }
    free_aligned_mem(h->h1_buf);
    free_aligned_mem(h->h3_buf);
    free_aligned_mem(h->x_q8);
    free_aligned_mem(h->x_scales);
    free_aligned_mem(h->att_scores);
    free_aligned_mem(h->logits);
    free_aligned_mem(h->zo_A);
    free_aligned_mem(h->zo_B);
    free_aligned_mem(h->zo_h_tmp);
    free_aligned_mem(h->zo_x_tmp);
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
    if (ctx->hdr.magic != TLLM_MAGIC ||
        (ctx->hdr.version != TLLM_VERSION &&
         ctx->hdr.version != TLLM_VERSION_2 &&
         ctx->hdr.version != TLLM_VERSION_3) ||
        (ctx->hdr.quant_type != TLLM_QUANT_Q4_0 &&
         ctx->hdr.quant_type != TLLM_QUANT_Q8_0 &&
         ctx->hdr.quant_type != TLLM_QUANT_TQ1_58 &&
         ctx->hdr.quant_type != TLLM_QUANT_Q4_H &&
         ctx->hdr.quant_type != TLLM_QUANT_TQ1_0) ||
        ctx->hdr.group_size != TLLM_GROUP_SIZE ||
        ctx->hdr.dim == 0 || (ctx->hdr.dim % TLLM_GROUP_SIZE) != 0 ||
        ctx->hdr.hidden_dim == 0 || (ctx->hdr.hidden_dim % TLLM_GROUP_SIZE) != 0 ||
        ctx->hdr.n_heads == 0 || ctx->hdr.n_kv_heads == 0 ||
        (ctx->hdr.n_heads % ctx->hdr.n_kv_heads) != 0 ||
        (ctx->hdr.dim % ctx->hdr.n_heads) != 0) {
        tiny_llm_free(ctx);
        return false;
    }

    ctx->is_v3                   = (ctx->hdr.version == TLLM_VERSION_3);
    ctx->has_emb_q8              = ctx->is_v3 && ((ctx->hdr.flags & TLLM_FLAG_EMB_Q8) != 0U);
    ctx->emb_quant_type          = ctx->has_emb_q8 ? TLLM_QUANT_Q8_0 : ctx->hdr.quant_type;
    ctx->use_subln               = (ctx->hdr.flags & TLLM_FLAG_SUBLN) != 0U;
    ctx->use_int4_kv             = cfg.use_int4_kv || ((ctx->hdr.flags & TLLM_FLAG_INT4_KV) != 0U);
    ctx->enable_lever_spec       = cfg.enable_lever_spec;
    ctx->enable_mflash_sparse_kv = cfg.enable_mflash_sparse_kv;
    ctx->zo_enabled              = cfg.enable_zo_adapter;
    ctx->zo_rng                  = 0x7A374577U;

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
    if (ctx->is_v3) {
        if (!read_model_bytes(ctx, cursor, &ctx->moe_hdr, sizeof(TllmMoeExtHeader))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += sizeof(TllmMoeExtHeader);
        ctx->is_moe           = ((ctx->hdr.flags & TLLM_FLAG_MOE) != 0U) && (ctx->moe_hdr.n_experts > 1U);
        ctx->use_mflash_pool  = (ctx->hdr.flags & TLLM_FLAG_MFLASH_POOL) != 0U;
        ctx->use_qk_norm      = (ctx->hdr.flags & TLLM_FLAG_QKNORM) != 0U;
        ctx->think_loops      = tllm_think_loops(ctx->moe_hdr.think_config);
        ctx->think_start      = tllm_think_start(ctx->moe_hdr.think_config);
        ctx->think_end        = tllm_think_end(ctx->moe_hdr.think_config);
        ctx->logit_softcap    = tllm_logit_softcap(ctx->moe_hdr.think_config);
        ctx->rrt_lora_rank    = tllm_rrt_lora_rank(ctx->moe_hdr.think_config);
        ctx->has_think_loop   = ((ctx->hdr.flags & TLLM_FLAG_THINK_LOOP) != 0U) &&
                                ctx->think_loops > 1U && ctx->think_start < ctx->think_end &&
                                ctx->think_end <= n_layers;
        ctx->has_rrt_lora     = ((ctx->hdr.flags & TLLM_FLAG_RRT_LORA) != 0U) &&
                                ctx->has_think_loop && ctx->rrt_lora_rank > 0U;
        ctx->has_mor_router   = ((ctx->hdr.flags & TLLM_FLAG_MOR_ROUTER) != 0U) &&
                                ctx->has_think_loop;
        ctx->active_think_loops = ctx->has_think_loop ? ctx->think_loops : 1U;
        ctx->max_think_loops_alloc = ctx->has_think_loop ? ((ctx->think_loops > 3U) ? ctx->think_loops : 3U) : 1U;
        ctx->total_kv_layers  = n_layers + (ctx->has_think_loop
                                    ? (ctx->max_think_loops_alloc - 1U) * (ctx->think_end - ctx->think_start)
                                    : 0U);
        ctx->early_exit_layer = ((ctx->hdr.flags & TLLM_FLAG_LEVER_EXIT) != 0U)
                                    ? ctx->moe_hdr.early_exit_layer
                                    : 0U;
        ctx->kv_block_size    = (ctx->moe_hdr.kv_block_size > 0U) ? ctx->moe_hdr.kv_block_size : 16U;
        ctx->kv_top_blocks    = (ctx->moe_hdr.kv_top_blocks > 0U) ? ctx->moe_hdr.kv_top_blocks : 8U;
        ctx->max_kv_blocks    = (ctx->hdr.max_seq_len + ctx->kv_block_size - 1U) / ctx->kv_block_size;
        if (ctx->is_moe && (ctx->moe_hdr.expert_hidden_dim == 0U ||
                            (ctx->moe_hdr.expert_hidden_dim % TLLM_GROUP_SIZE) != 0U ||
                            ctx->moe_hdr.n_experts > TINY_LLM_MAX_EXPERTS)) {
            tiny_llm_free(ctx);
            return false;
        }
        ctx->expert_pack_bytes = ctx->is_moe ? (size_t)ctx->moe_hdr.expert_pack_bytes : 0U;
    } else {
        ctx->think_loops = 1U;
        ctx->active_think_loops = 1U;
        ctx->total_kv_layers = n_layers;
    }
    ctx->ffn_sub_dim = ctx->is_moe ? ctx->moe_hdr.expert_hidden_dim : hidden_dim;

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

    if (ctx->use_subln) {
        ctx->rms_att_sub = (float*)alloc_aligned_psram((size_t)n_layers * dim * sizeof(float), &ctx->psram_bytes);
        ctx->rms_ffn_sub = (float*)alloc_aligned_psram((size_t)n_layers * ctx->ffn_sub_dim * sizeof(float), &ctx->psram_bytes);
        if (!ctx->rms_att_sub || !ctx->rms_ffn_sub) {
            tiny_llm_free(ctx);
            return false;
        }
        for (uint32_t l = 0; l < n_layers; ++l) {
            if (!read_model_bytes(ctx, cursor, ctx->rms_att_sub + (size_t)l * dim, (size_t)dim * sizeof(float))) {
                tiny_llm_free(ctx);
                return false;
            }
            cursor += (size_t)dim * sizeof(float);
            if (!read_model_bytes(ctx, cursor, ctx->rms_ffn_sub + (size_t)l * ctx->ffn_sub_dim, (size_t)ctx->ffn_sub_dim * sizeof(float))) {
                tiny_llm_free(ctx);
                return false;
            }
            cursor += (size_t)ctx->ffn_sub_dim * sizeof(float);
        }
    }

    if (ctx->is_v3 && ctx->early_exit_layer > 0U && ctx->early_exit_layer < n_layers) {
        ctx->rms_early_exit = (float*)alloc_aligned_psram((size_t)dim * sizeof(float), &ctx->psram_bytes);
        if (!ctx->rms_early_exit || !read_model_bytes(ctx, cursor, ctx->rms_early_exit, (size_t)dim * sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += (size_t)dim * sizeof(float);
    }

    if (ctx->is_v3 && ctx->is_moe) {
        const size_t rw_floats = (size_t)n_layers * ctx->moe_hdr.n_experts * dim;
        ctx->router_w = (float*)alloc_aligned_psram(rw_floats * sizeof(float), &ctx->psram_bytes);
        if (!ctx->router_w || !read_model_bytes(ctx, cursor, ctx->router_w, rw_floats * sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += rw_floats * sizeof(float);
    }

    if (ctx->is_v3 && ctx->use_mflash_pool) {
        const size_t pw_floats = (size_t)n_layers * ctx->kv_dim;
        ctx->pool_w = (float*)alloc_aligned_psram(pw_floats * sizeof(float), &ctx->psram_bytes);
        if (!ctx->pool_w || !read_model_bytes(ctx, cursor, ctx->pool_w, pw_floats * sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += pw_floats * sizeof(float);
    }

    if (ctx->is_v3 && ctx->use_qk_norm) {
        const size_t qk_floats = (size_t)n_layers * ctx->head_dim;
        ctx->q_norm = (float*)alloc_aligned_psram(qk_floats * sizeof(float), &ctx->psram_bytes);
        ctx->k_norm = (float*)alloc_aligned_psram(qk_floats * sizeof(float), &ctx->psram_bytes);
        if (!ctx->q_norm || !ctx->k_norm) {
            tiny_llm_free(ctx);
            return false;
        }
        for (uint32_t l = 0; l < n_layers; ++l) {
            if (!read_model_bytes(ctx, cursor, ctx->q_norm + (size_t)l * ctx->head_dim, (size_t)ctx->head_dim * sizeof(float))) {
                tiny_llm_free(ctx);
                return false;
            }
            cursor += (size_t)ctx->head_dim * sizeof(float);
            if (!read_model_bytes(ctx, cursor, ctx->k_norm + (size_t)l * ctx->head_dim, (size_t)ctx->head_dim * sizeof(float))) {
                tiny_llm_free(ctx);
                return false;
            }
            cursor += (size_t)ctx->head_dim * sizeof(float);
        }
    }

    if (ctx->is_v3 && ctx->has_think_loop) {
        ctx->think_norm = (float*)alloc_aligned_psram((size_t)dim * sizeof(float), &ctx->psram_bytes);
        if (!ctx->think_norm || !read_model_bytes(ctx, cursor, ctx->think_norm, (size_t)dim * sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += (size_t)dim * sizeof(float);
    }

    if (ctx->is_v3 && ctx->has_rrt_lora) {
        const size_t span = (size_t)(ctx->think_end - ctx->think_start);
        const size_t rrt_floats = (size_t)ctx->think_loops * span * (size_t)ctx->rrt_lora_rank * dim;
        ctx->rrt_A     = (float*)alloc_aligned_psram(rrt_floats * sizeof(float), &ctx->psram_bytes);
        ctx->rrt_B     = (float*)alloc_aligned_psram(rrt_floats * sizeof(float), &ctx->psram_bytes);
        ctx->rrt_h_tmp = (float*)alloc_aligned_psram((size_t)ctx->rrt_lora_rank * sizeof(float), &ctx->psram_bytes);
        if (!ctx->rrt_A || !ctx->rrt_B || !ctx->rrt_h_tmp ||
            !read_model_bytes(ctx, cursor, ctx->rrt_A, rrt_floats * sizeof(float)) ||
            !read_model_bytes(ctx, cursor + rrt_floats * sizeof(float), ctx->rrt_B, rrt_floats * sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += 2U * rrt_floats * sizeof(float);
    }

    if (ctx->is_v3 && ctx->has_mor_router) {
        ctx->mor_w = (float*)alloc_aligned_psram((size_t)dim * sizeof(float), &ctx->psram_bytes);
        if (!ctx->mor_w ||
            !read_model_bytes(ctx, cursor, ctx->mor_w, (size_t)dim * sizeof(float)) ||
            !read_model_bytes(ctx, cursor + (size_t)dim * sizeof(float), &ctx->mor_b, sizeof(float))) {
            tiny_llm_free(ctx);
            return false;
        }
        cursor += ((size_t)dim + 1U) * sizeof(float);
    }

    const size_t row_d = tllm_quant_row_bytes(dim, qt);
    const size_t row_d_emb = tllm_quant_row_bytes(dim, ctx->emb_quant_type);
    const size_t row_h = tllm_quant_row_bytes(hidden_dim, qt);

    if (ctx->is_v3) {
        /* Hot Zone: tok_embeddings -> all attention projections -> optional lm_head */
        ctx->hot_zone_start_off = cursor;
        ctx->tok_emb_off = cursor;
        cursor += (size_t)ctx->hdr.vocab_size * row_d_emb;
        for (uint32_t l = 0; l < n_layers; ++l) {
            ctx->layers[l].wq_off = cursor; cursor += (size_t)dim * row_d;
            ctx->layers[l].wk_off = cursor; cursor += (size_t)ctx->kv_dim * row_d;
            ctx->layers[l].wv_off = cursor; cursor += (size_t)ctx->kv_dim * row_d;
            ctx->layers[l].wo_off = cursor; cursor += (size_t)dim * row_d;
        }
        if (ctx->hdr.flags & TLLM_FLAG_TIED_EMB) {
            ctx->lm_head_off = ctx->tok_emb_off;
        } else {
            ctx->lm_head_off = cursor;
            cursor += (size_t)ctx->hdr.vocab_size * row_d_emb;
        }
        ctx->hot_zone_end_off = cursor;

        /* Cold Zone: contiguous Expert-Pack pool (MoE) or dense FFN projections */
        ctx->experts_base_off = cursor;
        if (ctx->is_moe) {
            const size_t row_eh = tllm_quant_row_bytes(ctx->moe_hdr.expert_hidden_dim, qt);
            const size_t expected_pack = (size_t)ctx->moe_hdr.expert_hidden_dim * row_d * 2U +
                                         (size_t)dim * row_eh;
            if (ctx->expert_pack_bytes == 0U) ctx->expert_pack_bytes = expected_pack;
            if (ctx->expert_pack_bytes != expected_pack) {
                tiny_llm_free(ctx);
                return false;
            }
            cursor += (size_t)n_layers * ctx->moe_hdr.n_experts * ctx->expert_pack_bytes;
        } else {
            for (uint32_t l = 0; l < n_layers; ++l) {
                ctx->layers[l].w1_off = cursor; cursor += (size_t)hidden_dim * row_d;
                ctx->layers[l].w3_off = cursor; cursor += (size_t)hidden_dim * row_d;
                ctx->layers[l].w2_off = cursor; cursor += (size_t)dim * row_h;
            }
        }
    } else {
        /* Legacy TLLM v1 / v2 exact streaming layout */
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
    }
    ctx->model_size_bytes = cursor;

#if defined(ESP_PLATFORM)
    /* Oido v2: map llm_weights partition into XIP address space for DCache preload */
    if (ctx->flash_part && ctx->model_size_bytes <= ctx->flash_part->size) {
        const void* mapped = NULL;
        if (esp_partition_mmap(ctx->flash_part, 0, ctx->model_size_bytes,
                               ESP_PARTITION_MMAP_DATA, &mapped, &ctx->mmap_handle) == ESP_OK && mapped) {
            ctx->mmap_ptr = (const uint8_t*)mapped;
            ctx->mmap_active = true;
#if defined(CONFIG_IDF_TARGET_ESP32S3)
            ctx->using_xip_preload = true;
#endif
        }
    }
#endif

    /* Full PSRAM-resident preload for compact TQ1_58 / TQ1_0 / 6M / 16m_dense_bitnet models (<= 5.25 MiB) */
    if ((cfg.preload_to_psram || qt == TLLM_QUANT_TQ1_58 || qt == TLLM_QUANT_TQ1_0) &&
        ctx->model_size_bytes <= 5376U * 1024U) {
        uint8_t* blob = (uint8_t*)alloc_aligned_psram(ctx->model_size_bytes, &ctx->psram_bytes);
        if (blob && read_model_bytes(ctx, 0, blob, ctx->model_size_bytes)) {
            ctx->resident_blob = blob;
            ctx->weights_in_psram = true;
        } else {
            free_aligned_mem(blob);
            if (blob) ctx->psram_bytes -= ctx->model_size_bytes;
        }
    } else if (ctx->is_v3 && ctx->is_moe && ctx->hot_zone_end_off > ctx->hot_zone_start_off) {
        /* LLM in a flash / HyPAIC Selective Persistence: pin embeddings + ALL attention in PSRAM */
        const size_t hot_bytes = ctx->hot_zone_end_off - ctx->hot_zone_start_off;
        uint8_t* hot = (uint8_t*)alloc_aligned_psram(hot_bytes, &ctx->psram_bytes);
        if (hot && read_model_bytes(ctx, ctx->hot_zone_start_off, hot, hot_bytes)) {
            ctx->hot_psram_blob      = hot;
            ctx->hot_psram_start_off = ctx->hot_zone_start_off;
            ctx->hot_psram_end_off   = ctx->hot_zone_end_off;
        } else {
            free_aligned_mem(hot);
            if (hot) ctx->psram_bytes -= hot_bytes;
        }
    } else if (cfg.hot_psram_budget_bytes > 0 && !ctx->resident_blob) {
        /* Oido v2 hybrid hot-weight PSRAM cache (token emb + earliest layers at 89 MB/s) */
        const size_t hot_bytes = (ctx->model_size_bytes < cfg.hot_psram_budget_bytes)
                                     ? ctx->model_size_bytes
                                     : cfg.hot_psram_budget_bytes;
        uint8_t* hot = (uint8_t*)alloc_aligned_psram(hot_bytes, &ctx->psram_bytes);
        if (hot && read_model_bytes(ctx, 0, hot, hot_bytes)) {
            ctx->hot_psram_blob      = hot;
            ctx->hot_psram_start_off = 0U;
            ctx->hot_psram_end_off   = hot_bytes;
        } else {
            free_aligned_mem(hot);
            if (hot) ctx->psram_bytes -= hot_bytes;
        }
    }

    /* SSD-LLaMA Global LFU+LRU Contiguous Expert-Pack Cache Pool */
    if (ctx->is_v3 && ctx->is_moe && !ctx->resident_blob && ctx->expert_pack_bytes > 0U) {
        const uint32_t total_exp = n_layers * ctx->moe_hdr.n_experts;
        uint32_t n_slots = (uint32_t)(cfg.expert_cache_budget_bytes / ctx->expert_pack_bytes);
        if (n_slots < 2U) n_slots = 2U;
        if (n_slots > total_exp) n_slots = total_exp;
        ctx->expert_slots = (ExpertCacheSlot*)calloc(n_slots, sizeof(ExpertCacheSlot));
        if (ctx->expert_slots) {
            uint32_t allocated = 0;
            for (uint32_t s = 0; s < n_slots; ++s) {
                uint8_t* buf = (uint8_t*)alloc_aligned_psram(ctx->expert_pack_bytes, &ctx->psram_bytes);
                if (!buf) break;
                ctx->expert_slots[s].data = buf;
                allocated++;
            }
            ctx->n_expert_slots = allocated;
        }
    }

    /* 5. Allocate INT8/INT4 KV cache + Precomputed RoPE + Lifetime-Aliased Buffers in PSRAM */
    const uint32_t ffn_h_alloc = (ctx->is_moe && ctx->moe_hdr.expert_hidden_dim > hidden_dim)
                                     ? ctx->moe_hdr.expert_hidden_dim
                                     : hidden_dim;
    const uint32_t max_in = (ffn_h_alloc > dim) ? ffn_h_alloc : dim;
    const size_t row_f    = tllm_quant_row_bytes(ffn_h_alloc, qt);
    size_t max_row_bytes  = (row_f > row_d) ? row_f : row_d;
    if (row_d_emb > max_row_bytes) max_row_bytes = row_d_emb;
    const size_t kv_slots = (size_t)ctx->total_kv_layers * ctx->hdr.max_seq_len;
    const size_t rope_elems = (size_t)ctx->hdr.max_seq_len * (ctx->head_dim / 2U);

    ctx->rope_cos = (float*)alloc_aligned_psram(rope_elems * sizeof(float), &ctx->psram_bytes);
    ctx->rope_sin = (float*)alloc_aligned_psram(rope_elems * sizeof(float), &ctx->psram_bytes);
    if (ctx->rope_cos && ctx->rope_sin) {
        tiny_llm_rope_precompute(ctx->rope_cos, ctx->rope_sin,
                                 (int)ctx->hdr.max_seq_len, (int)ctx->head_dim, ctx->hdr.rope_theta);
    }

    if (ctx->use_int4_kv) {
        const size_t kv_i4_stride = (size_t)(ctx->kv_dim / 2U);
        ctx->k_cache_i4 = (uint8_t*)alloc_aligned_psram(kv_slots * kv_i4_stride, &ctx->psram_bytes);
        ctx->v_cache_i4 = (uint8_t*)alloc_aligned_psram(kv_slots * kv_i4_stride, &ctx->psram_bytes);
    } else {
        ctx->k_cache    = (int8_t*)alloc_aligned_psram(kv_slots * ctx->kv_dim, &ctx->psram_bytes);
        ctx->v_cache    = (int8_t*)alloc_aligned_psram(kv_slots * ctx->kv_dim, &ctx->psram_bytes);
    }
    ctx->k_scales   = (float*)alloc_aligned_psram(kv_slots * sizeof(float), &ctx->psram_bytes);
    ctx->v_scales   = (float*)alloc_aligned_psram(kv_slots * sizeof(float), &ctx->psram_bytes);

    if (ctx->is_v3 && ctx->use_mflash_pool && ctx->max_kv_blocks > 0U) {
        const size_t nb = (size_t)ctx->total_kv_layers * ctx->max_kv_blocks;
        ctx->k_block_sum    = (float*)alloc_aligned_psram(nb * ctx->kv_dim * sizeof(float), &ctx->psram_bytes);
        ctx->k_block_dirty  = (uint8_t*)alloc_aligned_psram(nb, &ctx->psram_bytes);
        ctx->kv_block_sel   = (uint8_t*)alloc_aligned_psram(ctx->max_kv_blocks, &ctx->psram_bytes);
        ctx->kv_block_score = (float*)alloc_aligned_psram((size_t)ctx->max_kv_blocks * sizeof(float), &ctx->psram_bytes);
    }

    if (ctx->has_think_loop) {
        ctx->think_entry_buf = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
        if (!ctx->think_entry_buf) {
            tiny_llm_free(ctx);
            return false;
        }
        if (ctx->has_mor_router) {
            ctx->think_prev_buf = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
            if (!ctx->think_prev_buf) {
                tiny_llm_free(ctx);
                return false;
            }
        }
    }

    ctx->x_buf      = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
    ctx->x_norm     = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
    ctx->h1_buf     = (float*)alloc_aligned_psram((size_t)ctx->max_batch * ffn_h_alloc * sizeof(float), &ctx->psram_bytes);
    ctx->h3_buf     = (float*)alloc_aligned_psram((size_t)ctx->max_batch * ffn_h_alloc * sizeof(float), &ctx->psram_bytes);

    if (ctx->is_moe) {
        const uint32_t eh = ctx->moe_hdr.expert_hidden_dim;
        ctx->moe_acc     = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
        ctx->moe_out_tmp = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
        ctx->moe_x_q8    = (int8_t*)alloc_aligned_psram((size_t)ctx->max_batch * eh, &ctx->psram_bytes);
        ctx->moe_x_sc    = (float*)alloc_aligned_psram((size_t)ctx->max_batch * (eh / TLLM_GROUP_SIZE) * sizeof(float), &ctx->psram_bytes);
        if (!ctx->moe_acc || !ctx->moe_out_tmp || !ctx->moe_x_q8 || !ctx->moe_x_sc) {
            tiny_llm_free(ctx);
            return false;
        }
    }

    /* MCUBERT / te-comp / MambaLite-Micro lifetime-aware buffer aliasing:
     * q_buf, k_tmp, v_tmp lifetimes are strictly disjoint from FFN h1_buf & h3_buf! */
    if (ffn_h_alloc >= dim && ffn_h_alloc >= 2U * ctx->kv_dim) {
        ctx->q_buf = ctx->h1_buf;
        ctx->k_tmp = ctx->h3_buf;
        ctx->v_tmp = ctx->h3_buf + (size_t)ctx->max_batch * ctx->kv_dim;
        ctx->buffers_aliased = true;
    } else {
        ctx->q_buf = (float*)alloc_aligned_psram((size_t)ctx->max_batch * dim * sizeof(float), &ctx->psram_bytes);
        ctx->k_tmp = (float*)alloc_aligned_psram((size_t)ctx->max_batch * ctx->kv_dim * sizeof(float), &ctx->psram_bytes);
        ctx->v_tmp = (float*)alloc_aligned_psram((size_t)ctx->max_batch * ctx->kv_dim * sizeof(float), &ctx->psram_bytes);
        ctx->buffers_aliased = false;
    }

    ctx->x_q8       = (int8_t*)alloc_aligned_psram((size_t)ctx->max_batch * max_in, &ctx->psram_bytes);
    ctx->x_scales   = (float*)alloc_aligned_psram((size_t)ctx->max_batch * (max_in / TLLM_GROUP_SIZE) * sizeof(float), &ctx->psram_bytes);
    ctx->att_scores = (float*)alloc_aligned_psram((size_t)ctx->hdr.max_seq_len * sizeof(float), &ctx->psram_bytes);
    ctx->logits     = (float*)alloc_aligned_psram((size_t)ctx->hdr.vocab_size * sizeof(float), &ctx->psram_bytes);
    ctx->tile_buf   = (uint8_t*)alloc_aligned_psram((size_t)ctx->tile_rows * max_row_bytes, &ctx->psram_bytes);

    if (ctx->zo_enabled) {
        ctx->zo_A     = (float*)alloc_aligned_psram((size_t)dim * TINY_LLM_ZO_RANK * sizeof(float), &ctx->psram_bytes);
        ctx->zo_B     = (float*)alloc_aligned_psram((size_t)TINY_LLM_ZO_RANK * dim * sizeof(float), &ctx->psram_bytes);
        ctx->zo_h_tmp = (float*)alloc_aligned_psram((size_t)TINY_LLM_ZO_RANK * sizeof(float), &ctx->psram_bytes);
        ctx->zo_x_tmp = (float*)alloc_aligned_psram((size_t)dim * sizeof(float), &ctx->psram_bytes);
        if (ctx->zo_A) {
            /* Deterministic small orthogonal-like seed for A; B stays 0 -> identity at init */
            for (size_t i = 0; i < (size_t)dim * TINY_LLM_ZO_RANK; ++i) {
                const float u = (float)(xorshift32(&ctx->zo_rng) & 0xFFFFU) / 32768.0f - 1.0f;
                ctx->zo_A[i] = u * 0.04f;
            }
        }
    }

    /* Hot row-unpack buffers in fast Internal SRAM (~1.2 KB) */
    ctx->w_s8_sram  = (int8_t*)alloc_aligned_sram(max_in);
    ctx->w_sc_sram  = (float*)alloc_aligned_sram((max_in / TLLM_GROUP_SIZE) * sizeof(float));
    ctx->dot_sram   = (int32_t*)alloc_aligned_sram((max_in / TLLM_GROUP_SIZE) * sizeof(int32_t));

    const bool kv_ok = ctx->use_int4_kv ? (ctx->k_cache_i4 && ctx->v_cache_i4)
                                        : (ctx->k_cache && ctx->v_cache);
    if (!kv_ok || !ctx->k_scales || !ctx->v_scales || !ctx->rope_cos || !ctx->rope_sin ||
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

size_t tiny_llm_build_persona_rag_prompt(const char* persona_prefix,
                                         const char* const* facts,
                                         size_t n_facts,
                                         const char* question,
                                         char* out_buf,
                                         size_t out_cap) {
    if (!out_buf || out_cap == 0 || !question) return 0;
    size_t pos = 0;
    if (persona_prefix && persona_prefix[0] != '\0') {
        int n = snprintf(out_buf, out_cap, "%s\n", persona_prefix);
        if (n < 0 || (size_t)n >= out_cap) return 0;
        pos = (size_t)n;
    }
    const size_t rag_len = tiny_llm_build_rag_prompt(facts, n_facts, question, out_buf + pos, out_cap - pos);
    if (rag_len == 0) return 0;
    return pos + rag_len;
}

static bool tiny_llm_prefill_range(TinyLlmHandle* h,
                                   const int32_t* tokens,
                                   size_t n_tokens,
                                   uint32_t start_pos,
                                   bool batched,
                                   float* out_logits) {
    if (!h || !tokens || n_tokens == 0 || start_pos + n_tokens > h->hdr.max_seq_len) return false;

    if (!batched) {
        for (size_t i = 0; i < n_tokens; ++i) {
            const bool is_last = (i + 1 == n_tokens);
            if (!forward_batch(h, &tokens[i], 1, start_pos + (uint32_t)i, is_last)) return false;
        }
    } else {
        size_t pos = 0;
        while (pos < n_tokens) {
            size_t chunk = n_tokens - pos;
            if (chunk > h->max_batch) chunk = h->max_batch;
            const bool is_last = (pos + chunk == n_tokens);
            if (!forward_batch(h, &tokens[pos], (uint32_t)chunk, start_pos + (uint32_t)pos, is_last)) {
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

size_t tiny_llm_pin_system_prompt(TinyLlmHandle* h,
                                  const char* system_prompt,
                                  uint32_t think_loops_override) {
    if (!h || !system_prompt || system_prompt[0] == '\0') return 0;
    if (h->has_think_loop) {
        uint32_t req = (think_loops_override > 0U) ? think_loops_override : h->think_loops;
        if (req < 1U) req = 1U;
        if (req > h->max_think_loops_alloc) req = h->max_think_loops_alloc;
        h->active_think_loops = req;
    } else {
        h->active_think_loops = 1U;
    }

    size_t max_pin = 64U;
    const size_t seq_cap = (size_t)(h->hdr.max_seq_len / 4U);
    if (seq_cap < max_pin) max_pin = seq_cap;
    if (max_pin == 0U) return 0;

    int32_t tmp_ids[64];
    const size_t n = tiny_llm_encode(h, system_prompt, tmp_ids, max_pin, true);
    if (n == 0U) return 0;

    h->pinned_len = 0U;
    if (!tiny_llm_prefill_range(h, tmp_ids, n, 0U, true, NULL)) {
        return 0;
    }
    memcpy(h->pinned_ids, tmp_ids, n * sizeof(int32_t));
    h->pinned_len = (uint32_t)n;
    h->pinned_think_loops = h->active_think_loops;
    return n;
}

void tiny_llm_clear_pinned_prompt(TinyLlmHandle* h) {
    if (!h) return;
    h->pinned_len = 0U;
    h->pinned_think_loops = 0U;
}

uint32_t tiny_llm_pinned_tokens(const TinyLlmHandle* h) {
    return h ? h->pinned_len : 0U;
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
    /* Explicit prefill from position 0 overwrites any previously pinned KV prefix. */
    h->pinned_len = 0U;
    return tiny_llm_prefill_range(h, tokens, n_tokens, 0U, batched, out_logits);
}

/* Nougat (arXiv:2308.13418v1, Sec. 5.4) logit-margin variance + n-gram loop guard */
static float compute_logit_margin(const float* logits, uint32_t vocab_size) {
    float top1 = -1e30f, top2 = -1e30f;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v > top1) { top2 = top1; top1 = v; }
        else if (v > top2) { top2 = v; }
    }
    return top1 - top2;
}

static bool nougat_check_repetition(const float* margins,
                                    uint32_t n_margins,
                                    const int32_t* recent_ids,
                                    size_t n_recent) {
    if (n_recent < 12U) return false;
    /* Exact 3x repeating 3-gram or 2x repeating 4-gram check */
    bool tri_rep = true;
    for (size_t i = 0; i < 3U; ++i) {
        if (recent_ids[n_recent - 1U - i] != recent_ids[n_recent - 4U - i] ||
            recent_ids[n_recent - 1U - i] != recent_ids[n_recent - 7U - i]) {
            tri_rep = false;
            break;
        }
    }
    if (tri_rep) return true;

    if (n_margins >= TINY_LLM_NOUGAT_WIN && n_recent >= 8U) {
        float mean = 0.0f;
        for (uint32_t i = 0; i < TINY_LLM_NOUGAT_WIN; ++i) mean += margins[i];
        mean /= (float)TINY_LLM_NOUGAT_WIN;
        float var = 0.0f;
        for (uint32_t i = 0; i < TINY_LLM_NOUGAT_WIN; ++i) {
            const float d = margins[i] - mean;
            var += d * d;
        }
        var /= (float)TINY_LLM_NOUGAT_WIN;
        if (var < 1e-4f) {
            bool quad_rep = true;
            for (size_t i = 0; i < 4U; ++i) {
                if (recent_ids[n_recent - 1U - i] != recent_ids[n_recent - 5U - i]) {
                    quad_rep = false;
                    break;
                }
            }
            if (quad_rep) return true;
        }
    }
    return false;
}

/* LEVER (arXiv:2605.16786v1): single-step early-exit draft returning greedy token + top-1 prob */
static bool forward_early_exit_step(TinyLlmHandle* h,
                                    int32_t token,
                                    uint32_t pos,
                                    const int32_t* recent_ids,
                                    size_t n_recent,
                                    float rep_pen,
                                    int32_t* out_tok,
                                    float* out_conf) {
    if (!h->rms_early_exit || h->early_exit_layer == 0U) return false;
    if (!forward_layers_range(h, &token, 1U, pos, 0U, h->early_exit_layer)) return false;
    if (!project_lm_head(h, h->x_buf, h->rms_early_exit, false)) return false;

    apply_repetition_penalty(h->logits, h->hdr.vocab_size, recent_ids, n_recent, rep_pen);
    int32_t best_id = 0;
    float best_v = h->logits[0];
    for (uint32_t i = 1; i < h->hdr.vocab_size; ++i) {
        if (h->logits[i] > best_v) {
            best_v = h->logits[i];
            best_id = (int32_t)i;
        }
    }
    float sum_e = 0.0f;
    for (uint32_t i = 0; i < h->hdr.vocab_size; ++i) {
        sum_e += tiny_llm_fast_expf(h->logits[i] - best_v);
    }
    *out_tok  = best_id;
    *out_conf = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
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
    if (h->has_think_loop) {
        uint32_t req = (params.think_loops_override > 0U) ? params.think_loops_override : h->think_loops;
        if (req < 1U) req = 1U;
        if (req > h->max_think_loops_alloc) req = h->max_think_loops_alloc;
        h->active_think_loops = req;
    } else {
        h->active_think_loops = 1U;
    }
    const uint32_t max_seq = h->hdr.max_seq_len;
    int32_t* prompt_ids = (int32_t*)malloc((size_t)max_seq * sizeof(int32_t));
    if (!prompt_ids) return false;

    const size_t n_prompt = tiny_llm_encode(h, prompt, prompt_ids, max_seq - 1U, true);
    if (n_prompt == 0) {
        free(prompt_ids);
        return false;
    }

    h->expert_cache_hits = 0U;
    h->expert_cache_misses = 0U;
    const double t0 = now_ms();
    /* PersonaPlex pinned KV prefix reuse: always leave >= 1 token to emit fresh logits */
    uint32_t reuse_len = 0U;
    if (h->pinned_len > 0U && h->pinned_think_loops == h->active_think_loops && n_prompt > 1U) {
        while (reuse_len < h->pinned_len &&
               reuse_len + 1U < n_prompt &&
               prompt_ids[reuse_len] == h->pinned_ids[reuse_len]) {
            ++reuse_len;
        }
    }
    bool ok_prefill = false;
    if (reuse_len > 0U) {
        ok_prefill = tiny_llm_prefill_range(h, prompt_ids + reuse_len, n_prompt - reuse_len,
                                            reuse_len, params.use_batched_prefill, NULL);
    } else {
        h->pinned_len = 0U;
        ok_prefill = tiny_llm_prefill_range(h, prompt_ids, n_prompt,
                                            0U, params.use_batched_prefill, NULL);
    }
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
    float   margins[TINY_LLM_NOUGAT_WIN];
    uint32_t n_margins = 0;
    uint32_t margin_head = 0;
    uint32_t lever_drafted = 0;
    uint32_t lever_accepted = 0;
    bool rep_triggered = false;
    bool in_think = false;
    uint32_t think_tok_count = 0;

    margins[margin_head] = compute_logit_margin(h->logits, h->hdr.vocab_size);
    margin_head = (margin_head + 1U) % TINY_LLM_NOUGAT_WIN;
    if (n_margins < TINY_LLM_NOUGAT_WIN) ++n_margins;

    int32_t next_id = sample_logits(h->logits, h->hdr.vocab_size,
                                    params.temperature, params.top_k, params.top_p,
                                    params.repetition_penalty, recent_ids, n_recent, &rng_state);
    const double t_first_tok = now_ms();

    const bool use_lever = h->enable_lever_spec && h->rms_early_exit != NULL &&
                           h->early_exit_layer > 0U && params.temperature <= 1e-5f &&
                           params.lever_draft_steps >= 2U;

    while (generated < params.max_new_tokens && pos < max_seq) {
        if (next_id == eos_id || next_id < 0) {
            break;
        }
        ++generated;
        if (n_recent < 96U) recent_ids[n_recent++] = next_id;
        else {
            memmove(recent_ids, recent_ids + 1, 95U * sizeof(int32_t));
            recent_ids[95] = next_id;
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
        /* Qwen3/Gemini thinking budget tracking over <think>...</think> spans */
        if (out_text && out_pos >= 7U) {
            if (!in_think && strstr(out_text, "<think>") != NULL && strstr(out_text, "</think>") == NULL) {
                in_think = true;
            } else if (in_think && strstr(out_text, "</think>") != NULL) {
                in_think = false;
            }
        }
        if (in_think) {
            ++think_tok_count;
            if (params.max_think_tokens > 0U && think_tok_count >= params.max_think_tokens &&
                out_text && out_cap > 0 && out_pos + 11U < out_cap) {
                const char* close_tag = "\n</think>\n";
                memcpy(out_text + out_pos, close_tag, 10U);
                out_pos += 10U;
                out_text[out_pos] = '\0';
                in_think = false;
                if (on_token) on_token(close_tag, -1, user_ctx);
            }
        }
        if (params.enable_nougat_rep_guard &&
            nougat_check_repetition(margins, n_margins, recent_ids, n_recent)) {
            rep_triggered = true;
            break;
        }
        if (generated >= params.max_new_tokens || pos + 1U >= max_seq) {
            break;
        }

        if (use_lever) {
            /* LEVER Self-Speculative Early-Exit Verification Cycle (lossless greedy!) */
            uint32_t max_k = params.lever_draft_steps;
            if (max_k > 8U) max_k = 8U;
            if (max_k > h->max_batch) max_k = h->max_batch;
            if (max_k > max_seq - pos) max_k = max_seq - pos;
            if (max_k > params.max_new_tokens - generated + 1U) {
                max_k = params.max_new_tokens - generated + 1U;
            }

            int32_t draft[8];
            draft[0] = next_id;
            uint32_t draft_len = 1U;
            int32_t tmp_recent[96];
            size_t tmp_n = n_recent;
            memcpy(tmp_recent, recent_ids, tmp_n * sizeof(int32_t));

            for (uint32_t d = 1U; d < max_k; ++d) {
                int32_t pred = eos_id;
                float conf = 0.0f;
                if (!forward_early_exit_step(h, draft[d - 1U], pos + d - 1U,
                                             tmp_recent, tmp_n, params.repetition_penalty,
                                             &pred, &conf)) {
                    break;
                }
                if (pred == eos_id || conf < 0.45f) break;
                draft[d] = pred;
                ++draft_len;
                if (tmp_n < 96U) tmp_recent[tmp_n++] = pred;
            }

            /* Batched full-model verification (SSD-LLaMA row-groups experts across draft_len) */
            if (!forward_layers_range(h, draft, draft_len, pos, 0U, h->hdr.n_layers)) {
                break;
            }

            /* Copy verified hidden states before LM-head overwrites x_norm/scratch */
            const uint32_t dim = h->hdr.dim;
            bool stop_all = false;
            for (uint32_t j = 0U; j < draft_len; ++j) {
                if (!project_lm_head(h, h->x_buf + (size_t)j * dim, h->rms_final, true)) {
                    stop_all = true;
                    break;
                }
                margins[margin_head] = compute_logit_margin(h->logits, h->hdr.vocab_size);
                margin_head = (margin_head + 1U) % TINY_LLM_NOUGAT_WIN;
                if (n_margins < TINY_LLM_NOUGAT_WIN) ++n_margins;

                const int32_t target_tok = sample_logits(
                    h->logits, h->hdr.vocab_size, 0.0f, 1U, 1.0f,
                    params.repetition_penalty, recent_ids, n_recent, &rng_state);
                ++pos;
                next_id = target_tok;

                if (j + 1U < draft_len) {
                    ++lever_drafted;
                    if (target_tok == draft[j + 1U] && generated < params.max_new_tokens) {
                        ++lever_accepted;
                        if (target_tok == eos_id || target_tok < 0) { stop_all = true; break; }
                        ++generated;
                        if (n_recent < 96U) recent_ids[n_recent++] = target_tok;
                        else {
                            memmove(recent_ids, recent_ids + 1, 95U * sizeof(int32_t));
                            recent_ids[95] = target_tok;
                        }
                        const char* p2 = tiny_llm_decode_token(h, target_tok);
                        if (out_text && out_cap > 0 && p2[0] != '\0') {
                            const size_t plen = strlen(p2);
                            if (out_pos + plen < out_cap) {
                                memcpy(out_text + out_pos, p2, plen);
                                out_pos += plen;
                                out_text[out_pos] = '\0';
                            }
                        }
                        if (on_token && !on_token(p2, target_tok, user_ctx)) { stop_all = true; break; }
                        if (params.enable_nougat_rep_guard &&
                            nougat_check_repetition(margins, n_margins, recent_ids, n_recent)) {
                            rep_triggered = true;
                            stop_all = true;
                            break;
                        }
                        continue;
                    }
                    /* Mismatch: stop immediately, skipping unused LM-head projections! */
                    break;
                }
            }
            if (stop_all) break;
        } else {
            if (!forward_batch(h, &next_id, 1, pos, true)) {
                break;
            }
            ++pos;
            margins[margin_head] = compute_logit_margin(h->logits, h->hdr.vocab_size);
            margin_head = (margin_head + 1U) % TINY_LLM_NOUGAT_WIN;
            if (n_margins < TINY_LLM_NOUGAT_WIN) ++n_margins;
            next_id = sample_logits(h->logits, h->hdr.vocab_size,
                                    params.temperature, params.top_k, params.top_p,
                                    params.repetition_penalty, recent_ids, n_recent, &rng_state);
        }
    }

    const double t_end = now_ms();

    if (out_stats) {
        out_stats->prompt_tokens         = (uint32_t)n_prompt;
        out_stats->generated_tokens      = generated;
        out_stats->prefill_ms            = (float)(t_prefill_end - t0);
        out_stats->ttft_ms               = (float)(t_first_tok - t0);
        out_stats->decode_ms             = (float)(t_end - t_first_tok);
        out_stats->decode_tok_per_sec    = (generated > 1U && (t_end - t_first_tok) > 0.01)
                                               ? (float)(generated - 1U) / (float)((t_end - t_first_tok) * 0.001)
                                               : 0.0f;
        out_stats->psram_used_bytes      = h->psram_bytes;
        out_stats->model_size_bytes      = h->model_size_bytes;
#if defined(TINY_LLM_USE_ESP32S3_PIE) && TINY_LLM_USE_ESP32S3_PIE
        out_stats->using_pie_simd        = true;
#else
        out_stats->using_pie_simd        = false;
#endif
        out_stats->weights_in_psram      = h->weights_in_psram;
        out_stats->using_int4_kv         = h->use_int4_kv;
        out_stats->using_xip_preload     = h->using_xip_preload;
        out_stats->zo_steps              = h->zo_steps;
        out_stats->n_experts             = h->is_moe ? h->moe_hdr.n_experts : 0U;
        out_stats->n_experts_active      = h->is_moe ? h->moe_hdr.n_experts_active : 0U;
        out_stats->expert_cache_hits     = h->expert_cache_hits;
        out_stats->expert_cache_misses   = h->expert_cache_misses;
        out_stats->lever_drafted_tokens  = lever_drafted;
        out_stats->lever_accepted_tokens = lever_accepted;
        out_stats->nougat_rep_triggered  = rep_triggered;
        out_stats->effective_layers      = h->has_think_loop
                                               ? (h->hdr.n_layers + (h->active_think_loops - 1U) * (h->think_end - h->think_start))
                                               : h->hdr.n_layers;
        out_stats->think_tokens          = think_tok_count;
        out_stats->pinned_prefix_tokens  = reuse_len;
    }

    return true;
}

/* ---------- Poor Man's Training (arXiv:3745772): Backprop-Free 2-Point ZO-SGD ---------- */

static float eval_zo_nll_from_hidden(TinyLlmHandle* h,
                                     const float* base_hidden,
                                     int32_t target_tok) {
    const uint32_t dim = h->hdr.dim;
    memcpy(h->zo_x_tmp, base_hidden, (size_t)dim * sizeof(float));
    apply_zo_adapter_inplace(h, h->zo_x_tmp);
    tiny_llm_rmsnorm(h->x_norm, h->zo_x_tmp, h->rms_final, (int)dim, h->hdr.rms_eps);
    quantize_act_row(h, h->x_norm, h->x_q8, h->x_scales, (int)dim);
    if (!matmul_stream_batch(h, h->lm_head_off, h->hdr.vocab_size, dim, 1,
                             h->x_q8, h->x_scales, h->logits)) {
        return 10.0f;
    }
    tiny_llm_softmax(h->logits, (int)h->hdr.vocab_size);
    const float p = (target_tok >= 0 && (uint32_t)target_tok < h->hdr.vocab_size)
                        ? h->logits[target_tok]
                        : 1e-7f;
    return -logf(p > 1e-7f ? p : 1e-7f);
}

bool tiny_llm_zo_adapt_step(TinyLlmHandle* h,
                            const char* prompt,
                            const char* target_text,
                            float lr,
                            float eps,
                            float* out_loss_delta) {
    if (!h || !h->zo_enabled || !h->zo_A || !h->zo_B || !prompt || !target_text) return false;
    if (eps <= 1e-6f) eps = 1e-2f;
    if (lr <= 0.0f)   lr  = 5e-3f;

    int32_t prompt_ids[256];
    int32_t target_ids[16];
    const size_t n_prompt = tiny_llm_encode(h, prompt, prompt_ids, h->hdr.max_seq_len - 1U, true);
    const size_t n_target = tiny_llm_encode(h, target_text, target_ids, 16, false);
    if (n_prompt == 0 || n_target == 0) return false;

    const int32_t target_tok = target_ids[0];
    h->zo_bypass = true;
    const bool ok = tiny_llm_prefill_logits(h, prompt_ids, n_prompt, true, NULL);
    h->zo_bypass = false;
    if (!ok) return false;

    /* Snapshot last hidden state (pre-final-norm) from last chunk */
    const uint32_t dim = h->hdr.dim;
    const size_t last_chunk = ((n_prompt - 1U) % h->max_batch);
    const float* last_h = h->x_buf + last_chunk * dim;
    float* saved_h = (float*)malloc((size_t)dim * sizeof(float));
    const size_t n_b = (size_t)TINY_LLM_ZO_RANK * dim;
    int8_t* z = (int8_t*)malloc(n_b);
    if (!saved_h || !z) {
        free(saved_h);
        free(z);
        return false;
    }
    memcpy(saved_h, last_h, (size_t)dim * sizeof(float));

    /* Deterministic Rademacher perturbation vector z in {-1, +1} on adapter B */
    for (size_t i = 0; i < n_b; ++i) {
        z[i] = (xorshift32(&h->zo_rng) & 1U) ? 1 : -1;
    }

    for (size_t i = 0; i < n_b; ++i) h->zo_B[i] += eps * (float)z[i];
    const float loss_pos = eval_zo_nll_from_hidden(h, saved_h, target_tok);

    for (size_t i = 0; i < n_b; ++i) h->zo_B[i] -= 2.0f * eps * (float)z[i];
    const float loss_neg = eval_zo_nll_from_hidden(h, saved_h, target_tok);

    /* Restore center point and apply 2-point symmetric ZO gradient estimate */
    const float g_hat = (loss_pos - loss_neg) / (2.0f * eps);
    float g_clamped = g_hat;
    if (g_clamped > 5.0f)  g_clamped = 5.0f;
    if (g_clamped < -5.0f) g_clamped = -5.0f;

    for (size_t i = 0; i < n_b; ++i) {
        h->zo_B[i] += eps * (float)z[i] - lr * g_clamped * (float)z[i];
    }
    ++h->zo_steps;
    if (out_loss_delta) *out_loss_delta = loss_pos - loss_neg;

    free(saved_h);
    free(z);
    return true;
}

uint32_t tiny_llm_zo_step_count(const TinyLlmHandle* h) {
    return h ? h->zo_steps : 0U;
}

size_t tiny_llm_zo_export(const TinyLlmHandle* h, float* out_buf, size_t max_floats) {
    if (!h || !h->zo_B || !out_buf) return 0U;
    const size_t n_b = (size_t)TINY_LLM_ZO_RANK * h->hdr.dim;
    if (max_floats < n_b) return 0U;
    memcpy(out_buf, h->zo_B, n_b * sizeof(float));
    return n_b;
}

bool tiny_llm_zo_import(TinyLlmHandle* h, const float* in_buf, size_t n_floats, float blend_alpha) {
    if (!h || !h->zo_B || !in_buf) return false;
    const size_t n_b = (size_t)TINY_LLM_ZO_RANK * h->hdr.dim;
    if (n_floats != n_b) return false;
    if (blend_alpha < 0.0f) blend_alpha = 0.0f;
    if (blend_alpha > 1.0f) blend_alpha = 1.0f;
    const float keep = 1.0f - blend_alpha;
    for (size_t i = 0; i < n_b; ++i) {
        h->zo_B[i] = keep * h->zo_B[i] + blend_alpha * in_buf[i];
    }
    return true;
}
