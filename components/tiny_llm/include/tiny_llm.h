#pragma once

#include "tiny_llm_format.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TinyLlmContext TinyLlmHandle;

typedef struct {
    const char* model_path;            /**< Host-PC / VFS file path (used if non-NULL) */
    const char* partition_label;       /**< ESP-IDF flash partition label (default: "llm_weights") */
    bool        preload_to_psram;      /**< Load entire weights into PSRAM (for TQ1_58 / 6M fallback) */
    bool        use_int4_kv;           /**< te-comp INT4 KV cache (halves KV PSRAM, enables 2x ctx) */
    bool        enable_zo_adapter;     /**< Poor Man's Training rank-4 ZO-SGD adapter (~12 KB PSRAM) */
    size_t      hot_psram_budget_bytes;/**< Oido v2 hybrid PSRAM cache for hottest weights */
    uint32_t    max_prefill_batch;     /**< Max tokens per batched GEMM prefill pass (default: 48) */
    uint32_t    tile_rows;             /**< Rows streamed per flash read burst (default: 32) */
    size_t      expert_cache_budget_bytes; /**< SSD-LLaMA global LFU+LRU PSRAM expert cache budget */
    bool        enable_lever_spec;     /**< LEVER self-speculative early-exit decoding */
    bool        enable_mflash_sparse_kv; /**< MFlashKV 4x Softmax Pool sparse KV block selection */
} TinyLlmConfig;

typedef struct {
    uint32_t max_new_tokens;        /**< Max generated answer tokens (default: 80) */
    float    temperature;           /**< 0.0f = greedy; 0.42f = warm generative grounded default */
    uint32_t top_k;                 /**< Top-k sampling cutoff when temperature > 0 (default: 32) */
    float    top_p;                 /**< Nucleus (top-p) sampling cutoff in (0, 1] (default: 0.90f) */
    float    repetition_penalty;    /**< Penalizes recently generated tokens (>1.0f, default: 1.15f) */
    uint32_t seed;                  /**< PRNG seed (0 = dynamic clock seed for fresh replies) */
    bool     use_batched_prefill;   /**< true = single-pass batched GEMM prefill (fast!) */
    uint32_t lever_draft_steps;     /**< Max LEVER draft tokens per cycle (default: 3) */
    bool     enable_nougat_rep_guard; /**< Nougat VarWin_B repetition loop guard (default: true) */
    uint32_t max_think_tokens;      /**< Qwen3/Gemini <think> budget (default: 48; 0 = off/unlimited) */
    uint32_t think_loops_override;  /**< Adaptive recurrent thinking depth (0 = model default, 1..3) */
} TinyLlmGenParams;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    float    prefill_ms;
    float    decode_ms;
    float    ttft_ms;               /**< Time-to-first-token (prefill + 1st decode step) */
    float    decode_tok_per_sec;
    size_t   psram_used_bytes;
    size_t   model_size_bytes;
    bool     using_pie_simd;
    bool     weights_in_psram;
    bool     using_int4_kv;
    bool     using_xip_preload;
    uint32_t zo_steps;
    uint32_t n_experts;
    uint32_t n_experts_active;
    uint32_t expert_cache_hits;
    uint32_t expert_cache_misses;
    uint32_t lever_drafted_tokens;
    uint32_t lever_accepted_tokens;
    bool     nougat_rep_triggered;
    uint32_t effective_layers;
    uint32_t think_tokens;
    uint32_t pinned_prefix_tokens;
} TinyLlmStats;

/**
 * Streaming token callback invoked on each newly generated token.
 * Return `false` to abort generation early.
 */
typedef bool (*TinyLlmTokenCallback)(const char* piece, int32_t token_id, void* user_ctx);

/** Populate safe defaults for TinyLlmConfig and TinyLlmGenParams. */
TinyLlmConfig tiny_llm_default_config(void);
TinyLlmGenParams tiny_llm_default_gen_params(void);

/** Initialize runtime, load header/tokenizer/RMSNorms, allocate PSRAM KV cache & scratchpads. */
bool tiny_llm_init(TinyLlmHandle** out_handle, const TinyLlmConfig* cfg);

/** Release all PSRAM/SRAM buffers and close flash/file handles. */
void tiny_llm_free(TinyLlmHandle* h);

/** Inspect loaded model header. */
const TllmHeader* tiny_llm_get_header(const TinyLlmHandle* h);

/** Total PSRAM/heap bytes allocated by this runtime instance. */
size_t tiny_llm_psram_bytes(const TinyLlmHandle* h);

/**
 * Format retrieved HDC facts + user question into the exact grounded Q&A prompt:
 *   <|facts|>\n- fact1\n- fact2\n<|q|>question\n<|a|>
 * Returns bytes written (excluding NUL), or 0 on overflow.
 */
size_t tiny_llm_build_rag_prompt(const char* const* facts,
                                 size_t n_facts,
                                 const char* question,
                                 char* out_buf,
                                 size_t out_cap);

/**
 * PersonaPlex-style role-conditioned RAG prompt builder:
 * prepends `persona_prefix` deterministically before `<|facts|>` so the pinned
 * attention-sink KV cache prefix matches on every conversational turn.
 */
size_t tiny_llm_build_persona_rag_prompt(const char* persona_prefix,
                                         const char* const* facts,
                                         size_t n_facts,
                                         const char* question,
                                         char* out_buf,
                                         size_t out_cap);

/**
 * PersonaPlex Pinned System Prompt / Attention-Sink KV Prefix Cache (0 B extra PSRAM).
 * Prefills `system_prompt` in one batched pass and pins its token IDs (up to 64 tokens)
 * so subsequent `tiny_llm_generate` calls reuse the cached K/V prefix automatically.
 */
size_t   tiny_llm_pin_system_prompt(TinyLlmHandle* h,
                                    const char* system_prompt,
                                    uint32_t think_loops_override);
void     tiny_llm_clear_pinned_prompt(TinyLlmHandle* h);
uint32_t tiny_llm_pinned_tokens(const TinyLlmHandle* h);

/** Encode UTF-8 text (including special tags <|facts|>, <|q|>, <|a|>) to token IDs. */
size_t tiny_llm_encode(const TinyLlmHandle* h,
                       const char* text,
                       int32_t* out_ids,
                       size_t max_ids,
                       bool add_bos);

/** Decode a single token ID to its UTF-8 piece ("" for special tokens). */
const char* tiny_llm_decode_token(const TinyLlmHandle* h, int32_t token_id);

/**
 * Run prompt prefill and copy final-position logits (`vocab_size` floats) into `out_logits`.
 * Useful for verifying exact numerical equivalence between batched and sequential prefill.
 */
bool tiny_llm_prefill_logits(TinyLlmHandle* h,
                             const int32_t* tokens,
                             size_t n_tokens,
                             bool batched,
                             float* out_logits);

/**
 * Full end-to-end grounded generation: encodes `prompt`, runs batched prefill,
 * streams generated answer tokens via `on_token` (optional) and writes full answer
 * into `out_text` (optional).
 */
bool tiny_llm_generate(TinyLlmHandle* h,
                       const char* prompt,
                       const TinyLlmGenParams* params,
                       TinyLlmTokenCallback on_token,
                       void* user_ctx,
                       char* out_text,
                       size_t out_cap,
                       TinyLlmStats* out_stats);

/**
 * Poor Man's Training (arXiv:3745772) Backprop-Free 2-Point ZO-SGD Rank-4 Residual Adapter.
 * Updates only the tiny ~12 KB rank-4 adapter sitting before final RMSNorm/LM-head using
 * two deterministic forward evaluations (zero backprop, zero extra activation RAM).
 */
bool     tiny_llm_zo_adapt_step(TinyLlmHandle* h,
                                const char* prompt,
                                const char* target_text,
                                float lr,
                                float eps,
                                float* out_loss_delta);
uint32_t tiny_llm_zo_step_count(const TinyLlmHandle* h);
size_t   tiny_llm_zo_export(const TinyLlmHandle* h, float* out_buf, size_t max_floats);
bool     tiny_llm_zo_import(TinyLlmHandle* h, const float* in_buf, size_t n_floats, float blend_alpha);

#ifdef __cplusplus
}
#endif
