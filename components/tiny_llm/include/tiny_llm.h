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
    const char* model_path;         /**< Host-PC / VFS file path (used if non-NULL) */
    const char* partition_label;    /**< ESP-IDF flash partition label (default: "llm_weights") */
    bool        preload_to_psram;   /**< Load entire weights into PSRAM (for 6M-8M fallback) */
    uint32_t    max_prefill_batch;  /**< Max tokens per batched GEMM prefill pass (default: 48) */
    uint32_t    tile_rows;          /**< Rows streamed per flash read burst (default: 32) */
} TinyLlmConfig;

typedef struct {
    uint32_t max_new_tokens;        /**< Max generated answer tokens (default: 80) */
    float    temperature;           /**< 0.0f = greedy; 0.42f = warm generative grounded default */
    uint32_t top_k;                 /**< Top-k sampling cutoff when temperature > 0 (default: 32) */
    float    top_p;                 /**< Nucleus (top-p) sampling cutoff in (0, 1] (default: 0.90f) */
    float    repetition_penalty;    /**< Penalizes recently generated tokens (>1.0f, default: 1.15f) */
    uint32_t seed;                  /**< PRNG seed (0 = dynamic clock seed for fresh replies) */
    bool     use_batched_prefill;   /**< true = single-pass batched GEMM prefill (fast!) */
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

#ifdef __cplusplus
}
#endif
