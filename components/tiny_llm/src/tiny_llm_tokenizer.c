#include "tiny_llm_tokenizer_priv.h"
#include "tiny_llm_format.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char* str;
    int32_t     id;
} SortedTokenEntry;

struct TinyTokenizer {
    uint32_t          vocab_size;
    uint32_t          max_token_len;
    uint32_t          special_ids[6];
    char**            vocab;          /* vocab[id] -> NUL-terminated UTF-8 piece */
    float*            scores;         /* BPE merge scores */
    char*             string_arena;   /* Single contiguous allocation for all vocab strings */
    SortedTokenEntry* sorted_vocab;   /* Lexicographically sorted for O(log V) BPE lookup */
    size_t            allocated_bytes;
};

static int cmp_sorted_token(const void* a, const void* b) {
    const SortedTokenEntry* ta = (const SortedTokenEntry*)a;
    const SortedTokenEntry* tb = (const SortedTokenEntry*)b;
    return strcmp(ta->str, tb->str);
}

static int32_t lookup_piece(const TinyTokenizer* tok, const char* piece) {
    SortedTokenEntry key;
    key.str = piece;
    key.id  = -1;
    const SortedTokenEntry* found = (const SortedTokenEntry*)bsearch(
        &key, tok->sorted_vocab, tok->vocab_size, sizeof(SortedTokenEntry), cmp_sorted_token);
    return found ? found->id : -1;
}

static uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float rd_f32(const uint8_t* p) {
    union { uint32_t u; float f; } cvt;
    cvt.u = rd_u32(p);
    return cvt.f;
}

void tiny_tokenizer_free(TinyTokenizer* tok) {
    if (!tok) return;
    free(tok->vocab);
    free(tok->scores);
    free(tok->string_arena);
    free(tok->sorted_vocab);
    free(tok);
}

TinyTokenizer* tiny_tokenizer_load(const uint8_t* blob, size_t blob_size, uint32_t vocab_size) {
    if (!blob || blob_size < 28U || vocab_size == 0U) {
        return NULL;
    }

    TinyTokenizer* tok = (TinyTokenizer*)calloc(1, sizeof(TinyTokenizer));
    if (!tok) return NULL;
    tok->vocab_size = vocab_size;
    tok->max_token_len = rd_u32(blob + 0);
    for (int i = 0; i < 6; ++i) {
        tok->special_ids[i] = rd_u32(blob + 4U + (size_t)i * 4U);
    }

    /* Pass 1: measure total string arena bytes & validate bounds */
    size_t pos = 28U;
    size_t arena_bytes = 0;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        if (pos + 6U > blob_size) {
            tiny_tokenizer_free(tok);
            return NULL;
        }
        const uint16_t len = rd_u16(blob + pos + 4U);
        pos += 6U;
        if (pos + len > blob_size) {
            tiny_tokenizer_free(tok);
            return NULL;
        }
        arena_bytes += (size_t)len + 1U;
        pos += len;
    }

    tok->vocab        = (char**)calloc(vocab_size, sizeof(char*));
    tok->scores       = (float*)calloc(vocab_size, sizeof(float));
    tok->string_arena = (char*)malloc(arena_bytes > 0 ? arena_bytes : 1);
    tok->sorted_vocab = (SortedTokenEntry*)malloc(vocab_size * sizeof(SortedTokenEntry));
    if (!tok->vocab || !tok->scores || !tok->string_arena || !tok->sorted_vocab) {
        tiny_tokenizer_free(tok);
        return NULL;
    }

    /* Pass 2: populate strings & scores */
    pos = 28U;
    char* arena_ptr = tok->string_arena;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        tok->scores[i] = rd_f32(blob + pos);
        const uint16_t len = rd_u16(blob + pos + 4U);
        pos += 6U;
        memcpy(arena_ptr, blob + pos, len);
        arena_ptr[len] = '\0';
        tok->vocab[i] = arena_ptr;
        tok->sorted_vocab[i].str = arena_ptr;
        tok->sorted_vocab[i].id  = (int32_t)i;
        arena_ptr += len + 1U;
        pos += len;
    }

    qsort(tok->sorted_vocab, vocab_size, sizeof(SortedTokenEntry), cmp_sorted_token);
    tok->allocated_bytes = sizeof(TinyTokenizer) +
                           vocab_size * (sizeof(char*) + sizeof(float) + sizeof(SortedTokenEntry)) +
                           arena_bytes;
    return tok;
}

const char* tiny_tokenizer_piece(const TinyTokenizer* tok, int32_t id) {
    if (!tok || id < 0 || (uint32_t)id >= tok->vocab_size) {
        return "";
    }
    return tok->vocab[id];
}

uint32_t tiny_tokenizer_special_id(const TinyTokenizer* tok, int spec_index) {
    if (!tok || spec_index < 0 || spec_index >= 6) {
        return 0;
    }
    return tok->special_ids[spec_index];
}

size_t tiny_tokenizer_allocated_bytes(const TinyTokenizer* tok) {
    return tok ? tok->allocated_bytes : 0;
}

size_t tiny_tokenizer_encode(const TinyTokenizer* tok,
                             const char* text,
                             int32_t* out_ids,
                             size_t max_ids,
                             bool add_bos) {
    if (!tok || !text || !out_ids || max_ids == 0) {
        return 0;
    }

    size_t n_tokens = 0;
    if (add_bos && n_tokens < max_ids) {
        out_ids[n_tokens++] = (int32_t)tok->special_ids[TLLM_SPEC_BOS];
    }

    const size_t text_len = strlen(text);
    const size_t merge_buf_cap = (size_t)tok->max_token_len * 2U + 8U;
    char* merge_buf = (char*)malloc(merge_buf_cap);
    if (!merge_buf) {
        return n_tokens;
    }

    /* Initial scan: recognize exact special tokens (<|facts|>, <|q|>, <|a|>, <|eos|>),
     * otherwise emit UTF-8 codepoint pieces. */
    size_t p = 0;
    while (p < text_len && n_tokens < max_ids) {
        bool matched_special = false;
        if (text[p] == '<' && p + 2 < text_len && text[p + 1] == '|') {
            for (int s = 0; s < 6; ++s) {
                const uint32_t sid = tok->special_ids[s];
                if (sid >= tok->vocab_size) continue;
                const char* sp = tok->vocab[sid];
                const size_t slen = strlen(sp);
                if (slen > 0 && p + slen <= text_len && memcmp(text + p, sp, slen) == 0) {
                    out_ids[n_tokens++] = (int32_t)sid;
                    p += slen;
                    matched_special = true;
                    break;
                }
            }
        }
        if (matched_special) {
            continue;
        }

        /* Extract one UTF-8 character */
        size_t char_len = 1;
        const unsigned char c0 = (unsigned char)text[p];
        if ((c0 & 0xE0U) == 0xC0U && p + 1 < text_len) char_len = 2;
        else if ((c0 & 0xF0U) == 0xE0U && p + 2 < text_len) char_len = 3;
        else if ((c0 & 0xF8U) == 0xF0U && p + 3 < text_len) char_len = 4;

        char ch_buf[8];
        memcpy(ch_buf, text + p, char_len);
        ch_buf[char_len] = '\0';
        int32_t tid = lookup_piece(tok, ch_buf);
        if (tid < 0) {
            tid = (int32_t)tok->special_ids[TLLM_SPEC_PAD];
        }
        out_ids[n_tokens++] = tid;
        p += char_len;
    }

    /* Greedy BPE pair merging: repeatedly merge highest-scoring adjacent pair
     * (never merge across special tokens). */
    while (n_tokens >= 2) {
        float best_score = -1e30f;
        int32_t best_id = -1;
        size_t best_idx = 0;

        for (size_t i = 0; i + 1 < n_tokens; ++i) {
            const int32_t id_a = out_ids[i];
            const int32_t id_b = out_ids[i + 1];
            if (id_a < 6 || id_b < 6) {
                continue;  /* Keep special tags intact */
            }
            const char* sa = tok->vocab[id_a];
            const char* sb = tok->vocab[id_b];
            const size_t la = strlen(sa);
            const size_t lb = strlen(sb);
            if (la + lb + 1U > merge_buf_cap) {
                continue;
            }
            memcpy(merge_buf, sa, la);
            memcpy(merge_buf + la, sb, lb);
            merge_buf[la + lb] = '\0';

            const int32_t merged_id = lookup_piece(tok, merge_buf);
            if (merged_id >= 0 && tok->scores[merged_id] > best_score) {
                best_score = tok->scores[merged_id];
                best_id    = merged_id;
                best_idx   = i;
            }
        }

        if (best_id < 0) {
            break;
        }
        out_ids[best_idx] = best_id;
        for (size_t j = best_idx + 1; j + 1 < n_tokens; ++j) {
            out_ids[j] = out_ids[j + 1];
        }
        --n_tokens;
    }

    free(merge_buf);
    return n_tokens;
}
