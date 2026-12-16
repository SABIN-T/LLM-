#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct TinyTokenizer TinyTokenizer;

TinyTokenizer* tiny_tokenizer_load(const uint8_t* blob, size_t blob_size, uint32_t vocab_size);
void tiny_tokenizer_free(TinyTokenizer* tok);
const char* tiny_tokenizer_piece(const TinyTokenizer* tok, int32_t id);
uint32_t tiny_tokenizer_special_id(const TinyTokenizer* tok, int spec_index);
size_t tiny_tokenizer_allocated_bytes(const TinyTokenizer* tok);
size_t tiny_tokenizer_encode(const TinyTokenizer* tok,
                             const char* text,
                             int32_t* out_ids,
                             size_t max_ids,
                             bool add_bos);
