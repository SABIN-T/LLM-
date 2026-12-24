# Research-Driven AI Agent Upgrades (24-Paper Suite + Marker/Nougat/Xerj Data Extractor)

This document maps all **24 research papers** plus the **Marker v2.2.1 / Nougat / Xerj** document-extraction benchmark directly to concrete C/C++/Xtensa-PIE/PyTorch/JavaScript upgrades implemented in this repository for the **ESP32-S3 N16R8** (240 MHz dual-core Xtensa LX7 + PIE 128-bit SIMD, 512 KB internal SRAM, 8 MB Octal PSRAM, 16 MB Flash).

---

## 1. Complete 24-Paper Engineering Map

| # | Paper (File) | Key Technique Adopted | Implemented In |
|---|---|---|---|
| 1 | `2106.05268v2` — Kleyko et al. (*Proc. IEEE 2022*) | 2,048-bit BSC binding/bundling/permutation, rematerialized item memory | `components/hdc_memory/src/hdc_cognitive.cpp`, `hdc_encoder.cpp` |
| 2 | `2111.06077v2` — Kleyko et al. (*ACM CSUR Pt I*) | Structured role-filler triples (`subj XOR rho^1(rel) XOR rho^2(obj)`) | `components/hdc_memory/include/hdc_cognitive.hpp` (`VsaKnowledgeGraph`) |
| 3 | `3558000` — Kleyko et al. (*ACM CSUR Pt II*) | Multi-hop reasoning chains, analogies (`B XOR A XOR C`), Episodic Context HV, 4 KB Bloom OOK gate | `components/hdc_memory/src/hdc_cognitive.cpp`, `web/index.html` |
| 4 | `2510.13998v1` — Wu et al. (*BitNet Distillation / BitDistill*) | `SubLN` variance stabilization, 1.58-bit ternary (`TQ1_58`), 3-stage KD (Logits KL + MiniLM Q/K/V Attention Relational Distillation) | `tools/llm_train/model.py`, `tools/llm_train/bitdistill.py`, `quantize_export.py`, `tiny_llm_runtime.c` |
| 5 | `2305.07759v2` — Eldan & Li (*TinyStories*) | Stage-1 fluent English pretraining & child-safe small-LM corpus design | `tools/llm_train/pretrain_english.py`, `tools/llm_train/model.py` (`11m_bitnet`, `14m_bitnet`) |
| 6 | `2610.38739v1` — Boumedine (*Kroko / Cactus Quants*) | Orthonormal 32-point FWHT rotation + group-norm clipping search (`Q4_H`), contextual biasing vocabulary for ASR | `tools/llm_train/quantize_export.py`, `tiny_llm_simd_ref.c`, `voice_asr.c` |
| 7 | `2610.13447v2` — Varela Sánchez & Martín-Coello (*Oído v2 on ESP32-S3*) | Flash XIP `esp_partition_mmap` + ROM `Cache_Start_DCache_Preload`, Hybrid Hot-Weight PSRAM Cache, deterministic LUT `fast_expf`, dual-row x-stationary PIE SIMD, slow AGC + 9/4.8 dB hysteresis VAD, blank-frame shortcut | `tiny_llm_runtime.c`, `tiny_llm_simd_esp32s3.S`, `tiny_llm_simd_ref.c`, `voice_frontend.c`, `voice_asr.c` |
| 8 | `2611.03392v1` — Bonazzi et al. (*TinyML Hits the Memory Wall*) | Memory-traffic-aware placement: hot weights in Octal PSRAM (89 MB/s vs 32 MB/s Flash), `TQ1_58` fits 100% in PSRAM | `tiny_llm_runtime.c`, `tiny_llm_format.h` |
| 9 | `2410.17957v1` — Yang et al. (*MCUBERT*) | Lifetime-aware tensor buffer aliasing (`q_buf/k_tmp/v_tmp` aliased onto FFN `h1_buf/h3_buf`) | `components/tiny_llm/src/tiny_llm_runtime.c` |
| 10 | `2502.10001v3` — Bravin et al. (*EmbBERT*) | Compact embedding budget & 8-bit/4-bit transformer memory co-design | `components/tiny_llm/include/tiny_llm_format.h` |
| 11 | `2611.03710v1` — Ngo (*te-comp*) | INT4 KV cache mode (halves KV PSRAM, enables 2x context), per-layer RMSE/SQNR/max-error compile-time export report | `tiny_llm_simd_ref.c`, `tiny_llm_runtime.c`, `tools/llm_train/quantize_export.py` |
| 12 | `2509.05488v1` — Xu et al. (*MambaLite-Micro on ESP32-S3*) | Pure-C runtime-free fused selective SSM (`O(DN)` on-the-fly discretization, zero 4D tensor allocation, 83% peak RAM reduction) | `components/voice_io/include/voice_mamba.h`, `src/voice_mamba.c`, `tools/voice_train/train_export_mamba_kws.py` |
| 13 | `2206.15472v1` — Lin et al. (*MIT On-Device Training <256KB*) | Quantization-Aware Scaling (QAS) for stable low-bit on-device gradient steps | `components/on_device_learning/src/on_device_learner.cpp` |
| 14 | `2407.10734v2` — Deutel et al. (*FQT on Cortex-M*) | Fully quantized INT8 updates, minibatch gradient accumulation, per-channel standardization, dynamic error-magnitude sparse pruning (`|err| < 0.08`) | `components/on_device_learning/src/on_device_learner.cpp` |
| 15 | `2504.09405v1` — Hu et al. (*Tin-Tin*) | Dynamic per-class power-of-2 integer exponent rescaling (prevents INT8 overflow/underflow during lifelong learning) | `components/on_device_learning/src/on_device_learner.cpp` |
| 16 | `3745772` — *Poor Man's Training (ZO-SGD)* | Backprop-free 2-point Rademacher ZO-SGD rank-4 TinyLLM residual adapter (`~12 KB` PSRAM, zero extra activation memory) | `components/tiny_llm/src/tiny_llm_runtime.c` (`tiny_llm_zo_*`) |
| 17 | `kwon24c` — Kwon et al. (*TinyTrain*) | Few-shot ProtoNet centroids updated online per specialist agent class | `components/on_device_learning/src/on_device_learner.cpp` |
| 18 | `3462203.3475896` — Monfort et al. (*GoodIT'21 FedAvg*) | Privacy-preserving classroom `FedAvg` INT8 weight export/merge (zero raw text or PII shared) | `on_device_learner.cpp`, `components/web_ui/src/web_ui.cpp`, `web/index.html` |
| 19 | `2612.09588v1` — MiniMax (*MFlashKV*) | 4x learned Softmax Pool KV block summary indexer, sink + local + top-k sparse KV attention over `ctx=512`, global pool management | `tools/llm_train/model.py`, `quantize_export.py`, `tiny_llm_runtime.c` |
| 20 | `2611.04144v1` — SK hynix (*HyPAIC*) | Heterogeneous Flash-for-experts + PSRAM-for-attention/KV placement, Latency Hiding Buffer dynamic expert prefetch hints | `tiny_llm_runtime.c`, `quantize_export.py` |
| 21 | `2609.18110v1` — HKUST / WiCi AI (*SSD-LLaMA*) | Contiguous **Expert-Pack** (`w1+w3+w2` back-to-back per `(layer, expert)`), global LFU+LRU expert cache with aging, prefill row-grouping by expert | `tiny_llm_format.h` (`TLLM_VERSION_3`), `tiny_llm_runtime.c`, `quantize_export.py` |
| 22 | `2312.11514v3` — Apple (*LLM in a flash*) | Selective persistence (pin embeddings + attention in Octal PSRAM; stream sparse MoE experts from Flash), row-column bundling | `tiny_llm_runtime.c`, `quantize_export.py` |
| 23 | `2605.16786v1` — Tsinghua et al. (*LEVER*) | Intermediate early-exit self-speculative decoding (`L/2` draft head, gain-cost confidence stop, batched verify, on-demand LM-head along accepted path) | `tools/llm_train/model.py`, `tiny_llm_runtime.c`, `tools/host_tests/test_llm_host.cpp` |
| 24 | `2308.13418v1` — Meta AI (*Nougat*) + *Marker v2.2.1 / Xerj* | 10% answer-span anti-repetition token perturbation, `VarWin_12` + n-gram repetition guard, multi-backend PDF-to-Markdown/LaTeX/JSONL/Xerj extractor | `tools/llm_train/extract_training_data.py`, `model.py`, `train.py`, `bitdistill.py`, `tiny_llm_runtime.c`, `web/index.html` |

---

## 2. ESP32-S3 Boundary-Maximizing Parameter Presets (TLLM v3)

All new presets fit strictly inside the conservative **`10.375 MB`** (`0xA60000`) Flash ceiling and **`< 7.00 MB`** Octal PSRAM budget (verified by `python tools/verify_research_upgrades.py`):

| Preset | Total Params | Active Params/Token | Quant | Flash Size | Est. PSRAM | INT4 KV (`ctx=512`) | Role |
|---|---:|---:|---|---:|---:|---:|---|
| `16m_dense_bitnet` | `16.54M` | `16.54M` | `TQ1_58` | **`4.93 MB`** | `6.36 MB` | `544.0 KB` | Fits **100% in Octal PSRAM** (89 MB/s) |
| `18m_moe` | `18.10M` | `11.03M` | `Q4_H` | **`9.71 MB`** | `5.41 MB` | `408.0 KB` | 4x512 top-2 MoE, highest per-weight SQNR |
| `26m_moe_bitnet` | **`25.19M`** | `11.04M` | `TQ1_58` | **`7.51 MB`** | **`4.47 MB`** | `408.0 KB` | **Recommended MoE default** (6x512 top-2) |
| `32m_moe_bitnet` | **`32.27M`** | `11.04M` | `TQ1_58` | **`9.62 MB`** | **`4.47 MB`** | `408.0 KB` | **Max capacity** inside 16 MB Flash (8x512 top-2) |

---

## 3. Verified Quantitative Results

Run `python tools/verify_research_upgrades.py` anytime to reproduce all **8 suites**:

- **BitDistill + SubLN (`bitdistill.py`):** 8-step distillation loss dropped **`1.9600 -> 1.4912`**. Estimated `11m_bitnet` (`TQ1_58`, 10 B/32 weights) = **`3.28 MB`**, fitting **100% inside ESP32-S3 Octal PSRAM** (2.8x faster memory reads than Flash!).
- **Cactus Quants (`Q4_H` with FWHT-32 + optimal norm search):** FWHT round-trip error **`1.79e-07`**. On outlier-heavy weights, `Q4_0 = 15.85 dB` vs **`Q4_H = 23.80 dB` (`+7.95 dB` SQNR gain)** at identical byte size (18 B / 32 weights).
- **MambaLite-Micro (`voice_mamba.c` + `train_export_mamba_kws.py`):** Fused on-the-fly discretization matches naive 4D Mamba with **`max_err = 0.00e+00`**; exported `.mamba` binary is **`13.5 KB`**.
- **On-Device Continual Learning:** FQT + Tin-Tin + ProtoNet + FedAvg achieved **`100.0%`** merged accuracy in 2-node non-IID simulation; 2-point ZO-SGD reduced quadratic adapter loss **`1.762 -> 0.287`** with zero backpropagation.
- **TLLM v3 MoE + LEVER + MFlashKV + Nougat:** 8-step dense-teacher -> MoE BitNet BitDistill loss dropped **`2.0970 -> 1.6569`**; contiguous Expert-Pack layout (`3840 B` mini test) and 32B `TllmMoeExtHeader` verified byte-for-byte.
- **Multi-Backend Data Extractor (`extract_training_data.py`):** Verified Unicode math normalization (`V = I * R`), Nougat repetition-collapse page rejection (`rep_dropped=1`), PII redaction (`pii_redacted=2`), zero-emoji `<|facts|>...<|q|>...<|a|>` JSONL generation, Xerj cited-index export, and real PDF extraction (`2106.05268v2.pdf` -> **`509` clean chunks** via built-in fallback).
- **Browser Parity (`web/index.html`):** All JS syntax & unit checks pass (`378.7 KB`, `JS_OK_1`, includes Nougat math normalization, repetition-collapse filter, and **Export Training JSONL** button).

---

## 4. Updated ESP32-S3 N16R8 Memory Budget

| Subsystem | PSRAM Usage | Notes |
|---|---|---|
| HDC Store (2,000 facts) + VSA KG (256 triples) + 4 KB Bloom | `1.14 MB` | +36 KB over v1 |
| TinyLLM (`11m` Q4_H Flash-streamed + 2 MB Hot Cache, or `TQ1_58` 100% resident) | `0.85 MB` – `4.13 MB` | Lifetime-aliased buffers save ~300 KB; INT4 KV halves KV cache (`198 KB` @ ctx=256) |
| TinyLLM ZO-SGD Rank-4 Adapter | `0.012 MB` | `~12 KB` for `dim=384` |
| Voice ASR + Mel Wake + MambaLite-Micro KWS + Formant TTS | `0.33 MB` | MambaLite-Micro KWS adds `~14–24 KB` |
| On-Device Continual Learner (FQT + Tin-Tin + ProtoNet) | `0.006 MB` | `< 6 KB` total RAM |
| LittleFS / FreeRTOS / Margin | `0.61 MB` | Plenty of headroom under `7.00 MB` cap |

---

## 4. New CLI Commands & PIN-Protected REST Endpoints

**USB Serial CLI (`115200` baud):**
- `kg <topic>` — Run 2-hop VSA Knowledge Graph reasoning chain
- `analogy <a> <b> <c>` — Solve VSA analogy (`A : B :: C : ?`)
- `learn_stats` — Print FQT/Tin-Tin/ProtoNet, ZO-SGD, Mamba & VSA KG telemetry
- `feedback <good|bad> [agent]` — Update on-device adaptive router online
- `fedavg` — Print privacy-preserving FedAvg INT8 weight JSON packet

**REST API (`X-Auth-Pin` protected, locked CORS):**
- `POST /api/feedback` — `{"question":"...","agent":"...","positive":true}`
- `GET /api/learning/stats` — Live JSON telemetry
- `GET /api/learning/export` — Export FedAvg JSON packet (no raw notes/PII)
- `POST /api/learning/fedavg` — Merge peer FedAvg JSON packet (`weight` optional, default `0.5`)
- `GET /api/kg?topic=...` or `?a=...&b=...&c=...` — Query VSA Knowledge Graph

---

## 5. New Data Extraction & Training Commands

```powershell
# 0. Extract clean training data from textbooks or research PDFs
#    Auto-selects Marker v2 (best general PDF/tables) -> Nougat (best math LaTeX) -> PyMuPDF -> built-in
python tools\llm_train\extract_training_data.py --input path\to\pdfs `
    --out_dir data --backend auto --max_qa 25000 --abstention_rate 0.20 --emit_xerj_index

# 1. Merge extracted textbook Q&A with synthetic Talking-Teacher templates
python tools\llm_train\generate_dataset.py --train_samples 80000 --val_samples 4000 `
    --merge_extracted data\extracted_qa.jsonl --extracted_weight 2

# 2. BitDistill dense 11M teacher -> 26M or 32M Sparse MoE BitNet student (TLLM v3)
python tools\llm_train\bitdistill.py --preset 26m_moe_bitnet `
    --teacher checkpoints\tinyllama_11m_best.pt `
    --train_data data\train.jsonl --tokenizer data\tokenizer.json `
    --quant_mode bitnet_158 --anti_rep_prob 0.10 --epochs 4 `
    --out checkpoints\tinyllama_26m_moe_bitnet.pt

# 3. Export TLLM v3 Contiguous Expert-Pack binary (or v2 for dense models)
python tools\llm_train\quantize_export.py --checkpoint checkpoints\tinyllama_26m_moe_bitnet.pt `
    --tokenizer data\tokenizer.json --quant tq1_58 --out build\model_26m_moe_bitnet.tllm

# 4. Export MambaLite-Micro streaming KWS binary (~13.5 KB)
python tools\voice_train\train_export_mamba_kws.py --out tools\voice_train\build\mamba_kws.mamba
```

---

## 6. Upgrade #25 — NVIDIA PersonaPlex (`arXiv:2602.06053`) Boundary-Fitted Full-Duplex Voice Assistant

Adapted directly from `NVIDIA/personaplex` strictly inside the **ESP32-S3 N16R8** hardware limits (`0 B` extra PSRAM, `-320 KB` Flash saved on the web UI):

- **Pinned Attention-Sink System Prompt KV Prefix Cache** (`components/tiny_llm/include/tiny_llm.h`, `tiny_llm_runtime.c`):
  Mirrors PersonaPlex's `--pin-system-prompt` / `PinnedRingKVCache` by prefilling the role prompt once in a single batched pass (`tiny_llm_pin_system_prompt`), storing up to `64` token IDs, and reusing the matching K/V prefix on every turn via `tiny_llm_build_persona_rag_prompt` (always leaving at least `1` final prompt token to emit fresh logits).
- **Hybrid Voice + Text Persona Conditioning & Spoken-Math Verbalizer** (`components/voice_io/include/voice_tts.h`, `voice_tts.c`):
  Adds 4 selectable `VoicePersonaId` profiles (`NATF_MENTOR`, `NATF_COACH`, `NATF_GENTLE`, `NATM_PROF`), Physics phonetic pronunciation rules, streaming `<think>...</think>` suppression, and `voice_tts_normalize_spoken_math`.
- **Full-Duplex Barge-In & Instant Interruption** (`voice_frontend.c`, `web_ui.cpp`, `main/main.cpp`):
  Monitors mic RMS energy against a speaker-echo margin (`60 ms` confirm) via `voice_frontend_check_barge_in`, aborts TTS at `16 ms` chunk boundaries (`voice_tts_request_abort`), halts Core 1 TinyLLM token streaming within 1 token, and exposes PIN-protected `POST /api/interrupt` and `POST /api/persona` (`max_uri_handlers = 36`).
- **Pure Voice-Orb Frontend (`web/index.html`)**:
  Replaced the `399 KB` text dashboard (archived at `web/studio.html`) with an **`~88 KB` full-viewport audio-reactive Voice Orb** (zero chat clutter, zero telemetry walls, zero external CDNs, zero emojis), full `BrowserTinyLlm` `TLLM v1/v2/v3+` with `pinSystemPrompt` + `abort()`, 48 curated Physics seed facts, hands-free duplex listening, and a single discreet top-right settings drawer.
- **Zero-Outside-Data Self-Contained Google Colab Training (`tools/llm_train/`)**:
  `add_personaplex_voice_style.py` augments the local Physics dataset with `3,600` train + `240` val PersonaPlex spoken study dialogues (role explanations, interruption pivots, pause summaries, polite abstentions; `100%` `<think>...</think>`, `0` emojis, `0` demo data) and packs `data/colab_physics_data.zip` for 1-click Colab upload. `train_colab.ipynb` runs `pretrain_english.py --local_only` with zero external HuggingFace datasets.
