# ESP32-S3 Offline Talking AI Student Assistant

A fully on-device, offline talking & texting AI study companion built for the **ESP32-S3 N16R8** (240 MHz dual-core Xtensa LX7 + PIE SIMD, 512 KB internal SRAM, 8 MB Octal PSRAM, 16 MB Flash) using **C/C++ (ESP-IDF)**, **2,048-bit Hyperdimensional Computing (BSC)**, a **quantized 11M Q4_0 TinyLlama**, **Dual-Core Voice I/O**, and a **Multi-Agent Offline Web View**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SABIN-T/LLM-/blob/main/tools/llm_train/train_colab.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/SABIN-T/LLM-/blob/main/tools/llm_train/train_kaggle.ipynb)

---

## Core Architecture

1. **Stage 1 — Hyperdimensional Memory Layer (`components/hdc_memory/`)**
   - 2,048-bit Binary Spatter Codes (BSC) hypervectors with SplitMix64 rematerialization (`0 KB` codebook RAM), hybrid word/stem/concept-synonym/bigram/UTF-8 character 3-gram encoding (English + Malayalam/Hindi/Tamil), and 2-stage HDC + BM25 word-connection reranking.
   - Contiguous 16-byte aligned PSRAM vector pool + crash-safe CRC32-framed LittleFS WAL persistence (`add_fact`, `delete_fact`, `query`, `query_smart`, `list_facts`).
2. **Stage 2 — Quantized TinyLLM (`components/tiny_llm/` + `tools/llm_train/`)**
   - Supports **`TLLM v1 / v2 / v3`** with boundary-maximizing presets strictly inside ESP32-S3 N16R8 limits:
     - **`26m_moe_bitnet` (Recommended MoE):** `25.19M` total / `11.04M` active (`6x512` top-2 MoE, `SubLN` + `TQ1_58`, **`7.51 MB`** Flash, `4.47 MB` est. PSRAM, `ctx=512`).
     - **`32m_moe_bitnet` (Max Capacity):** `32.27M` total / `11.04M` active (`8x512` top-2 MoE, `SubLN` + `TQ1_58`, **`9.62 MB`** Flash, `4.47 MB` est. PSRAM, `ctx=512`).
     - **`16m_dense_bitnet` (100% PSRAM):** `16.54M` dense (`SubLN` + `TQ1_58`, **`4.93 MB`** — runs fully in Octal PSRAM).
     - **`18m_moe` (`Q4_H`):** `18.10M` total / `11.03M` active (`4x512` top-2 MoE, **`9.71 MB`** Flash).
     - Classic `6m`, `11m`, `11m_bitnet`, `14m`, `14m_bitnet`, `20m` presets remain fully supported.
   - `TLLM v3` runtime features: **SSD-LLaMA** contiguous Expert-Pack layout + global LFU+LRU expert cache + prefill row-grouping, **LLM in a flash / HyPAIC** selective persistence (embeddings + attention pinned in PSRAM) & prefetch hints, **MFlashKV** 4x Softmax Pool sparse KV selection, **LEVER** self-speculative early-exit decoding with on-demand LM-head projection, and **Nougat** `VarWin_12` repetition loop guard.
   - Multi-backend data extractor (`tools/llm_train/extract_training_data.py`): **Marker v2 -> Nougat -> PyMuPDF -> built-in** PDF/Markdown/HTML extractor emitting clean pretrain text, grounded Q&A JSONL (with 20% abstention & PII scrubbing), and Xerj-compatible cited index JSON.
3. **Stage 3 — Dual-Core Offline Voice Layer (`components/voice_io/`)**
   - **Core 0:** I2S mic (`INMP441`) -> 512-pt FFT / 40-bin Mel / Adaptive VAD -> Offline Wake Word (`ESP-SR WakeNet9` or lightweight 19 KB Mel-template detector) -> Streaming INT8 Causal Conv-CTC ASR (`~150 KB`) -> Offline 3-Formant TTS tuned to an **unhurried, sweet Indian-English female voice (`214 Hz`, `1.13x` formant scale, `0.86` speed)** -> I2S speaker (`MAX98357A`).
   - **Core 1:** Dedicated TinyLLM inference engine.
4. **Pure Voice-Orb Full-Duplex Assistant UI (`web/index.html` + `components/web_ui/`)**
   - Full-viewport audio-reactive Voice Orb (`~88 KB` single-file, zero text clutter, zero external CDNs, zero emojis) adapted from **NVIDIA PersonaPlex** (`arXiv:2602.06053`): continuous hands-free listening, instant acoustic/tap barge-in (`POST /api/interrupt`), hybrid voice + role conditioning (`POST /api/persona`), `BrowserTinyLlm` `TLLM v1/v2/v3+` with pinned KV prefix caching, spoken-math TTS verbalization, and a discreet top-right settings drawer for `.tllm`/PDF uploads, depth (`Student / Degree / PhD / Professor`), thinking loops, and ESP32-S3 Wi-Fi connection. The legacy full developer dashboard is archived at `web/studio.html`.

---

## Resource Budget (ESP32-S3 N16R8)

| Resource | Limit | Usage |
|---|---|---|
| **PSRAM** (8 MB Octal) | `< 7.00 MB` | **`~3.16 MB`** (`~3.61 MB` w/ WakeNet9) |
| **Internal SRAM** | `512 KB` | **`~215–235 KB`** (`~150–190 KB` free) |
| **Flash (`16 MB`)** | `16.0 MB` | `factory` 1.50 MB, `memory` 1.50 MB, `voice_models` 1.88 MB, `llm_weights` 10.88 MB |
| **Latency (EoS -> First Audio)** | `< 3.0 s` | `< 5 ms` (direct agents/solver) / `~1.2–1.7 s` (11M LLM + streaming TTS) |

---

## Required Hardware & Wiring (ESP32-S3-DevKitC-1 N16R8)

- **Required Board:** **ESP32-S3-DevKitC-1 N16R8** (`16 MB Flash` + `8 MB Octal PSRAM` + Dual-core PIE SIMD). Do NOT use regular ESP32, ESP32-C3, or ESP32-S3 N8R2.
- **PC Connection Port:** Plug a **USB-C data cable** into the board's **`UART` / `COM`** port to flash firmware (`idf.py build flash`) and transfer `model_11m_q4.tllm` + `asr_int8.vmod`.

| Module (Optional for Standalone Voice) | Pin | ESP32-S3 GPIO |
|---|---|---|
| **INMP441 I2S Mic** | SCK / WS / SD | GPIO 4 / GPIO 5 / GPIO 6 |
| **INMP441 I2S Mic** | VDD / GND / L/R | 3.3V / GND / GND |
| **MAX98357A I2S Amp** | BCLK / LRC / DIN | GPIO 15 / GPIO 16 / GPIO 7 |
| **MAX98357A I2S Amp** | VIN / GND | 5V / GND (+ 3W Speaker on `+/-`) |

---

## Quick Start

### 1. Try Immediately in Browser (No Hardware Needed)
Open `web/index.html` in **Microsoft Edge** (best for `Microsoft Neerja Natural` Indian English voice) or Chrome.

### 2. Train on Google Colab or Free Kaggle GPU (ZERO Outside Data — 1-Zip Upload)
1. **Google Colab (G4 / A100 / L4 / T4):** Click the **Open In Colab** badge above (`tools/llm_train/train_colab.ipynb`), select your GPU, and click **Runtime -> Run all** (auto-mounts Google Drive `MyDrive/physics_training_data/` and backs up every stage!).
2. **Free Kaggle GPU (30 hrs/week FREE T4 x2 / P100, 12-hr sessions):** Click the **Open In Kaggle** badge above (`tools/llm_train/train_kaggle.ipynb`), enable **Accelerator: GPU T4 x2** + **Internet: ON** + **Persistence: Files only**, attach `colab_physics_data.zip` via **+ Add Input**, and click **Run All**.
3. Both notebooks train all 4 stages (`--local_only` Pretrain -> `<think>` + Spoken Persona SFT -> BitDistill `TQ1_0` + lossless `Q8_0` embeddings -> SimPO RL), verify `<= 10.375 MB`, and export **`model_43m_vana_v4.tllm`**.

### 3. Build & Flash to ESP32-S3 N16R8 (ESP-IDF v5.3+ PowerShell)
Plug USB-C data cable into the ESP32-S3 **`UART`** port, check its COM port in Device Manager (e.g. `COM5`), and run:
```powershell
idf.py set-target esp32s3
idf.py -p COM5 build flash
python tools\llm_train\flash_model.py --port COM5 --model tools\llm_train\build\model_11m_q4.tllm
python tools\voice_train\flash_voice_models.py --port COM5 --model tools\voice_train\build\asr_int8.vmod
idf.py -p COM5 monitor
```

### 4. Connect Offline (Secured by Default)
Join Wi-Fi **`ESP32S3-AI-Assistant`** (default WPA2-PSK password: **`esp32ai123`**), open **`http://192.168.4.1`**, and unlock with the default Student Lock PIN **`2026`** (5-attempt lockout, locked CORS, hardware AES-256-CTR encrypted LittleFS notes, and Student Safety + Prompt-Injection Guard enabled out of the box).

See [docs/VANA_COMPLETE_ARCHITECTURE_AND_GUIDE.md](docs/VANA_COMPLETE_ARCHITECTURE_AND_GUIDE.md) for the **complete Vana v4 Neural Network, Phi/LIMA/LearnLM + DataTrove + NeMo Curator dataset, 5-Agent Autonomous Studio, and ESP32-S3 master guide**, [docs/COMPLETE_MANUAL.md](docs/COMPLETE_MANUAL.md) for the complete project, security, and future-use reference manual, [docs/RESEARCH_UPGRADES.md](docs/RESEARCH_UPGRADES.md) for the **24-paper research upgrade suite** (26M/32M Sparse MoE BitNet `TLLM v3`, Marker v2 / Nougat / Xerj data extractor, LEVER self-speculation, MFlashKV sparse KV pool, Cactus Quants `Q4_H` FWHT, Oído v2 XIP DCache preload, MambaLite-Micro SSM, VSA Knowledge Graph, FQT/Tin-Tin/ProtoNet/ZO-SGD on-device learning & FedAvg), [docs/architecture.md](docs/architecture.md), and [docs/benchmark_plan.md](docs/benchmark_plan.md).
