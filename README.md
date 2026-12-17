# ESP32-S3 Offline Talking AI Student Assistant

A fully on-device, offline talking & texting AI study companion built for the **ESP32-S3 N16R8** (240 MHz dual-core Xtensa LX7 + PIE SIMD, 512 KB internal SRAM, 8 MB Octal PSRAM, 16 MB Flash) using **C/C++ (ESP-IDF)**, **2,048-bit Hyperdimensional Computing (BSC)**, a **quantized 11M Q4_0 TinyLlama**, **Dual-Core Voice I/O**, and a **Multi-Agent Offline Web View**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SABIN-T/LLM-/blob/main/tools/llm_train/train_colab.ipynb)

---

## Core Architecture

1. **Stage 1 — Hyperdimensional Memory Layer (`components/hdc_memory/`)**
   - 2,048-bit Binary Spatter Codes (BSC) hypervectors with SplitMix64 rematerialization (`0 KB` codebook RAM), hybrid word/stem/concept-synonym/bigram/UTF-8 character 3-gram encoding (English + Malayalam/Hindi/Tamil), and 2-stage HDC + BM25 word-connection reranking.
   - Contiguous 16-byte aligned PSRAM vector pool + crash-safe CRC32-framed LittleFS WAL persistence (`add_fact`, `delete_fact`, `query`, `query_smart`, `list_facts`).
2. **Stage 2 — Quantized TinyLLM (`components/tiny_llm/` + `tools/llm_train/`)**
   - `11m` TinyLlama (`dim=384, hidden=1024, 6 layers, GQA 6Q/2KV, vocab=4096, ctx=256`, `5.91 MB` Q4_0 in Flash) with single-pass batched GEMM prompt prefill, INT8 KV cache in PSRAM, and ESP32-S3 PIE 128-bit SIMD assembly (`ee.vmulas.s8.accx`).
   - Also includes a `6m` PSRAM-resident fallback preset (`~3.4 MB`).
3. **Stage 3 — Dual-Core Offline Voice Layer (`components/voice_io/`)**
   - **Core 0:** I2S mic (`INMP441`) -> 512-pt FFT / 40-bin Mel / Adaptive VAD -> Offline Wake Word (`ESP-SR WakeNet9` or lightweight 19 KB Mel-template detector) -> Streaming INT8 Causal Conv-CTC ASR (`~150 KB`) -> Offline 3-Formant TTS tuned to an **unhurried, sweet Indian-English female voice (`214 Hz`, `1.13x` formant scale, `0.86` speed)** -> I2S speaker (`MAX98357A`).
   - **Core 1:** Dedicated TinyLLM inference engine.
4. **Multi-Agent Talking Teacher, Solvers, Security & Offline Web View (`web/index.html` + `components/web_ui/`)**
   - Hosted offline directly from ESP32-S3 Wi-Fi SoftAP (`ESP32S3-AI-Assistant`, `http://192.168.4.1`), USB Web Serial, or standalone Browser Preview.
   - **5 Stateful Auto-Switching Mentor Agents** (*Daily Friend*, *Syllabus Strategist*, *Topic Mentor*, *Problem & What-If*, *Visual & Diagram*) + **Self-Spawning Specialist Micro-Agents** — all speaking in one **sweet Indian-English female voice** (`en-IN` Neerja/Heera priority, gentle `0.81–0.87` speed, emotional pauses, zero emojis).
   - **Full Safe Math Calculator** (BODMAS `+ - * / ^ % sqrt`, natural language, percentages, areas), **Chemistry & Biology Logical/Scientific Solver** (molar mass, moles, pH, acid/base, osmosis, photosynthesis, respiration, mitosis/meiosis, DNA/RNA) with **Strict Scientific Domain Coherence Gate**, dynamic **`uploadedWordGraph`** for ANY external uploaded data, Digital + Scanned PDF Auto-OCR (`eng/mal/hin/tam`), exact `[p.N]` page indexing, and **4 Security + Under-20 Child-Safety Layers** (WPA2-PSK, Student Lock PIN `2026` + 5-try lockout, Hardware AES-256-CTR LittleFS WAL, Age-Appropriate Filter, Medical Boundary, Zero-PII Guard, Prompt-Injection Guard).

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

### 2. Train the 11M Q4_0 Talking Teacher on Free Google Colab (`80k` samples / `10` epochs)
1. Click the **Open In Colab** badge above (or open `tools/llm_train/train_colab.ipynb` in Colab).
2. Select **Runtime -> Change runtime type -> T4 GPU** and click **Run All** (`~25–30 min`).
3. Download **`model_11m_q4.tllm`** (`~6.00 MB`) and **`asr_int8.vmod`** (`~150 KB`) into `tools/llm_train/build/` and `tools/voice_train/build/`.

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

See [docs/COMPLETE_MANUAL.md](docs/COMPLETE_MANUAL.md) for the complete project, security, and future-use reference manual, [docs/architecture.md](docs/architecture.md), and [docs/benchmark_plan.md](docs/benchmark_plan.md).
