# ESP32-S3 Offline Talking AI Assistant — Architecture & Stage Plan

## Hardware Target
- **MCU**: ESP32-S3 N16R8 (240 MHz dual-core Xtensa LX7 + PIE 128-bit SIMD)
- **Memory**: 512 KB Internal SRAM, 8 MB Octal PSRAM (80 MHz), 16 MB QIO Flash (80 MHz)
- **Audio Hardware (Stage 3)**:
  - I2S Mic: `INMP441` (16 kHz, 16-bit mono)
  - I2S Amp: `MAX98357A` (16 kHz, 16-bit mono)

### Recommended Default I2S Pinout (ESP32-S3-DevKitC-1 N16R8)
| Signal | INMP441 (I2S0 RX) | MAX98357A (I2S1 TX) |
|---|---|---|
| BCLK / SCK | GPIO 4 | GPIO 15 |
| WS / LRCK | GPIO 5 | GPIO 16 |
| DATA (SD / DIN) | GPIO 6 | GPIO 7 |
| Note | Avoid GPIO 35–37 (used by Octal PSRAM!) | Avoid GPIO 26–32 (used by Flash!) |

---

## Memory Budget (Cap: < 7.0 MB PSRAM, ≤ 16 MB Flash)

### PSRAM Allocation (Target: 10M–12M INT4 Flash-Streamed)
| Subsystem | PSRAM | Notes |
|---|---:|---|
| HDC Memory Store (2,000 facts, D=2048 BSC) | 1.10 MB | Contiguous 512 KB vector pool + ~512 KB text + index |
| LLM Weight Double-Buffer | 0.50 MB | Ping-pong flash streaming tiles |
| LLM KV Cache (INT8, ctx=256) | 0.60 MB | Quantized K/V cache |
| LLM Activations + Batched Prefill Scratch | 0.80 MB | Enables single-pass GEMM prompt prefill |
| Voice: Wake Word + Streaming INT8 CTC ASR | 1.20 MB | Ring buffers + Mel/FFT + CTC encoder |
| Voice: Offline Formant/Diphone TTS | 0.35 MB | Phoneme lexicon + frame synth |
| I2S DMA + Audio Ring Buffers | 0.15 MB | 16 kHz mono PCM |
| LittleFS Cache / FreeRTOS / Margin | 0.60 MB | Safety headroom |
| **Total** | **5.30 MB** | **1.70 MB under 7.0 MB cap** |

---

## Stage 1: HDC Memory Layer (Current Stage)
- **Model**: Binary Spatter Codes (BSC), $D = 2{,}048$ bits (256 B, 16-byte aligned).
- **Encoding**: Hybrid content-word unigrams + light stems + ordered word bigrams + boundary-padded character 3-grams ($\rho^0(c_0) \oplus \rho^1(c_1) \oplus \rho^2(c_2)$) with rematerialized item memory and deterministic majority tie-breaking (*Kleyko et al., Proc. IEEE & ACM CSUR 2022*).
- **Search**: Contiguous SoA PSRAM vector scan with Harley-Seal 8-word CSA popcount (~1 µs/vector on Xtensa LX7 → ~2 ms for 2,000 facts).
- **Persistence**: Crash-safe CRC32-framed binary WAL (`/littlefs/facts.wal`) with atomic `.tmp` rename compaction.

### Build & Test Commands (Stage 1)
1. **Host-PC Unit Tests & Retrieval Benchmark (no ESP32 required):**
   ```bash
   cmake -S tools/host_tests -B build_host
   cmake --build build_host --config Release
   ./build_host/hdc_host_tests   # or build_host\Release\hdc_host_tests.exe on Windows
   ```
2. **ESP-IDF Build & Flash (ESP32-S3 N16R8):**
   ```bash
   idf.py set-target esp32s3
   idf.py build flash monitor
   ```
3. **PlatformIO Build & Flash:**
   ```bash
   pio run -e esp32s3_n16r8 -t upload -t monitor
   ```

---

## Stage 2: Tiny Grounded Transformer (`components/tiny_llm` + `tools/llm_train`)
- **Architecture (Default `11m` preset):** Llama-style (`dim=384`, `hidden_dim=1024`, `6 layers`, `6 Q-heads / 2 KV-heads GQA`, `vocab=4096`, `ctx=256`, tied embeddings) → **~5.9 MB @ Q4_0** (`group_size=32`, FP16 scales). Also supports `6m` (PSRAM-resident fallback, ~3.4 MB), `14m` (8 layers, ~7.6 MB), and `20m` (12 layers, ~10.7 MB).
- **ESP32-S3 PIE SIMD:** Hand-written IRAM Xtensa LX7 assembly (`tiny_llm_dot_s8_grouped_pie` using `ee.vld.128.ip` + `ee.vmulas.s8.accx` + `loopnez`) paired with single-pass **batched GEMM prompt prefill** (`max_prefill_batch=48`) and **INT8 KV cache** (~396 KB PSRAM).
- **Total Stage 2 LLM PSRAM:** **~1.15 MB** (KV cache 0.39 MB + batched prefill scratch 0.63 MB + tile/tokenizer/norms 0.13 MB).

### Stage 2 PC Training, Quantization & Flash Workflow
```bash
cd tools/llm_train
pip install -r requirements.txt

# 1. Generate grounded Q&A + anti-hallucination abstention dataset
python generate_dataset.py --train_samples 40000 --val_samples 2000

# 2. Train 4,096-token BPE tokenizer
python train_tokenizer.py

# 3. Train & fine-tune TinyLlama (GPU recommended; supports 6m / 11m / 14m / 20m)
python train.py --preset 11m --epochs 6 --batch_size 64

# 4. Quantize to Q4_0 (INT4) and export self-contained .tllm binary
python quantize_export.py --checkpoint checkpoints/tinyllama_11m_best.pt \
    --tokenizer data/tokenizer.json --quant q4_0 --out build/model_11m_q4.tllm

# (Optional quick hardware speed test before training: generate synthetic weights)
python make_dummy_model.py --preset 11m --quant q4_0 --out build/dummy_11m_q4.tllm

# 5. Flash weights directly to the `llm_weights` partition (0x4F0000)
python flash_model.py --port COM5 --model build/model_11m_q4.tllm
```

### Stage 2 Host-PC C Runtime Unit Tests
```bash
cmake -S tools/host_tests -B build_host
cmake --build build_host --config Release
./build_host/Release/hdc_host_tests.exe
./build_host/Release/llm_host_tests.exe
```

---

## Web Chat & Knowledge Store UI (`web/index.html` + `components/web_ui`)
Single-file offline web app embedded in ESP32-S3 Flash `.rodata` (0 bytes PSRAM) and also usable directly in any PC browser:
1. **ESP32-S3 On-Device Wi-Fi (`http://192.168.4.1`)**: Connect your phone/PC to Wi-Fi SSID `ESP32S3-AI-Assistant`, open `http://192.168.4.1`, and chat or add/delete facts directly over REST (`/api/ask`, `/api/facts`, `/api/stats`).
2. **ESP32-S3 USB Web Serial**: Open `web/index.html` in Chrome/Edge, select **ESP32-S3 USB (Web Serial)**, click **Connect USB**, and text directly over USB cable.
3. **Instant Browser Preview**: Double-click `web/index.html` on your PC right now to chat with an exact JavaScript port of the 2,048-bit BSC HDC memory store + grounded responder.


