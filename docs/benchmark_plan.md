# ESP32-S3 Offline Talking AI Assistant — Build, Flash & Benchmark Plan

## 1. End-to-End Build, Flash & Test Procedure

### Step 1: Verify All 3 Stages on Host PC (No ESP32 Hardware Required)
```bash
cmake -S tools/host_tests -B build_host
cmake --build build_host --config Release

# Stage 1: HDC BSC algebra, WAL crash-tail recovery, 2,000-fact Recall@k
./build_host/Release/hdc_host_tests.exe

# Stage 2: Q4_0/Q8_0 quant, BPE round-trip, Batched vs Sequential Prefill parity, RAG
./build_host/Release/llm_host_tests.exe

# Stage 3: 512-pt FFT, adaptive VAD, CTC collapse, Streaming ASR, Formant TTS (+ WAV output)
./build_host/Release/voice_host_tests.exe
```
> Play `test_tts_output.wav` on your PC to preview the offline Formant TTS voice.

### Step 2: Train, Quantize & Export the Tiny Grounded LLM (PC with Python/PyTorch)
```bash
cd tools/llm_train
pip install -r requirements.txt

python generate_dataset.py --train_samples 40000 --val_samples 2000
python train_tokenizer.py --vocab_size 4096
python train.py --preset 11m --epochs 6 --batch_size 64
python quantize_export.py \
  --checkpoint checkpoints/tinyllama_11m_best.pt \
  --tokenizer data/tokenizer.json \
  --quant q4_0 \
  --out build/model_11m_q4.tllm
```
*(For instant hardware speed benchmarking before GPU training, run `python make_dummy_model.py --preset 11m --quant q4_0 --out build/model_11m_q4.tllm`.)*

### Step 3: Export the Streaming INT8 CTC ASR Model
```bash
cd tools/voice_train
# Quick hardware smoke-test binary:
python train_export_asr.py --export_dummy build/asr_int8.vmod
# Or train on your 16 kHz WAV manifest:
# python train_export_asr.py --manifest data/asr_train.jsonl --epochs 20 --out build/asr_int8.vmod
```

### Step 4: Wire Hardware & Flash ESP32-S3 N16R8
- **INMP441 Mic (I2S0 RX)**: `SCK -> GPIO 4`, `WS -> GPIO 5`, `SD -> GPIO 6`, `L/R -> GND`, `VDD -> 3.3V`
- **MAX98357A Amp (I2S1 TX)**: `BCLK -> GPIO 15`, `LRC -> GPIO 16`, `DIN -> GPIO 7`, `VIN -> 5V/3.3V`

```bash
# 1. Build & flash firmware + partition table (ESP-IDF v5.x)
idf.py set-target esp32s3
idf.py build flash

# 2. Flash quantized LLM weights to llm_weights partition (0x4F0000)
python tools/llm_train/flash_model.py --port COM5 --model tools/llm_train/build/model_11m_q4.tllm

# 3. Flash INT8 streaming ASR weights to voice_models partition (0x310000)
python tools/voice_train/flash_voice_models.py --port COM5 --model tools/voice_train/build/asr_int8.vmod

# 4. Open interactive serial monitor
idf.py -p COM5 monitor
```

---

## 2. Final System Memory Budget Verification (Target: < 7.0 MB PSRAM)

Run `stats` in the serial monitor and compare against these hard limits:

| Subsystem | Measured Target (Default `11m` Flash-Streamed) | Fallback (`6m` PSRAM-Resident) | Budget Cap |
|---|---:|---:|---:|
| HDC Memory Store (`2,000` facts, D=2048 BSC) | 1.10 MB | 0.55 MB (1,000 facts) | ≤ 1.20 MB |
| TinyLLM KV Cache (`INT8`, ctx=256) | 0.39 MB | 0.29 MB | ≤ 0.60 MB |
| TinyLLM Batched Prefill Scratch (`B=48`) + Tile + Tok | 0.76 MB | 0.50 MB | ≤ 1.00 MB |
| TinyLLM Resident Weights (fallback only) | 0.00 MB | 3.40 MB | ≤ 4.25 MB |
| Streaming INT8 Conv-CTC ASR (`C=128, 6 blk`) | 0.16 MB | 0.16 MB | ≤ 1.20 MB |
| Offline Formant TTS + Mel/FFT Frontend + I2S Buffers | 0.12 MB | 0.12 MB | ≤ 0.50 MB |
| LittleFS Cache + FreeRTOS + Safety Headroom | 0.60 MB | 0.50 MB | ≤ 0.70 MB |
| **Total PSRAM** | **~3.13 MB** | **~5.52 MB** | **< 7.00 MB** |

---

## 3. Quantitative Benchmark Plan

### A. Memory Layer Benchmarks (`bench 2000` + `hdc_host_tests`)
| Metric | Measurement Method | Pass Criterion |
|---|---|---|
| Encode + Add Latency | `bench 2000` (`esp_timer_get_time`) | < 2.0 ms/fact |
| Top-3 Hamming Scan (2,000 facts) | `bench 2000` (50-query average) | **< 5.0 ms** (target ~2–3 ms) |
| Clean & Noisy Q&A Recall@1 / Recall@3 | 20 realistic facts + 1,980 distractors + ASR typos | Recall@1 ≥ 90%, Recall@3 ≥ 95% |
| WAL Crash Recovery | Corrupt 27-byte tail injection + reload | 100% committed facts preserved |

### B. Language Layer Benchmarks (`llm_bench` + `ask` + PC Eval)
| Metric | `6m` (PSRAM) | `11m` (Flash, Default) | `20m` (Flash) | Measurement Method |
|---|---:|---:|---:|---|
| Model Flash Size (`Q4_0`) | ~3.4 MB | **~5.9 MB** | ~10.7 MB | Exported `.tllm` size |
| Batched Prefill (70 prompt tokens) | < 0.4 s | **~0.8–1.2 s** | ~1.8–2.4 s | `llm_bench` `prefill_ms` |
| Decode Throughput | 8–12 tok/s | **3.0–4.5 tok/s** | 1.3–1.8 tok/s | `llm_bench` `decode_tok_per_sec` |
| Grounded Faithfulness | ≥ 90% | **≥ 95%** | ≥ 96% | 100 held-out grounded Q&A pairs |
| Hallucination Refusal Rate | ≥ 85% | **≥ 92%** | ≥ 95% | 50 unanswerable questions (must abstain) |

### C. End-to-End Voice Latency Benchmark (Target: < 3.0 s)
Measure via serial log `[End-of-Speech->Voice: XXX ms]` across 20 spoken queries:

| Pipeline Stage | Core | Target Latency |
|---|---|---:|
| VAD Endpoint Detection (trailing silence) | Core 0 | 300 ms |
| Streaming CTC ASR Finalize | Core 0 | < 25 ms |
| HDC `query(transcript, 3)` (2,000 facts) | Core 0 | < 5 ms |
| TinyLLM Batched Prefill + First Word (`11m` Q4_0) | Core 1 | ~1,100–1,600 ms |
| Offline Formant TTS First PCM Frame -> I2S DMA | Core 0 | < 20 ms |
| **Total End-of-Speech → Start of Spoken Reply** | **Dual-Core** | **~1.45 – 1.95 s (< 3.0 s target)** |

---

## 4. Fallback Matrix (If Any Stage Exceeds Budget)

1. **LLM too slow (> 3s TTFT) or flash-read bottlenecked**: Switch to `--preset 6m` + set `llm_cfg.preload_to_psram = true` in `main/main.cpp` → entire model runs from Octal PSRAM at **8–12 tok/s** and **< 0.8 s TTFT** (still only ~5.5 MB PSRAM total).
2. **Open-vocab CTC ASR accuracy insufficient on noisy mic**: Enable `USE_ESP_SR=1` to drop in Espressif's official `esp-sr` (WakeNet9 + MultiNet) at the `voice_asr` boundary without touching Core 1 LLM or Stage 1 HDC memory.
3. **Formant TTS intelligibility / naturalness upgrade**: Because `11m` Q4_0 uses only 5.9 MB of the 10.875 MB `llm_weights` partition + 1.875 MB `voice_models`, ~4+ MB flash remains free to drop in a compact diphone/LPC voice bank inside `voice_tts.c` without changing the streaming callback interface.
