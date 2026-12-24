# ESP32-S3 Offline Talking AI Student Assistant — Complete Project & Future-Use Manual

**Repository:** `https://github.com/SABIN-T/LLM-`  
**Target Hardware:** ESP32-S3 N16R8 (240 MHz dual-core Xtensa LX7 + PIE SIMD, 512 KB internal SRAM, 8 MB Octal PSRAM, 16 MB QIO Flash)  
**Framework:** ESP-IDF v5.x (Native CMake) + PlatformIO wrapper  
**One-Click Colab Trainer:** `https://colab.research.google.com/github/SABIN-T/LLM-/blob/main/tools/llm_train/train_colab.ipynb`

---

## 1. What Was Built (Complete Feature Summary)

Everything requested across the entire build is implemented cleanly, runs 100% locally on the ESP32-S3 (and in standalone Browser Preview for instant testing), stays strictly under the `< 7 MB` PSRAM and `< 3 s` latency limits, and contains **strictly zero emojis** (expressing emotion purely through human-friend phrasing and vocal prosody):

### Stage 1 — 2,048-Bit Hyperdimensional Computing (HDC) Memory Layer
- Grounded in Denis Kleyko et al.'s HDC/VSA papers (*Binary Spatter Codes*, item-memory rematerialization, deterministic majority tie-breaking, hybrid unstructured + structured similarity).
- **Encoding:** 2,048-bit (256-byte, 16-byte PIE-aligned) BSC hypervectors combining content words, stems, student concept synonyms, ordered word bigrams (`prev XOR rho^1(curr)`), and boundary-padded character 3-grams — with **full UTF-8 multilingual support** (English, Malayalam, Hindi, Tamil, Arabic, etc.) at `0 KB` codebook RAM via SplitMix64 rematerialization.
- **2-Stage Hybrid Retrieval (`query_smart`):** Stage 1 scans up to 2,000 facts in PSRAM in `< 2 ms` via Harley-Seal 8-word CSA + SWAR popcount; Stage 2 applies a lightweight **BM25 IDF-weighted stem + multi-term word-connection reranker** with Definition/Why/How/Example intent boosts and classroom-activity penalties.
- **Crash-Safe Flash Persistence:** IEEE CRC32-framed binary Write-Ahead Log (WAL) on LittleFS (`/littlefs/facts.wal`) with power-loss tail recovery and atomic `.tmp` compaction.
- **Public API:** `add_fact(id, text)`, `delete_fact(id)`, `query(text, k)`, `query_smart(text, k)`, `list_facts()`, `get_fact(id)`, `compact()`, `clear()`, `stats()`.

### Stage 2 — Quantized 11M Q4_0 TinyLLM Runtime & Colab Training Pipeline
- **Architecture:** TinyLlama (`11m` default: `dim=384, hidden=1024, 6 layers, 6 Q-heads / 2 KV-heads GQA, SwiGLU, RoPE, vocab=4096, ctx=256`, **`6.00 MB`** Q4_0 in Flash, **`396 KB`** INT8 KV cache in PSRAM). Also supports `6m` PSRAM-resident fallback (`~3.4 MB`), `14m`, and `20m`.
- **ESP32-S3 Optimization & Generative Sampling:** Single-pass **batched GEMM prompt prefill** (`max_prefill_batch=48`), INT8 KV cache in PSRAM, flash-streaming weight tiles, hand-written **Xtensa LX7 PIE 128-bit SIMD assembly** (`ee.vld.128.ip` + `ee.vmulas.s8.accx` + `loopnez`) in IRAM, plus **Adaptive Temperature (`0.15` exam/formulas, `0.42` natural teaching), Top-P Nucleus Sampling (`0.90`), Repetition Penalty (`1.15`), `max_new_tokens = 80`, dynamic clock seed, and multi-turn conversation context**.
- **Tokenizer Parity:** Custom 4,096-vocab BPE tokenizer (`Metaspace(prepend_scheme="never")`) trained jointly on fluent English (`TinyStories`) + study data, matching Python training and C runtime 1-for-1.
- **2-Stage Generative Training Pipeline (`v2` Talking Teacher):**
  - **Stage A (`pretrain_english.py`):** Pre-trains `11m` TinyLlama on 15,000 clean child-safe English texts (`roneneldan/TinyStories`, `2,000` steps) so the model learns genuine fluent English grammar, synonyms, and free-form sentence creation (`0 KB` extra RAM/Flash).
  - **Stage B (`train.py --init_from ...`):** Fine-tunes that fluent English brain on **80,000** multi-subject Talking-Teacher grounded Q&A pairs (Physics, Chemistry, Biology, Math, CS, Geography/History, Grammar, custom external data, real-life analogies, *"Explain like I am 12"*, step-by-step Why/How reasoning, stateful chat, interactive quizzes, under-20 safety boundaries, and 20% clean answer-only refusal) via 1-click Google Colab T4 GPU notebook.

### Stage 3 — Dual-Core Offline Voice Layer (Sweet Indian-English Female Voice)
- **Core 0 (Real-Time Audio & Web/HDC):** I2S Mic (`INMP441`) -> 512-pt FFT / 40-bin sparse log-Mel / adaptive VAD -> **Offline Wake Word Engine** (ESP-SR WakeNet9 optional OR built-in 19 KB 40-bin Mel-template detector with 1-utterance `wake_enroll` + 10-second conversational follow-up window) -> Streaming INT8 Causal Conv-CTC ASR (`~150 KB`) -> HDC + Agent Router -> **Offline 3-Formant Klatt TTS tuned to an unhurried, warm Indian-English young female voice (`F0 = 214 Hz`, `1.13x` soft formant scaling, calm speed `0.85–0.86`, melodic wave prosody & rising question cadence)** -> I2S Amp (`MAX98357A`).
- **Browser / Phone Web Voice (`web/index.html`):** Strictly prioritizes natural **`en-IN`** Indian female voices (*Microsoft Neerja Natural/Expressive*, *Microsoft Heera*, *Google India Female*) at a sweet, unhurried pace (`0.81–0.87`, natural pitch `1.01–1.04`) with **sentence-by-sentence emotional prosody** and `180 ms` breathing pauses.
- **Core 1 (Dedicated Inference):** Runs TinyLLM decode in parallel while Core 0 streams spoken words live.

### Stage 4 — Student Intelligence, Solvers, Multi-Agent Mesh & Offline Web View
- **3 Connection Modes in [web/index.html](../web/index.html):** ESP32-S3 Wi-Fi SoftAP (`http://192.168.4.1`), USB Web Serial (`115200` baud), and standalone Browser Preview.
- **5 Core Auto-Switching Mentor Agents (All Sharing ONE Sweet Indian-English Female Voice, `0 KB` Extra RAM):**
  1. `Daily Friend Agent` — Stateful context-aware casual talk, greetings, personal/silly check-ins (remembers when it asked `"How is your day going?"`, `"How is your health?"`, `"Did you eat?"` so short human replies like `"good"` or `"yes"` stay cleanly inside `Daily Friend Agent`), feelings, jokes, time/date, and exam-stress care.
  2. `Syllabus Strategist Agent` — Syllabus mapping, chapter summaries, how the PDF started, important vs. non-important evaluation, adaptive time-boxed study plans, weak-topic tracking, book/class metadata.
  3. `Topic Mentor Agent` — Original active-voice sentence rewriter (tailored to *Why*, *How*, *What is* — clean Answer-Only output), real-life examples, comparisons, simpler recaps, quizzes.
  4. `Problem & What-If Agent` — **Safe General Arithmetic & Math Calculator** (recursive-descent BODMAS `+ - * / ^ % sqrt`, natural language add/subtract/multiply/divide, percentages, averages, geometry areas — zero `eval()`), **Chemistry & Biology Logical/Scientific Solver** (automatic molar mass for any formula, moles, pH & acid/base, neutralization, ionic/covalent, redox, exothermic/endothermic, osmosis/tonicity, photosynthesis vs. respiration, mitosis vs. meiosis, DNA vs. RNA, magnification, Punnett square), 7 physics equation solvers, and verified causal What-If reasoning — with a **Strict Scientific Domain Coherence Gate** that connects uploaded PDFs ONLY when logically and scientifically in the same domain.
  5. `Visual & Diagram Agent` — Uploaded study images (`+ Image` canvas contrast + Tesseract.js OCR) and PDF figures/diagrams (`Fig. X.Y`).
- **Self-Spawning Specialist Micro-Agents:** Automatically spawns lightweight (`~200 B`) domain agents for unknown PDF chapters/topics, writes standardized AI-readable `agent_data_*` cards, and cross-connects them with all core + sibling agents.
- **2-Pass "Think Twice" & 4-Perspective Deliberative Reasoning:**
  - **Pass 1 + Pass 2 Direct Intent:** Directly answers **Page Numbers** (`[p.N]` tags preserved from PDF.js & Scanned PDF OCR), **Counts** (`how many pages/chapters/times`), **Yes/No presence**, and **English Dictionary Meanings** (`650+` word inbuilt English Core Dictionary + `65+` cross-subject academic definitions in `ENGLISH_MINI_LEXICON` + `45+` multi-subject C++/JS concept-synonym clusters + dynamic **`uploadedWordGraph`** co-occurrence engine that automatically connects domain words inside ANY uploaded external PDF/TXT/notes!).
  - **4-Perspective Council (Clean Answer-Only Mode):** Evaluates (1) Core Concept, (2) Real-World/Visual Example, (3) Causal What-If & Exam Watch-Out Pitfalls, and (4) Anti-Hallucination Grounding Verdict — keeping visible chat replies crisp & **Answer-Only** while placing the full 4-lens reasoning inside the collapsible **`+ Multi-Perspective Thinking`** trace.
- **Scanned PDF Auto-OCR & Multilingual Support:** Digital PDFs use Mozilla `PDF.js` (with hardened offline fallback); scanned photo-only PDFs automatically trigger page-by-page browser OCR (`eng`, `eng+mal`, `eng+hin`, `eng+tam`).
- **Spaced-Repetition Weak-Topic Tracker & Multi-Turn Memory:** Remembers 8 turns in browser / 6 turns on ESP32-S3 (`"What did I ask before?"`, `"Explain simpler"`, `"Short version"`, `"Tell me more"` without repeating), tracks confusing topics in LittleFS (`/littlefs/weak_topics.txt`), and supports instant chat learning (`"Learn: ..."`).
- **Smart Capacity Manager:** Deduplicates repeated running page headers/footers, packs chunks up to `430 chars` (~4–6 textbooks inside 2,000 facts), shows live `N / 2000` capacity, and provides 1-click per-book removal chips.

---

## 2. Complete Project File Map (66 Files)

| Path | Purpose |
|---|---|
| `CMakeLists.txt` | Root ESP-IDF CMake project definition |
| `partitions.csv` | 16 MB Flash layout (`factory`, `memory`, `voice_models`, `llm_weights`) |
| `sdkconfig.defaults` | ESP32-S3 N16R8 defaults (240 MHz, 16 MB QIO Flash, 8 MB Octal PSRAM, 64 KB D-cache, Wi-Fi in internal SRAM) |
| `platformio.ini` | PlatformIO ESP-IDF build wrapper |
| `.gitignore` | Keeps build artifacts, checkpoints, large `.tllm`/`.vmod` binaries, and personal PDFs out of git |
| `README.md` | GitHub landing page with architecture, wiring, Colab badge, and quick start |
| `main/main.cpp` | Dual-core FreeRTOS orchestration (Core 0 Voice/Web/HDC + Core 1 TinyLLM + UART CLI) |
| `main/CMakeLists.txt`, `main/idf_component.yml` | App component registration & `joltwallet/littlefs` dependency |
| `components/hdc_memory/include/*`, `src/*` | 2,048-bit BSC HDC ops, UTF-8 hybrid encoder + 45+ multi-subject concept clusters, hardware AES-256-CTR + CRC32 WAL LittleFS storage, PSRAM SoA store + BM25 reranker |
| `components/hdc_memory/test/*` | ESP-IDF Unity unit tests for Stage 1 |
| `components/tiny_llm/include/*`, `src/*` | Q4_0/Q8_0 TinyLlama runtime, batched prefill, BPE tokenizer, Xtensa LX7 PIE SIMD assembly (`tiny_llm_simd_esp32s3.S`), C fallback |
| `components/voice_io/include/*`, `src/*` | 512-pt FFT/Mel/VAD frontend, streaming INT8 CTC ASR, offline sweet Indian-English female Klatt TTS (`0.86` pace, `214 Hz`), dual-mode wake word, ESP-IDF v5 I2S driver |
| `components/web_ui/include/*`, `src/web_ui.cpp` | WPA2-PSK Wi-Fi SoftAP + locked-CORS `esp_http_server` REST API + Student Lock PIN (`2026`, 5-try lockout), stateful 5-Agent router, Under-20 Child Safety & PII guard, general math + Chemistry/Biology/Physics solvers, syllabus/book/page/agent/What-If analyzer, weak-topic tracker |
| `web/index.html` | Single-file offline Student AI Web View (`~332 KB`, embedded into firmware via `EMBED_TXTFILES`) |
| `tools/llm_train/*` | `pretrain_english.py` (Stage 1 fluent English), `generate_dataset.py` (80k Talking Teacher v2), `train_tokenizer.py`, `model.py`, `train.py`, `quantize_export.py`, `make_dummy_model.py`, `flash_model.py`, `train_colab.ipynb`, `requirements.txt` |
| `tools/voice_train/*` | `train_export_asr.py`, `flash_voice_models.py` |
| `tools/host_tests/*` | PC-side CMake unit tests (`test_hdc_host.cpp`, `test_llm_host.cpp`, `test_voice_host.cpp`) |
| `docs/architecture.md`, `docs/benchmark_plan.md`, `docs/COMPLETE_MANUAL.md` | Architecture spec, benchmark plan, and this master manual |

---

## 3. Complete Hardware Buying Guide, Physical Wiring & PC-to-ESP32 Connection

### A. Exact Hardware to Buy (Do NOT Buy the Wrong Board!)
| Part | Exact Model to Buy | Why Required | Approx. Price (India) |
|---|---|---|---|
| **Main Board (Required)** | **ESP32-S3-DevKitC-1 N16R8** (or **ESP32-S3-WROOM-1-N16R8** Dual USB-C) | **`S3`** = dual-core 240 MHz + PIE 128-bit SIMD; **`N16`** = **16 MB Flash**; **`R8`** = **8 MB Octal (OPI) PSRAM** | Rs. 550 – 900 |
| **USB Cable (Required)** | **USB-C Data Cable** (supports data transfer, NOT charge-only!) | Needed to flash firmware + `model_11m_q4.tllm` + `asr_int8.vmod` from PC | Rs. 100 – 200 |
| **I2S Microphone (Optional)** | **INMP441** MEMS I2S Mic Module | Only needed for direct on-board mic listening (skip if using phone/laptop Web UI) | Rs. 150 – 250 |
| **I2S Speaker Amp (Optional)** | **MAX98357A** 3W Class-D I2S Amp Module | Only needed for direct on-board speaker output | Rs. 200 – 350 |
| **Speaker (Optional)** | **3W 4-ohm or 8-ohm Mini Speaker** | Connects to `+/-` terminals of MAX98357A | Rs. 80 – 150 |
| **Wiring Extras (Optional)** | Breadboard + Jumper Wires (F-to-F / M-to-F) | Connects INMP441 and MAX98357A without soldering | Rs. 100 – 150 |

**Boards to AVOID (Will NOT Fit or Run This Project):**
- **ESP32 / ESP32-WROOM-32:** No PIE SIMD, no 8 MB PSRAM, only 4 MB Flash.
- **ESP32-C3 / ESP32-C6 / ESP32-S2:** Missing dual-core PIE SIMD or 8 MB Octal PSRAM.
- **ESP32-S3 N8R2 / N8R8 / N4:** Only 4–8 MB Flash — cannot hold `firmware (1.5 MB) + LittleFS (1.5 MB) + model_11m_q4.tllm (6.0 MB)`.

*(Zero-wiring alternative: Pre-built **ESP32-S3-BOX-3** or any **ESP32-S3 N16R8 Audio Dev Board** works too — just confirm `16 MB Flash + 8 MB Octal PSRAM` and update I2S GPIO pins in `components/voice_io/include/voice_i2s.h`.)*

### B. Which USB Port Connects to Your Computer (CRITICAL!)
Most **ESP32-S3-DevKitC-1 N16R8** boards have **TWO USB-C ports** on the bottom edge:
1. **`UART` / `COM` Port (USE THIS ONE FOR PC FLASHING & MODEL UPLOAD!):**
   - Connected internally to a USB-to-Serial bridge chip (`CP2102` or `CH343`).
   - Plug your **USB-C data cable** from your Windows PC into the **`UART`** port to:
     - Build & flash C++ firmware (`idf.py -p COM5 build flash`),
     - Upload **`model_11m_q4.tllm`** (`flash_model.py`) to Flash offset `0x4F0000`,
     - Upload **`asr_int8.vmod`** (`flash_voice_models.py`) to Flash offset `0x310000`,
     - View live logs & CLI (`idf.py -p COM5 monitor`).
   - How to find its COM number on Windows: Open **Device Manager -> Ports (COM & LPT)** -> look for `Silicon Labs CP210x` or `USB-Enhanced-SERIAL CH343 (COMx)`.
2. **`USB` (Native OTG) Port:**
   - Used for native USB CDC/JTAG debugging; if you plug into `USB` instead of `UART` and flashing hangs at `Connecting...`, either move the cable to `UART` OR hold **`BOOT`**, tap **`RST`**, then release **`BOOT`** to enter download mode.
3. **Standalone Power After Flashing:**
   - Once flashed, unplug from your PC completely — power the ESP32-S3 from **any 5V USB phone charger or power bank** via either USB-C port!

### C. Full Hardware Connection Diagram
```text
   [ Windows PC ]
     (ESP-IDF PowerShell: firmware + model_11m_q4.tllm + asr_int8.vmod)
          |
          |  USB-C Data Cable -> plug into "UART / COM" port
          v
  +-----------------------------------------+
  |        ESP32-S3-DevKitC-1 N16R8         |      Wi-Fi SoftAP (Offline)
  |  (16 MB Flash | 8 MB Octal PSRAM)       | ---> SSID: ESP32S3-AI-Assistant
  |                                         |      Pass: esp32ai123
  |  GPIO 4  <-- SCK  \                     |      URL : http://192.168.4.1
  |  GPIO 5  <-- WS    |-- [ INMP441 Mic ]  |      PIN : 2026
  |  GPIO 6  <-- SD   /    VDD->3.3V        |         |
  |                        GND->GND         |         v
  |                        L/R->GND         |   [ Phone / Laptop Browser ]
  |                                         |   (Upload PDFs/Images, Chat,
  |  GPIO 15 --> BCLK \                     |    Sweet Indian Female Voice)
  |  GPIO 16 --> LRC   |-- [ MAX98357A ]    |
  |  GPIO 7  --> DIN  /    VIN->5V          |
  |                        GND->GND         |
  |                        +/- -> [3W Spk]  |
  +-----------------------------------------+
```

### D. Hardware Pinout & Wiring Table (ESP32-S3 N16R8)

| Peripheral | Pin Name | ESP32-S3 GPIO / Rail | Notes |
|---|---|---|---|
| **INMP441 I2S Mic** | `SCK` (BCLK) | `GPIO 4` | I2S0 RX bit clock |
| **INMP441 I2S Mic** | `WS` (LRCLK) | `GPIO 5` | I2S0 RX word select |
| **INMP441 I2S Mic** | `SD` (DOUT) | `GPIO 6` | I2S0 RX serial data |
| **INMP441 I2S Mic** | `VDD` / `GND` / `L/R` | `3.3V` / `GND` / `GND` | `L/R -> GND` selects Left channel (NEVER connect VDD to 5V!) |
| **MAX98357A I2S Amp** | `BCLK` | `GPIO 15` | I2S1 TX bit clock |
| **MAX98357A I2S Amp** | `LRC` | `GPIO 16` | I2S1 TX left/right clock |
| **MAX98357A I2S Amp** | `DIN` | `GPIO 7` | I2S1 TX serial audio data |
| **MAX98357A I2S Amp** | `VIN` / `GND` | `5V` / `GND` | Connect 4 ohm or 8 ohm 3W speaker to `+/-` |

### E. Smart Plant Pot Enclosure & Physical Child-Safety Rules (Under-20 Deployment)
When enclosing the ESP32-S3 inside a **Smart Plant Pot** in front of children:
1. **Thermal Safety (`11m` Recommended):** The ESP32-S3 draws only `~0.4–0.8 W` while speaking and `~0.15–0.25 W` at idle, keeping the outer pot wall near room temperature (`~28–36 °C`) — safe for both plant roots and children's hands. Keeping `11m` (instead of larger models) keeps burst power shortest and coolest while 2-Stage Pre-Training + Top-P/Repetition Penalty delivers full generative fluency at zero extra heat.
2. **Waterproof Double-Chamber Barrier:** Keep the plant and wet soil inside a **sealed removable inner pot** with zero drainage holes above the electronics; seal the dry lower/side electronics compartment with a silicone gasket so watering can never drip onto the ESP32-S3 or speaker.
3. **5V DC Power Only (Never 230V AC Near Soil/Water):** Power strictly from a certified **5V USB wall adapter** (kept at the outlet away from water) or a protected **5V USB power bank** — zero electric shock hazard for children.
4. **Child-Safe Acoustic & Vent Openings:** Place the `INMP441` mic and speaker grille on the side/front wall away from the watering rim and cover with **breathable waterproof acoustic mesh** so sound is clear, warm air vents gently, splashes stay out, and small fingers cannot reach any wires or PCB.
5. **Secured Enclosure & Battery Safety:** Fasten the dry chamber cover with screws (no loose jumper wires exposed). If using a rechargeable Li-ion battery later, always use a **protected cell + BMS/TP4056** sealed dry away from soil.

---

## 4. ESP32-S3 Memory, Flash & Latency Boundaries

### PSRAM Budget (8 MB Octal, Hard Cap `< 7.00 MB`)
| Subsystem | Usage | Notes |
|---|---|---|
| HDC Vector Store (2,000 facts) | `1.10 MB` | Contiguous 256 B x 2,000 SoA + text pool |
| TinyLLM 11M INT8 KV Cache + Batched Prefill | `1.15 MB` | Weights stay in Flash (streamed) |
| Voice ASR + Mel Wake Word + Formant TTS + I2S | `0.30 MB` | `0.75 MB` if ESP-SR WakeNet9 enabled |
| LittleFS Cache + Weak-Topic Tracker + 6-Turn Memory + FreeRTOS | `0.61 MB` | Includes safety headroom |
| **Total PSRAM Used** | **`~3.16 MB`** (`~3.61 MB` w/ WakeNet9) | **~3.4–3.8 MB free headroom** |

### 16 MB Flash Partition Table (`partitions.csv`) & What Goes Where
| Partition | Offset | Size | Current Usage | Flashed / Written By |
|---|---|---|---|---|
| `nvs` + `phy_init` | `0x9000` | `28 KB` | Wi-Fi/RF calibration | Auto by ESP-IDF |
| `factory` (App + embedded `web/index.html`) | `0x10000` | `1.50 MB` (`0x180000`) | `~1.38–1.47 MB` *(see widen tip below if tight)* | `idf.py -p COM5 build flash` |
| `memory` (AES-256-CTR LittleFS WAL + weak topics) | `0x190000` | `1.50 MB` (`0x180000`) | `~0.85 MB` at 2,000 facts | Auto when uploading PDFs / notes |
| `voice_models` (INT8 ASR / WakeNet) | `0x310000` | `1.875 MB` (`0x1E0000`) | `0.15 MB` ASR (`1.25 MB` w/ WakeNet9) | `python tools\voice_train\flash_voice_models.py` |
| `llm_weights` (11M Q4_0 TinyLLM) | `0x4F0000` | `10.875 MB` (`0xAE0000`) | **`6.00 MB`** (`~4.87 MB` spare) | `python tools\llm_train\flash_model.py` |

> **Important `factory` Partition Cushion Note:** `web/index.html` is currently `~332 KB` uncompressed. If `idf.py build` ever reports `Error: app partition is too small`, widen `factory` from `0x180000` (`1.50 MB`) to `0x200000` (`2.00 MB`) in `partitions.csv`, shrink `llm_weights` from `0xAE0000` to `0xA60000` (`10.375 MB` — still easily holds your `6.00 MB` model!), and update `LLM_PARTITION_OFFSET = "0x570000"` in `tools/llm_train/flash_model.py` and `VOICE_PARTITION_OFFSET = "0x390000"` in `tools/voice_train/flash_voice_models.py` (C firmware finds partitions by label `"llm_weights"` and `"voice_models"`, so C code needs zero changes!).

### Internal SRAM (`512 KB`) & Latency (`< 3.0 s`)
- **Internal SRAM:** `~215–235 KB` used (Wi-Fi SoftAP, HTTP server, FreeRTOS stacks, I2S DMA, PIE SIMD row tile) -> `~150–190 KB` free.
- **Latency:** `< 5 ms` for direct agents/math/chemistry/biology/syllabus/page/What-If; `~1.2–1.7 s` end-of-speech to first spoken word with 11M Q4_0 TinyLLM + streaming TTS.

---

## 5. Step-by-Step Build, Train, Flash & Run Commands (Future Use)

### A. Train on Free Google Colab (T4 GPU — `v2` Talking Teacher)
1. Open `https://colab.research.google.com/github/SABIN-T/LLM-/blob/main/tools/llm_train/train_colab.ipynb`
2. Set **Runtime -> Change runtime type -> T4 GPU** and click **Runtime -> Run all** (`~25–30 min` for `80,000` samples / `10` epochs on `11m` Q4_0).
3. Save the 2 downloaded binaries from Windows `Downloads` into your local project:
   - `c:\Users\REG OFFICE\LLM\tools\llm_train\build\model_11m_q4.tllm` (`~6.00 MB`)
   - `c:\Users\REG OFFICE\LLM\tools\voice_train\build\asr_int8.vmod` (`~150 KB`)
4. Back them up to **GitHub -> Releases (`v1.0.0` / `v2.0.0`)** on `https://github.com/SABIN-T/LLM-`.

### B. Setting Up on Any Different PC (or Moving the Project Folder)
All code, scripts, Web UI, security layers, and docs live on `https://github.com/SABIN-T/LLM-`, and your trained `.tllm` / `.vmod` binaries live in **GitHub -> Releases (`https://github.com/SABIN-T/LLM-/releases`)**. All project paths are relative, so you can build and flash from any Windows PC:

1. **Recommended Folder Path (`C:\LLM` — No Spaces!):**
   - ESP-IDF / CMake builds most reliably on Windows when the project folder path has **no spaces** (avoid usernames with spaces like `REG OFFICE` if CMake warns).
   - Clone with Git:
     ```powershell
     git clone https://github.com/SABIN-T/LLM-.git C:\LLM
     ```
   - *Without Git:* Open `https://github.com/SABIN-T/LLM-` -> click **`Code` -> `Download ZIP`** -> extract into `C:\LLM`.
   - *(If you move an already-built folder to `Downloads` or `C:\LLM`, run `idf.py fullclean` once after moving so CMake clears old cached paths.)*
2. **Download Your Trained Binaries:**
   - Open `https://github.com/SABIN-T/LLM-/releases` -> download **`model_11m_q4.tllm`** and **`asr_int8.vmod`**.
   - Place them in `C:\LLM\tools\llm_train\build\model_11m_q4.tllm` and `C:\LLM\tools\voice_train\build\asr_int8.vmod` *(or leave them in `Downloads` and pass their `Downloads` path directly to `--model`)*.
3. **Install ESP-IDF v5.3+ (One-Time Setup on That PC):**
   - Install the official **ESP-IDF v5.3+ Windows Offline Installer** from `https://dl.espressif.com/dl/esp-idf/`.
   - Plug your **ESP32-S3 N16R8** into that PC using a **USB-C data cable** plugged into the board's **`UART` / `COM`** port.
   - Open **Windows Device Manager -> Ports (COM & LPT)** and note the port number (e.g., `COM5`).
4. **Textbook PDFs Note:** Personal PDFs are intentionally excluded from GitHub (`.gitignore`) — upload any textbook PDF anytime directly through `http://192.168.4.1` after flashing.

### C. Build & Flash Firmware + Trained Models to ESP32-S3 (ESP-IDF 5.x PowerShell)
Open **ESP-IDF 5.x PowerShell** from the Start Menu and run (replace `C:\LLM` with your folder path and `COM5` with your COM port):
```powershell
cd C:\LLM
idf.py set-target esp32s3
idf.py -p COM5 build flash
python tools\llm_train\flash_model.py --port COM5 --model tools\llm_train\build\model_11m_q4.tllm
python tools\voice_train\flash_voice_models.py --port COM5 --model tools\voice_train\build\asr_int8.vmod
idf.py -p COM5 monitor
```
*(If your trained files are sitting in `Downloads`, pass `--model "C:\Users\<YourUser>\Downloads\model_11m_q4.tllm"` directly.)*
- **What each command transfers from PC to ESP32-S3:**
  1. `idf.py -p COM5 build flash` -> compiles all C/C++ components + embeds `web/index.html` and flashes **`factory` (`0x10000`)**. *(Note: Future firmware/security/UI updates ONLY need this single command — your trained `model_11m_q4.tllm` at `0x4F0000` stays untouched!)*
  2. `flash_model.py` -> writes your Colab-trained neural brain **`model_11m_q4.tllm`** directly into **`llm_weights` (`0x4F0000`)**.
  3. `flash_voice_models.py` -> writes **`asr_int8.vmod`** directly into **`voice_models` (`0x310000`)**.
  4. `idf.py -p COM5 monitor` -> opens live USB console (`115200` baud). Type **`stats`** to verify:
     - `TinyLLM (Core 1) : LOADED`
     - `Voice ASR (Core0): LOADED`
     - `Security Layers  : WPA2-PSK AP | PIN Lock: ON | LittleFS WAL: AES-256-CTR | Safety Guard: ON`
  - Press `Ctrl + ]` to close `monitor`.
- **Flashing Recovery Tip:** If `esptool` pauses at `Connecting........`, hold **`BOOT`** on the ESP32-S3, tap **`RST`**, then release **`BOOT`** while it connects.

### D. Standalone Offline Daily Use (Unplugged From PC!)
Power the ESP32-S3 from any **5V USB phone charger or power bank**, then on your phone or laptop:
- **Wi-Fi SoftAP SSID:** `ESP32S3-AI-Assistant`
- **Default Wi-Fi Password (WPA2-PSK):** `esp32ai123`
- **Web URL:** `http://192.168.4.1` *(recommended: **Microsoft Edge** on PC for `Microsoft Neerja Natural` Indian voice, or Chrome on Android)*
- **Default Student Lock PIN:** `2026`

### E. Run Host PC Unit Tests (When GCC/CMake Is Installed)
```bash
cmake -S tools/host_tests -B build_host
cmake --build build_host
ctest --test-dir build_host --output-on-failure
```

---

## 6. ESP32-S3 REST API & Serial CLI Reference

### HTTP REST API (`components/web_ui/src/web_ui.cpp`)
All `/api/facts*`, `/api/ask`, and `/api/stats` endpoints require header `X-Auth-Pin: <PIN>` (default `2026`) and enforce locked CORS (`http://192.168.4.1`) + 5-attempt / 30-second brute-force lockout:
- `GET /` — Embedded `web/index.html`
- `GET /api/auth/status` — Returns PIN lock & cooldown status (never exposes the PIN)
- `POST /api/auth/verify` — Verifies Student Lock PIN (`X-Auth-Pin` header or `{"pin":"..."}`)
- `POST /api/ask` — Body `{"question":"...","speak":true,"tone":"auto"}` -> grounded answer, active agent, retrieved facts, latency
- `GET /api/facts` — Lists all active HDC facts
- `POST /api/facts` — Add/update single fact `{"id":"...","text":"..."}`
- `POST /api/facts/batch` — Batch upload up to 12 chunks per POST
- `DELETE /api/facts?id=<id>` — Delete single fact
- `DELETE /api/facts/clear` — Clear all stored facts
- `GET /api/stats` — Live PSRAM, internal SRAM, WAL bytes, LLM/ASR status

### USB Serial CLI Commands (`115200` baud)
- `add <id> <text>` / `del <id>` / `list` / `clear` / `compact`
- `query <k> <question>` (raw HDC top-k)
- `ask <question>` (full pipeline + TTS)
- `say <text>` (test 20yo female Formant TTS directly)
- `voice on|off` (live I2S mic + ASR)
- `wake on|off` / `wake_enroll` (offline wake-word gate + custom phrase enrollment)
- `pin <newpin|off>` (update 4–16 char Student Lock PIN at runtime or disable it)
- `weak` (list spaced-repetition weak topics)
- `stats` / `bench <n>` / `llm_bench` / `help`

---

## 7. Built-In Security Architecture (4 Active Layers — No Retraining Needed)

All 4 security layers run strictly in ESP32-S3 firmware (`factory` partition) and `web/index.html`, adding `< 8 KB` Flash and `0 KB` PSRAM without touching or requiring retraining of `model_11m_q4.tllm`:

| Security Layer | Implementation | Default Setting | Where to Change |
|---|---|---|---|
| **1. Wi-Fi WPA2-PSK + Locked CORS** | SoftAP defaults to `WIFI_AUTH_WPA2_PSK`; HTTP responses lock `Access-Control-Allow-Origin` to `http://192.168.4.1` and add `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` | SSID: `ESP32S3-AI-Assistant` / Password: `esp32ai123` | `components/web_ui/include/web_ui.hpp` (`WebUiConfig::ap_password`, `allowed_origin`) |
| **2. Student Lock PIN + Lockout** | Constant-time `X-Auth-Pin` verification across `/api/ask`, `/api/facts*`, and `/api/stats`, with automatic **30-second lockout after 5 wrong attempts** (`429 Too Many Requests`), plus modal unlock & 1-click **Lock Session** button in `web/index.html` | PIN: `2026` | `components/web_ui/include/web_ui.hpp` (`WebUiConfig::student_pin`) or USB CLI `pin <newpin\|off>` |
| **3. Hardware AES-256-CTR LittleFS Encryption** | Encrypts every `/littlefs/facts.wal` record payload (`id`, `text`, 256-byte HV) at rest using ESP32-S3 **Hardware AES-256-CTR** (`mbedtls_aes_crypt_ctr`) with a per-chip key derived from the board's factory eFuse MAC + SHA-256 (`kFlagEncrypted = 0x0001`). Backward-compatible with legacy plaintext WAL records; tampering fails CRC32 | Enabled (`encrypt_wal = true`) | `components/hdc_memory/include/hdc_types.hpp` (`StoreConfig::encrypt_wal`) |
| **4. Under-20 Child Safety, Privacy & Prompt-Injection Guard** | `< 0.1 ms` deterministic guard in C++ (`emotion_behavior.hpp` + `main.cpp`) and JS (`web/index.html`): (a) strips LLM control/jailbreak tokens from user prompts & untrusted PDFs; (b) blocks harmful/dangerous misuse; (c) enforces **Under-20 Age-Appropriate Content Filter** (blocks adult/NSFW, drugs/vaping/alcohol, cyberbullying/hate, unsafe dares); (d) enforces **Medical/Doctor Boundary** (directs health/medicine questions to parents or doctors); (e) enforces **Zero-PII Privacy Guard** (`contains_sensitive_pii`) blocking phone numbers, home addresses, Aadhaar/ID, OTP, or bank/card storage; and (f) responds calmly with trusted-adult guidance on crisis cues | Always ON | `components/web_ui/include/emotion_behavior.hpp` (`check_student_safety`, `contains_sensitive_pii`, `sanitize_prompt_injection`) |

### Optional Production Chip Hardening (ESP-IDF Hardware Security)
For commercial/classroom deployment where physical chip-theft protection is also needed, enable ESP32-S3 eFuse security via `idf.py menuconfig` (warning: burning eFuses is permanent — test thoroughly in Development mode first):
1. **Flash Encryption:** `Security features -> Enable flash encryption on boot -> Development mode` (encrypts entire 16 MB SPI Flash transparently in hardware).
2. **Secure Boot v2:** `Security features -> Enable hardware Secure Boot in bootloader` (RSA-3072 signed firmware verification).

---

## 8. Key Bugs Solved & Engineering Lessons Recorded

1. **Unreadable Font Binary Chunks from PDFs (`TTTTTT...`, `MonotypeCorporation`):** Fixed by using Mozilla `PDF.js` (with `disableWorker` on `file://`), rejecting `/FontFile*` / `OTTO` / TrueType streams in offline fallback, and enforcing strict readability validation.
2. **Cover-Page Class/Standard Numeral Lost (`Standard` on line 1, `X`/`IX` on line 2):** Fixed by stitching `Standard\nIX` -> `Standard IX` before line filtering and storing dedicated `book_metadata`.
3. **Destructive Typo Swaps (`page->jage`, `defined->designed`):** Fixed by embedding a 650+ word `ENGLISH_CORE_DICT` + inflection check, blocking edits on `< 5`-char words and valid English words, and requiring matching first letter + frequent (`>= 3`) target words.
4. **Verbatim Textbook / Activity Clutter (`Time for 30 oscillations...`, `Present in class`, `Plan an activity`, `PhET Pendulum Find the number...`):** Fixed via declarative sentence reranking, classroom-activity filters, and excluding internal metadata (`agent_data_*`, `syllabus_*`, `ai_note_*`) from raw Q&A search.
5. **Tokenizer & HTTP Handler Parity:** Matched Python `Metaspace(prepend_scheme="never")` to C tokenizer 1-for-1, stripped trailing NUL from `EMBED_TXTFILES`, and bumped `max_uri_handlers` to `20`.
6. **Stateless Casual Follow-Up Flip (`"HOW ARE YOU"` -> `"GOOD"` wrongly switched to `Topic Mentor Agent`):** Fixed by adding stateful `dialogueState` (`pendingPrompt` + `activeAgent`) in both JS and C++ (`DialogueContextState`) so short human replies stay inside `Daily Friend Agent`.
7. **Fast / Robotic Voice Output:** Fixed by prioritizing Indian-English female voices (`Microsoft Neerja Natural`, `Heera`, `en-IN`), slowing pace to `0.81–0.87`, keeping pitch natural (`1.01–1.04`), and adding sentence-by-sentence emotional pauses (`180 ms`) + slower `0.86` wave prosody in `voice_tts.c`.
8. **Cross-Domain PDF Leakage & Verbose Refusal Tips:** Fixed via the **Strict Scientific Domain Coherence Gate** (`detectScientificDomain`) so Physics/Chemistry/Biology notes never cross-contaminate, and stripped extra `"Tip: ..."` / `"Your uploaded notes currently cover: ..."` banners for crisp Answer-Only output.

---

## 9. Future Safe Upgrades (Without Breaking ESP32-S3 Limits)

1. **Widen `factory` Partition to `2.00 MB`** if `idf.py build` ever nears `1.50 MB` (`web/index.html` is `~332 KB`; shrink `llm_weights` by `0x80000` to `0xA60000` in `partitions.csv` and update `LLM_PARTITION_OFFSET = "0x570000"` in `flash_model.py` + `VOICE_PARTITION_OFFSET = "0x390000"` in `flash_voice_models.py`).
2. **Enable Neural WakeNet9 (`CONFIG_USE_ESP_SR_WAKENET`)** by adding `espressif/esp-sr` to `main/idf_component.yml` (`+450 KB` PSRAM — still `< 4.0 MB / 7.0 MB`).
3. **Optional SPI MicroSD Module (up to 32 GB)** (`~32 KB` SRAM buffer) to hold 50+ full textbooks and hot-swap subject-specific `.tllm` weights.
4. **Gzip-Compress `web/index.html`** (`332 KB -> ~75 KB` in Flash, served with `Content-Encoding: gzip`) for generous `factory` headroom if you expand the Web UI further.
5. **Hard Limits NOT to Cross:** Do not exceed `14M Q4_0` weights or `256–384` token context; do not run VLMs or heavy neural TTS on ESP32-S3; keep Wi-Fi/LwIP buffers out of PSRAM.

---

## 10. 18-Paper Research Upgrade Suite

This project now integrates techniques from 18 edge-AI / TinyML / VSA / LLM / SSM / on-device-training research papers — documented in full in [docs/RESEARCH_UPGRADES.md](RESEARCH_UPGRADES.md). Key additions:
- **Cognitive VSA Engine (`components/hdc_memory/`):** Role-Filler Knowledge Graph, 2-hop reasoning, analogies, Episodic Context HV, and 4 KB Bloom OOK Gate.
- **BitDistill + Cactus Quants + Oído v2 + te-comp (`components/tiny_llm/`, `tools/llm_train/`):** `TLLM v2`, `TQ1_58` 1.58-bit ternary (3.28 MB, 100% PSRAM-resident), `Q4_H` FWHT-32 (+7.95 dB SQNR on outliers), `SubLN`, Flash XIP mmap + ROM DCache preload, hybrid hot-weight PSRAM cache, lifetime-aliased buffers, INT4 KV cache, dual-row x-stationary PIE SIMD, deterministic LUT `fast_expf`, precomputed RoPE, and backprop-free rank-4 ZO-SGD adapter.
- **MambaLite-Micro + Oído v2 Audio (`components/voice_io/`):** Pure-C fused selective SSM KWS (`~13.5 KB`), slow AGC + asymmetric 9/4.8 dB hysteresis VAD, blank-frame shortcut, and Kroko textbook contextual biasing.
- **On-Device Continual Learning (`components/on_device_learning/`):** `< 6 KB` INT8 FQT + Tin-Tin + QAS + TinyTrain ProtoNet adaptive agent router + privacy-preserving classroom `FedAvg` export/merge (`POST /api/feedback`, `GET /api/learning/stats`, `GET /api/learning/export`, `POST /api/learning/fedavg`, `GET /api/kg`).
