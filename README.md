# Vana — Offline Talking Physics AI Mentor for ESP32-S3 N16R8 & Browser

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SABIN-T/LLM-/blob/main/tools/llm_train/train_colab.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/SABIN-T/LLM-/blob/main/tools/llm_train/train_kaggle.ipynb)

**Vana** is a 100% offline, full-duplex talking **Physics Teacher AI** (Class 1–12 NCERT & Kerala SCERT → JEE/NEET → B.Sc. Calicut University / IIT → M.Sc./CSIR-NET/MIT foundations) powered by a custom **`39.41M` Sparse MoE 1.58-bit BitNet Neural Network (`43m_vana_v4`, `~9.86 MB`)** engineered strictly inside the **ESP32-S3 N16R8** hardware boundary (`<= 10.375 MB` Flash, `< 7.00 MB` Octal PSRAM, `<= 512 KB` internal SRAM) — with zero cloud APIs and zero subscription costs.

---

## Highlights & Architecture

### 1. Custom Deep Neural Network (`43m_vana_v4` — `~9.86 MB` Flash)
- **Sparse Mixture-of-Experts (MoE) BitNet Transformer:** `39.41M` total parameters / **`11.10M` active per token** (`8` experts, top-2 router).
- **12 Effective Deep Layers in 4 Physical Layers:** 3-loop **Relaxed Recursive Transformer (RRT LoRA)** + **Mixture-of-Recursions (MoR)** early-exit token skip + **Grouped-Query Attention (GQA)** + **QK-Norm** + **Logit Softcapping (`30.0`)** + **SubLN**.
- **Lossless `Q8_0` Embeddings + 5-Trit `TQ1_0` (`1.75 bits/weight`):** Compresses a `~160 MB` neural network down to **`~9.86 MB`** with exact PyTorch ↔ Browser ↔ ESP32-S3 parity (`0` tokenizer mismatches).
- **Token & Context Efficiency:** Pinned System-Prompt KV cache (`pinSystemPrompt`), `compressFactForCtx()` prompt compactor, **MFlashKV** sparse INT4 KV pool, and **Nougat** repetition loop guard.

### 2. 4-Stage Neural Network Training Pipeline (Colab & Free Kaggle)
1. **Stage 1 — Local Physics Pretraining (`pretrain_english.py`):** Builds `teacher_40m` on `48,620+` clean Physics textbook prose lines.
2. **Stage 2 — `<think>` + Physics Teacher SFT (`train.py`, `8 epochs`):** Trains warm spoken teaching across `Student / Degree / PhD / Professor` levels with Nougat 10% anti-repetition.
3. **Stage 3 — BitDistill (`bitdistill.py`, `8 epochs`):** Transfers the `160 MB` Teacher's exact answer-token probability distribution (masked KL + 5% warmup) into the `9.86 MB` ternary `43m_vana_v4` Student.
4. **Stage 4 — SimPO + NLL Anchor (`rl_think_align.py`, `600 steps`):** Reference-free preference alignment (`sft_weight = 0.5`) that eliminates false refusals, typos, and repetition loops.
5. **Tier 2 Fast 3-Minute Continual Learning (Cell 6):** Incrementally teaches Vana new notes/corrections from `vana_self_learn.jsonl` without a full retrain.

### 3. Frontier Data Engineering (`33,181` Pure Teacher-Grade Rows, `0` Garbled, `0.00%` Flags)
Curated with **Microsoft Phi + Meta LIMA + DeepMind LearnLM + HuggingFace DataTrove (Gopher Quality & Repetition) + NVIDIA NeMo Curator (Numbers/URL/Symbol) + 4-Band MinHash LSH Deduplication**:
- **Kerala SCERT (Classes 1–12) & Official NCERT (Classes 4–12, `129` chapter PDFs)**
- **IIT JEE / NEET / GATE / JEST / TIFR / IIT JAM + Worked Step-by-Step Numericals**
- **University of Calicut (B.Sc. & M.Sc.) + MIT Physics (8.01 – 8.962) Master Equations**
- **University & Graduate Textbooks:** Young & Freedman *University Physics*, Griffiths *Electrodynamics* & *Quantum Mechanics*, Zettili, Aruldhas *500 QM Problems*, Huang, Krane, Solid-State Band Theory (Bloch, Brillouin, BCS), Statistical Mechanics (Fermi-Dirac, BEC, Ising), Mathematical Physics (Legendre, Bessel, Green's functions, Residues, Noether's theorem), and **Interactive 3D Physics Simulations**.

### 4. Pure Full-Duplex Voice Orb & Hybrid On-Device Intelligence (`web/index.html`)
- **Zero external CDNs, single-file `~148 KB` offline Voice UI** (launch with 1-click **`start_vana.bat`** at `http://localhost:8000`).
- **Physics Teacher Voice Prosody:** Prioritizes Natural Neural voices (`Microsoft Neerja Natural` in Edge / Chrome voices), sentence-by-sentence breathing pauses, slower deliberate formula pacing, and a **Physics Scientist Pronunciation Lexicon** (*de Broglie, Poiseuille, Weizsäcker, Cauchy, Fourier, Noether, Brillouin*).
- **Natural Barge-In & Live Subtitles:** Say `"no no"`, `"wait"`, `"stop"`, or `"continue"` mid-sentence; includes single-utterance ASR (`continuous=false`), Physics ASR term fixer, and a Keyboard toggle.
- **Deterministic Offline Tools:** 2,048-bit **HDC** offline PDF memory + 20-turn episodic memory, **Live 3D Physics Thought-Experiment Mode** ($\mathbf{v}\times\mathbf{B}$, cyclotron orbits, 3D boxes), and **Symbolic Calculus & 2×2 Matrix Solver**.

### 5. Autonomous 7-Agent Vana Studio (`.agents/skills/` & `tools/`)
| Agent | Engine | Purpose |
| :--- | :--- | :--- |
| **`vana-data-harvester`** | `tools/vana_data_harvester.py` | Ingests PDFs, websites, articles, images/OCR → DataTrove + NeMo Curator + MinHash LSH + Phi/LearnLM → syncs Drive. |
| **`vana-controller`** | `tools/vana_controller.py` | 8-layer pipeline audit, `--fix` auto-healer, and live `.tllm` binary autopsy. |
| **`vana-step-verifier`** | `tools/vana_step_verifier.py` | Executive **7-Phase GO/NO-GO Gate** across Dataset, Boundary, PyTorch↔JS Parity, C Runtime, Voice UI, Notebooks & Binary. |
| **`vana-physics-examiner`** | `tools/vana_physics_examiner.py` | Runs a live Direct + Rephrased Physics Exam directly against any `.tllm` binary via Node.js. |
| **`vana-esp32-deployer`** | `tools/vana_esp32_deployer.py` | Pre-flight checks `sdkconfig.defaults`, `partitions.csv`, COM ports, `.tllm` header + 1-command ESP32-S3 flash. |
| **`vana-voice-tuner`** | `tools/vana_voice_tuner.py` | Tunes Teacher prosody, pronunciation lexicon, and guides Kokoro-82M / Pocket-TTS / Sherpa-ONNX / ESP-SR. |
| **`token-optimizer`** | `tools/token_optimizer.py` | RTK-style CLI log compressor, TOON JSON serializer, and LLMLingua-style prompt trimmer (30%–85% token savings). |

---

## ESP32-S3 N16R8 Hardware Budget & Wiring

| Resource | Hard Limit | Vana v4 Usage |
| :--- | :---: | :---: |
| **Flash (`16 MB` QIO @ 80 MHz)** | `<= 10.375 MB` (`llm_weights = 10.88 MB`) | **`~9.86 MB`** (`model_43m_vana_v4.tllm`) |
| **Octal PSRAM (`8 MB` @ 80 MHz)** | `< 7.00 MB` | **`~4.47 MB`** |
| **Internal SRAM (`512 KB`)** | `<= 512 KB` | **`~215–235 KB`** (`BT=n` + Wi-Fi IRAM off, `30s` WDT) |
| **Required Board** | **ESP32-S3-DevKitC-1 N16R8** (`16 MB Flash` + `8 MB Octal PSRAM`) | Plug USB-C data cable into **`UART`** port |

| Optional Standalone Audio Module | Pin | ESP32-S3 GPIO |
| :--- | :--- | :--- |
| **INMP441 I2S Mic** | SCK / WS / SD / VDD / GND+L-R | GPIO 4 / GPIO 5 / GPIO 6 / 3.3V / GND |
| **MAX98357A I2S Amp** | BCLK / LRC / DIN / VIN / GND | GPIO 15 / GPIO 16 / GPIO 7 / 5V / GND |

---

## Quick Start

### 1. Talk to Vana Immediately on Your PC (Offline)
Double-click **`start_vana.bat`** (opens `http://localhost:8000` — best in **Microsoft Edge** for `Microsoft Neerja Natural` voice), click **Settings (⚙)**, load your **`model_43m_vana_v4.tllm`**, and tap the Orb!

### 2. Train on Google Colab or Free Kaggle GPU
- **Google Colab (A100-80GB / G4 / A100-40GB / L4 / T4):** Click **Open In Colab** above → **Runtime → Run all**. Auto-mounts Google Drive (`MyDrive/physics_training_data/`), auto-tunes batch sizes for your GPU, auto-clears stale checkpoints on new datasets, and backs up every completed stage + final `.tllm` & `.pt` to Drive.
- **Free Kaggle GPU (30 hrs/week FREE, 12-hr sessions):** Click **Open In Kaggle** above → enable **Accelerator: GPU T4 x2**, **Internet: ON**, **Persistence: Files only** → attach `colab_physics_data.zip` via **+ Add Input** → click **Run All**.

### 3. Build & Flash to ESP32-S3 N16R8 (ESP-IDF v5.3+ PowerShell)
```powershell
python tools/vana_esp32_deployer.py --check --model path/to/model_43m_vana_v4.tllm
python tools/vana_esp32_deployer.py --flash --port COM5 --model path/to/model_43m_vana_v4.tllm
```
Then join Wi-Fi **`ESP32S3-AI-Assistant`** (password: **`esp32ai123`**), open **`http://192.168.4.1`**, and unlock with PIN **`2026`**.

---

## Full Documentation
- [docs/VANA_COMPLETE_ARCHITECTURE_AND_GUIDE.md](docs/VANA_COMPLETE_ARCHITECTURE_AND_GUIDE.md) — Complete Vana v4 Neural Network, Dataset, 7-Agent Studio & Hardware Master Guide
- [docs/COMPLETE_MANUAL.md](docs/COMPLETE_MANUAL.md) — Security, LittleFS WAL & Operational Reference Manual
- [docs/RESEARCH_UPGRADES.md](docs/RESEARCH_UPGRADES.md) — 24-Paper Edge-LLM Research Suite
- [docs/architecture.md](docs/architecture.md) & [docs/benchmark_plan.md](docs/benchmark_plan.md)
