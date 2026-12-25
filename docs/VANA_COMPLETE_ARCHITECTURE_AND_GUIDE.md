# Vana — Complete Neural Network, Dataset, Agent Studio & ESP32-S3 Master Documentation

> **Repository:** https://github.com/SABIN-T/LLM-  
> **Target Hardware:** ESP32-S3-DevKitC-1 N16R8 (`240 MHz` dual-core Xtensa LX7 + PIE SIMD, `16 MB` QIO Flash, `8 MB` Octal PSRAM, `512 KB` internal SRAM) + Any Offline Browser (`web/index.html`)

---

## 1. Yes — Vana Is a Real Deep Neural Network (Trained From Scratch in PyTorch)

Vana is **not** a rule-based bot or cloud API wrapper. At its core is **`43m_vana_v4`**, a custom **39.41M-parameter Deep-Thinking Sparse Mixture-of-Experts (MoE) 1.58-bit BitNet Transformer Neural Network** trained from scratch in PyTorch and exported into a compact **`~9.86 MB`** binary (`.tllm`, strictly inside the `10.375 MB` ESP32-S3 Flash cap).

### Neural Network Architecture Breakdown (`tools/llm_train/model.py`)

| Layer / Mechanism | Specification in `43m_vana_v4` | Why It Matters |
| :--- | :--- | :--- |
| **Token Embeddings & LM Head** | Custom BPE tokenizer (`vocab_size=4096`), **Lossless `Q8_0`** (`FLAG_EMB_Q8 = 1 << 10`) | Preserves exact word/symbol identities (prevents ternary embedding collapse). |
| **Normalization** | **RMSNorm** + **SubLN** (`BitNet b1.58`) | Stabilizes low-bit ternary gradients and activations. |
| **Positional Encoding** | **RoPE** (Rotary Positional Embeddings, `max_seq_len=512`) | Clean relative position attention across multi-step Physics derivations. |
| **Attention** | **Grouped-Query Attention (GQA)** + **QK-Norm** + **Logit Softcapping (`30.0`)** | Cuts KV cache RAM by 2×–4× and prevents attention logit spikes. |
| **Sparse Mixture-of-Experts (MoE)** | **8 Experts** (`top-2` router per token) → `39.41M` total / **`11.10M` active** | Gives 40M-class Physics knowledge at 11M-class speed (`~5–7 tok/s` on ESP32-S3). |
| **Deep Recursive Thinking (RRT LoRA)** | **4 physical layers × 3 loops = 12 effective deep layers**, with per-loop **RRT LoRA** adapters | Gives 12-layer reasoning depth without paying 12 layers of Flash memory. |
| **Mixture-of-Recursions (MoR)** | Dynamic per-token early-exit gate | Skips redundant loops on easy filler words while spending full depth on Physics math. |
| **Weight Quantization (`TQ1_0`)** | **5-trit packed ternary (`{-1, 0, +1}`)** with group-128 absmean scaling (`28 B / 128 weights` = `1.75 bits/weight`) | Compresses a `~160 MB` neural network down to **`~9.86 MB`** with exact QAT parity. |

---

## 2. The 4-Stage Neural Network Training Pipeline (`train_colab.ipynb` & `train_kaggle.ipynb`)

| Stage | Script | Model | What the Neural Network Learns |
| :---: | :--- | :--- | :--- |
| **Stage 1: Pretraining** | `pretrain_english.py` | `teacher_40m` (full precision, ~160 MB) | Raw Physics textbook vocabulary, equations, laws, and spoken English fluency from `pretrain_physics.txt` (`46,672+` clean lines). |
| **Stage 2: Spoken SFT** | `train.py` (`8 epochs`) | `teacher_40m` | `<think>...</think>` internal reasoning + warm Physics Teacher delivery (`33,081` pure teacher-grade rows) + Nougat 10% anti-repetition perturbation. |
| **Stage 3: BitDistill** | `bitdistill.py` (`8 epochs`) | `teacher_40m` → `43m_vana_v4` (ternary QAT) | **Teacher → Student brain transfer:** transfers the 160 MB Teacher's exact answer-token probability distribution (masked KL loss `targets != -100` + 5% warmup) into the `9.86 MB` 1.58-bit Student. |
| **Stage 4: SimPO + NLL** | `rl_think_align.py` (`600 steps`) | `43m_vana_v4` | Reference-free preference alignment with **`sft_weight = 0.5`** fluency anchor; penalizes false refusals, repetition loops, and garble. |
| **Export & Autopsy** | `quantize_export.py` | `model_43m_vana_v4.tllm` | Packs lossless `Q8_0` embeddings + 5-trit `TQ1_0` weights, asserts `<= 10.375 MB`, backs up `.tllm` + `.pt` to Google Drive, and runs live 5-question evaluation. |
| **Tier 2 Continual Update** | Cell 6 (`~3 min`) | `43m_vana_v4_simpo.pt` | Fast incremental learning from `vana_self_learn.jsonl` + clean replay (no full retrain needed!). |

### Training Hardware Support (Auto-Tuned)
- **Google Colab (`train_colab.ipynb`):** Auto-detects **G4 (96 GB) / H100 (80 GB)**, **A100 (40 GB)**, **L4 (24 GB)**, and **T4 (15 GB)**; `USE_DRIVE = True` by default; auto-clears stale local checkpoints when `DATA_HASH` changes; auto-resumes from `MyDrive/physics_training_data/checkpoints_<hash>/` after Wi-Fi drops.
- **Free Kaggle GPU (`train_kaggle.ipynb`):** Runs free on **GPU T4 x2** / **P100** (30 hrs/week, 12-hour background sessions) with persistent `/kaggle/working/vana_checkpoints/`.

---

## 3. Frontier Data Engineering Stack (Phi + LIMA + LearnLM + DataTrove + NeMo Curator)

Vana's dataset (`33,081` pure teacher-grade SFT rows + `46,672+` clean pretrain lines, `0` garbled rows, **`0.00%` DataTrove/NeMo flags**) is curated using the exact principles from frontier AI labs:

1. **Meta LIMA (*Less Is More for Alignment*):** Broad raw textbook knowledge lives in Stage 1 `pretrain_physics.txt`; Stage 2–4 SFT (`train.jsonl`) contains ONLY self-contained, warm, spoken Physics Teacher explanations.
2. **Microsoft Phi-1/2/3 (*Textbooks Are All You Need*):** Zero PDF figure captions (`Figure 1.2`), zero equation numbers (`(12.23)`), zero broken fragments, zero meaningless stubs.
3. **Google DeepMind LearnLM (*Pedagogical Alignment*):** Warm hook → physical intuition → clean spoken formula → takeaway, across `Student / Degree / PhD / Professor` levels.
4. **HuggingFace DataTrove (`tools/vana_curator_filters.py`):** `GopherQualityFilter` (mean word length `[3, 10]`, `>= 80%` alphabetic words, `>= 2` stop words) + `GopherRepetitionFilter` (Table A1 2–8 gram repetition limits).
5. **NVIDIA NeMo Curator (`tools/vana_curator_filters.py`):** `NumbersFilter` (`<= 15%` digits), `UrlsFilter`, `NonAlphaNumericFilter`, plus **4-band × 4-row MinHash LSH** near-deduplication.

### Physics Curriculum Covered
- **School Foundation:** Official NCERT Classes 4–12 Science/EVS/Physics (`129` chapter PDFs) + Kerala SCERT Classes 8–12 Physics.
- **Competitive Exams:** JEE Main/Advanced, NEET, GATE, JEST, TIFR, IIT JAM, Eduniti formula sheets, and step-by-step worked numericals.
- **University & M.Sc. / CSIR-NET:** Young & Freedman *University Physics*, Griffiths *Electrodynamics* & *Quantum Mechanics*, Zettili *Quantum Mechanics*, Aruldhas *500 QM Problems*, Solid-State Band Theory (Bloch's theorem, Brillouin zones, BCS superconductivity), Statistical Mechanics (Ensembles, Fermi-Dirac, Bose-Einstein Condensation, Ising model), Mathematical Physics (Legendre, Bessel, Hermite/Laguerre, Green's functions, Residues, Noether's theorem), Fluid Mechanics, Lab Instruments, Relativity, and 3D Physics Thought-Experiments.

---

## 4. Hybrid On-Device Runtime & Voice Assistant (`web/index.html` + `components/`)

1. **`BrowserTinyLlm` & ESP32-S3 C Runtime (`components/tiny_llm/`):** Exact `TLLM v3+` `TQ1_0` + `Q8_0` Embedding + RRT LoRA + MoR inference engine (`0` tokenizer mismatches, `>95–99.7%` logit parity with PyTorch).
2. **2,048-bit Hyperdimensional Computing (HDC) Memory (`components/hdc_memory/`):** Zero-training offline note storage (upload any PDF in Settings) + 20-turn episodic study memory.
3. **Deterministic Symbolic & Physics Engines:**
   - **Live 3D Physics Thought-Experiment Mode:** Interactive 3D $\mathbf{v} \times \mathbf{B}$ cross products, cyclotron radius scaling, charge reversal, and 3D box scaling.
   - **Symbolic Calculus & 2×2 Matrix Solver:** Derivatives, Simpson definite integrals, 2×2 eigenvalues/trace/determinant, quadratic roots, and multi-topic Physics numericals.
4. **Full-Duplex Physics Teacher Voice UI (`web/index.html` + `start_vana.bat`):**
   - Single-utterance `SpeechRecognition` (`continuous=false`) + Physics ASR term corrector + live `You:` / `Vana:` subtitles + Keyboard toggle.
   - **Physics Teacher Voice Prosody:** Natural Neural voice preference (`Microsoft Neerja Natural`), sentence-by-sentence breathing pauses (`150–210 ms`), calm slower formula pacing (`0.91×`), and warm hook lift.
   - Natural human barge-in (`"no no"`, `"wait"`, `"stop"`, `"continue"` + mid-sentence build-on context) and Re-Think coherence guard.

---

## 5. The 7-Agent Autonomous Vana Studio (`.agents/skills/` & `tools/`)

| Agent | Command | Purpose |
| :--- | :--- | :--- |
| **1. `vana-data-harvester`** | `python tools/vana_data_harvester.py --path <pdf/dir> --url <url> --image <img> --sync-drive` | Reads PDFs, websites, articles, images/OCR → applies DataTrove + NeMo Curator + MinHash LSH + Phi/LearnLM multi-phrasing → updates dataset & syncs Drive. |
| **2. `vana-controller`** | `python tools/vana_controller.py --audit [--fix] [--model file.tllm]` | 8-layer pipeline audit, auto-healer, and live `.tllm` binary autopsy. |
| **3. `vana-step-verifier`** | `python tools/vana_step_verifier.py [--model file.tllm]` | Executive **7-Phase GO/NO-GO Gate** across Dataset, Boundary, PyTorch↔JS Parity, C Runtime, Voice UI, Colab/Kaggle AST, and Binary/Git hygiene. |
| **4. `vana-physics-examiner`** | `python tools/vana_physics_examiner.py --model file.tllm` | Live **Direct + Rephrased Physics Exam** via Node.js (`BrowserTinyLlm`) across all Physics domains. |
| **5. `vana-esp32-deployer`** | `python tools/vana_esp32_deployer.py --check \| --flash --port COM5 --model file.tllm` | ESP32-S3 N16R8 pre-flight (`sdkconfig.defaults`, `partitions.csv`, COM ports, `.tllm` header) and 1-command build + flash. |
| **6. `vana-voice-tuner`** | `python tools/vana_voice_tuner.py --audit \| --preset teacher_warm` | Audits & tunes Physics Teacher prosody, scientist pronunciation lexicon (*de Broglie, Poiseuille, Weizsäcker, Cauchy, Fourier, Noether*), and guides Kokoro-82M / Pocket-TTS / Sherpa-ONNX / ESP-SR. |
| **7. `token-optimizer`** | `python tools/token_optimizer.py --mode cli\|toon\|text` | Cuts token usage by 30%–85% for Claude, Gemini & Antigravity (RTK-style CLI log compression, TOON JSON serialization, LLMLingua-style prompt trimming) + Vana's built-in `compressFactForCtx()` & pinned KV prefix cache. |

---

## 6. ESP32-S3 N16R8 Hardware Budget & Flashing Summary

| Resource | Hard Limit | Vana v4 Usage |
| :--- | :---: | :---: |
| **Flash (`16 MB` QIO @ 80 MHz)** | `<= 10.375 MB` (`llm_weights = 10.88 MB`) | **`~9.86 MB`** (`model_43m_vana_v4.tllm`) |
| **Octal PSRAM (`8 MB` @ 80 MHz)** | `< 7.00 MB` | **`~4.47 MB`** |
| **Internal SRAM (`512 KB`)** | `<= 512 KB` | **`~215–235 KB`** (`~40 KB` freed via `BT=n` + Wi-Fi IRAM off, `30s` WDT) |
| **Wiring** | `INMP441` Mic (`GPIO 4/5/6`), `MAX98357A` Amp (`GPIO 15/16/7`) | USB-C data cable in **`UART`** port |
