---
name: vana-controller
description: >-
  Autonomous AI diagnostic, bug-hunting, and auto-fix agent for the Vana ESP32-S3
  Physics Voice Assistant training pipeline, dataset, quantization exporter, C runtime,
  browser runtime, and Google Colab notebook. Use whenever auditing model quality,
  investigating noisy or garbled speech, checking training time/OOM risks, or
  verifying a trained .tllm model.
---

# Vana Controller — Autonomous Training & Runtime Quality Agent

**Vana Controller** is the dedicated engineering & QA agent for **Vana** (`c:\Users\sabin\llm`).
It systematically audits all 8 layers of the pipeline, pinpoints exact root causes of noisy speech,
hallucinations, quantization collapse, or Colab failures, and applies verified fixes.

## Quick Runbook

1. **Full 8-Layer Pipeline Audit (no edits):**
   ```powershell
   python tools\vana_controller.py --audit
   ```
2. **Audit + Live Autopsy on a Downloaded `.tllm` Binary:**
   ```powershell
   python tools\vana_controller.py --audit --model C:\Users\sabin\Downloads\model_32m_think_moe_bitnet.tllm
   ```
3. **Auto-Fix Dataset Noise, Prompt-Format Mismatch & Rebuild Colab Zip:**
   ```powershell
   python tools\vana_controller.py --fix
   ```
4. **Full 11-Suite Regression Check:**
   ```powershell
   python tools\verify_research_upgrades.py
   ```

## Root-Cause Taxonomy (What Vana Controller Checks)

| Layer | Bug / Failure Mode | Root Cause | Fix Enforced |
| :--- | :--- | :--- | :--- |
| **1. Quantization** | Gibberish tokens & wrong numbers (`-13.6` -> `10.`) | `tok_embeddings`/`lm_head` smashed to 1.58-bit ternary (`5.8 dB`, 30% zeros) | `FLAG_EMB_Q8` (`Q8_0`, ~38 dB) on `tok_embeddings` & `lm_head`; group-128 QAT in `model.py` |
| **2. Distillation** | Weak/off-topic student answers | Unmasked KL loss over 65% `<|pad|>` tokens + no LR warmup | Strictly mask `kl_logits_loss` to `targets != -100` + 5% linear warmup in `bitdistill.py` |
| **3. Dataset Purity** | Symbol-soup (`whilecOL`, `3ot|pluu`, `WO|put`) | Noisy OCR/PDF lines in `pretrain_physics.txt` & `train.jsonl` | Strict zero-noise filter in `clean_and_enrich_vana_data.py` |
| **4. Prompt Parity** | Model glitches when `"You are Vana..."` is prepended | `85%` of `train.jsonl` lacked persona prefix while inference always sent it | Unify `You are Vana...` persona prefix across `100%` of `train.jsonl` & `val.jsonl` |
| **5. Decoding** | Random token derailment mid-sentence | High sampling temperature (`0.56`) on 32M–43M ternary model | Sharp `T = 0.22` (`0.10` for formulas), `topK = 16`, `topP = 0.82` + Re-Think retry |
| **6. Hardware Caps** | ESP32-S3 N16R8 Flash/PSRAM overflow | Model > `10.375 MB` Flash or > `7.00 MB` PSRAM | `43m_vana_v4` (`39.3M` total / `11.04M` active / `~10.0 MB` Flash / `< 6.5 MB` PSRAM) |
| **7. Colab OOM/Drop** | CUDA OOM or lost hours on disconnect | Oversized batch size or missing checkpoint sync | Measured VRAM batch sizes (`40/40/16/8` on L4) + per-stage Google Drive auto-backup |
| **8. Voice/ASR** | Silent TTS or misheard Physics terms (`quantum` -> `condom`) | Chromium `cancel()+speak()` drop, `file://` mic block, ASR errors | `60 ms` post-cancel delay, local voice preference, `http://localhost:8000`, Physics ASR fixer |

## Hardware & Safety Boundaries (Never Violate)
- **Flash (`llm_weights`):** strictly `<= 10.375 MB` (`0xA60000` conservative / `0xAE0000` partition).
- **PSRAM:** strictly `< 7.00 MB` (`8 MB` Octal PSRAM total).
- **Zero external CDNs & zero emojis** in `web/index.html` and training data.
- **Backward compatibility:** Old `TLLM v1 / v2 / v3` models must always remain loadable.
