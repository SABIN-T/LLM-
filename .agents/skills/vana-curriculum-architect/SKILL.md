---
name: vana-curriculum-architect
description: Enforces Vana's exact 6-stage scientific dataset pipeline whenever new Physics or STEM data is added — merging core packs, live India/Global Physics harvesting (SciQ, Wikipedia, arXiv), stripping robotic boilerplate, ftfy/pylatexenc repair, DataTrove+NeMo filtering (0.00% flags, 0 duplicates), 4-tier Fast-Learning Curriculum + Length-Bucket ordering, zip rebuild, Drive sync, and 7/7 GO verification. Use every time new training data is added before Colab/Kaggle training or Tier 2 Polish.
---

# Vana Curriculum Architect

Whenever you add new PDFs, notes, self-learning logs, or web research to Vana, always run the pipeline in this **exact 6-stage order** so the neural network learns faster with zero duplicates and zero noise:

1. **Merge Core Packs (+ optional live web harvest):** Symbols/CODATA, 1,000 Fundamental Physics Q&As, Logic/STEM pack, and optional `--harvest-web` (SciQ Physics + India/Global Wikipedia + arXiv).
2. **Preprocess & De-Robotize:** Strip robotic openers/closers, emojis, and stray LaTeX delimiters.
3. **Scientific LM Repair:** `ftfy` encoding fix + `pylatexenc` spoken Physics teacher math.
4. **DataTrove + NeMo Curator Filter & Exact Dedup:** Enforce `0` duplicates and `0.00%` quality flags.
5. **4-Tier Curriculum + Length-Bucket Ordering:**
   - **Tier 1:** Foundations, Greek symbols, NIST CODATA constants
   - **Tier 2:** School / NCERT / SCERT / SciQ Physics
   - **Tier 3:** JEE / NEET / B.Sc. / India & Global Physics pioneers & laws
   - **Tier 4:** M.Sc. / CSIR-NET / MIT / arXiv Research
   - Length-sorted inside each tier to cut dynamic-padding waste in `train.py` & `bitdistill.py`.
6. **Zip Rebuild, 7/7 GO Gate & Drive Sync:** Verify CRC + `vana_step_verifier.py` (`7/7 GO`) + sync `colab_physics_data.zip` and `vana_self_learn.jsonl` to Google Drive.

## Commands
```powershell
# Check if current dataset follows strict 4-tier curriculum order with 0 duplicates
python tools/vana_curriculum_pipeline.py --check

# Run full 6-stage order on existing + newly added local data
python tools/vana_curriculum_pipeline.py --run

# Run full 6-stage order + refresh live India/Global web data + sync to Google Drive
python tools/vana_curriculum_pipeline.py --run --harvest-web --sync-drive
```
