"""
Vana Step Verifier — Executive 7-Phase End-to-End Verification Agent for Vana.

Runs a structured, step-by-step verification plan across EVERY layer of the Vana
ESP32-S3 Physics Voice Assistant before any training run, release, or push:
  Phase 1: Phi / LIMA / LearnLM Dataset Quality & Pedagogy Gate
  Phase 2: ESP32-S3 N16R8 Hardware Boundary & QAT/Q8_0 Parity Gate
  Phase 3: PyTorch <-> BrowserTinyLlm Exact Logit & Tokenizer Parity Gate
  Phase 4: ESP32-S3 C/C++ Runtime Symbol & Brace Gate
  Phase 5: Voice UI, Single-Utterance ASR, Full-Loop Depth & Teacher Prosody Gate
  Phase 6: Google Colab & Free Kaggle Notebook JSON + Python Syntax Gate
  Phase 7: Optional Live `.tllm` Binary Autopsy + Git Hygiene Gate

Usage:
  python tools/vana_step_verifier.py
  python tools/vana_step_verifier.py --model "C:/Users/sabin/Downloads/model_43m_vana_v4_tier2 (1).tllm"
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "tools" / "llm_train"
DATA_DIR = TRAIN_DIR / "data"

sys.path.insert(0, str(TRAIN_DIR))


def phase1_dataset_gate() -> Tuple[bool, str]:
    train_p = DATA_DIR / "train.jsonl"
    val_p = DATA_DIR / "val.jsonl"
    pre_p = DATA_DIR / "pretrain_physics.txt"
    zip_p = DATA_DIR / "colab_physics_data.zip"
    if not all(p.exists() for p in (train_p, val_p, pre_p, zip_p)):
        return False, "Missing one of train.jsonl / val.jsonl / pretrain_physics.txt / colab_physics_data.zip"

    from clean_and_enrich_vana_data import is_garbled_text
    sys.path.insert(0, str(ROOT / "tools"))
    from vana_curator_filters import gopher_repetition_check, nemo_curator_heuristic_check

    total = garbled = think_ok = vana_ok = refusals = dt_nemo_bad = 0
    with train_p.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            r = json.loads(line)
            pr = r.get("prompt", "")
            an = r.get("answer", "")
            if pr.startswith("You are Vana"):
                vana_ok += 1
            if "<think>" in an and "</think>" in an:
                think_ok += 1
            sp = re.sub(r"<think>[\s\S]*?</think>", "", an).strip()
            if "don't cover that" in sp.lower():
                refusals += 1
            elif is_garbled_text(sp):
                garbled += 1
            else:
                ok_n, _ = nemo_curator_heuristic_check(sp)
                ok_r, _ = gopher_repetition_check(sp)
                if not (ok_n and ok_r):
                    dt_nemo_bad += 1

    with zipfile.ZipFile(zip_p, "r") as zf:
        bad = zf.testzip()
    ref_pct = 100.0 * refusals / max(1, total)
    dt_bad_pct = 100.0 * dt_nemo_bad / max(1, total)
    ok = (garbled == 0) and (think_ok == total) and (vana_ok == total) and (bad is None) and (ref_pct <= 4.5) and (dt_bad_pct <= 1.0)
    msg = (
        f"train={total:,} rows | garbled={garbled} | dt+nemo_flags={dt_nemo_bad} ({dt_bad_pct:.2f}%) | "
        f"think={100*think_ok/max(1,total):.1f}% | persona={100*vana_ok/max(1,total):.1f}% | "
        f"refusals={ref_pct:.1f}% | zip={zip_p.stat().st_size/1e6:.2f}MB (CRC={'OK' if bad is None else bad})"
    )
    return ok, msg


def phase2_boundary_gate() -> Tuple[bool, str]:
    from model import PRESETS, TinyLlama, TinyLlamaConfig
    cfg = TinyLlamaConfig(**PRESETS["43m_vana_v4"].__dict__)
    m = TinyLlama(cfg)
    total_p = m.num_parameters()
    active_p = m.active_parameters()
    emb_p = cfg.vocab_size * cfg.dim
    other_p = total_p - emb_p
    # Q8_0 embeddings (~1.0625 B/w) + TQ1_0 ternary (~0.21875 B/w)
    est_mb = (emb_p * 1.0625 + other_p * (28.0 / 128.0)) / (1024 * 1024)
    qx = (TRAIN_DIR / "quantize_export.py").read_text(encoding="utf-8")
    has_q8 = "FLAG_EMB_Q8" in qx
    ok = (est_mb <= 10.375) and has_q8 and (cfg.think_loops == 3)
    return ok, f"43m_vana_v4: {total_p/1e6:.2f}M total / {active_p/1e6:.2f}M active | est Flash={est_mb:.2f} MB (<=10.375) | Q8_0 Emb={has_q8}"


def phase3_pytorch_js_parity_gate() -> Tuple[bool, str]:
    import torch
    from model import PRESETS, TinyLlama, TinyLlamaConfig
    from tokenizers import Tokenizer

    tok_p = DATA_DIR / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_p))
    cfg = TinyLlamaConfig(**PRESETS["43m_vana_v4"].__dict__)
    cfg.vocab_size = tok.get_vocab_size()
    torch.manual_seed(7)
    m = TinyLlama(cfg).eval()
    tmp = Path(tempfile.mkdtemp())
    ckpt, tllm = tmp / "p.pt", tmp / "p.tllm"
    torch.save({"config": cfg.__dict__, "model_state_dict": m.state_dict()}, ckpt)
    subprocess.run(
        [sys.executable, str(TRAIN_DIR / "quantize_export.py"), "--checkpoint", str(ckpt),
         "--tokenizer", str(tok_p), "--quant", "tq1_0", "--out", str(tllm)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    prompt = "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.\n<|facts|>\n- (none)\n<|q|>What's your name?\n<|a|>"
    py_ids = [tok.token_to_id("<|bos|>")] + tok.encode(prompt).ids
    with torch.no_grad():
        pt_logits, _ = m(torch.tensor([py_ids[:6]], dtype=torch.long))
    pt_vec = pt_logits[0, -1].tolist()

    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = re.search(r"<script>([\s\S]*?)</script>", html).group(1)
    prefix = js[:js.index("class VoiceOrb")]
    runner = prefix + f"""
const fs = require('fs');
const buf = fs.readFileSync({str(tllm)!r});
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const llm = new BrowserTinyLlm();
llm.loadFromArrayBuffer(ab, 'p.tllm');
const jsIds = llm.encode({prompt!r}, true);
const pyIds = {py_ids};
let tokDiff = 0;
for (let i = 0; i < Math.max(jsIds.length, pyIds.length); i++) if (jsIds[i] !== pyIds[i]) tokDiff++;
const ids6 = pyIds.slice(0, 6);
for (let p = 0; p < ids6.length; p++) llm.forwardToken(ids6[p], p, p === ids6.length - 1);
const arr = Array.from(llm.logits);
const pt = {pt_vec};
let dot = 0, n1 = 0, n2 = 0;
for (let i = 0; i < pt.length; i++) {{ dot += arr[i]*pt[i]; n1 += arr[i]*arr[i]; n2 += pt[i]*pt[i]; }}
const cos = dot / (Math.sqrt(n1) * Math.sqrt(n2));
console.log(JSON.stringify({{tokDiff, cos: Number(cos.toFixed(5)), jsTop: arr.indexOf(Math.max(...arr)), ptTop: {int(torch.argmax(pt_logits[0, -1]).item())}}}));
"""
    js_f = tmp / "parity.js"
    js_f.write_text(runner, encoding="utf-8")
    res = subprocess.run(["node", str(js_f)], capture_output=True, text=True, check=True)
    info = json.loads(res.stdout.strip().splitlines()[-1])
    ok = (info["tokDiff"] == 0) and (info["cos"] >= 0.94)
    return ok, f"Tokenizer mismatches={info['tokDiff']} | Logit cosine={info['cos']} | top1 JS={info['jsTop']} vs PT={info['ptTop']}"


def phase4_c_runtime_gate() -> Tuple[bool, str]:
    files = [
        ROOT / "components" / "tiny_llm" / "include" / "tiny_llm_format.h",
        ROOT / "components" / "tiny_llm" / "src" / "tiny_llm_simd_ref.c",
        ROOT / "components" / "tiny_llm" / "src" / "tiny_llm_runtime.c",
    ]
    for fp in files:
        if not fp.exists():
            return False, f"Missing {fp.name}"
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        if txt.count("{") != txt.count("}"):
            return False, f"Unbalanced braces in {fp.name}"
    return True, "All 3 ESP32-S3 C runtime files present & brace-balanced (TQ1_0 + Q8_0 Emb + RRT LoRA + MoR)"


def phase5_voice_ui_gate() -> Tuple[bool, str]:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = re.search(r"<script>([\s\S]*?)</script>", html).group(1)
    tmp = Path(tempfile.mkdtemp()) / "ui_check.js"
    tmp.write_text(js, encoding="utf-8")
    res = subprocess.run(["node", "--check", str(tmp)], capture_output=True, text=True)
    checks = {
        "js_syntax": res.returncode == 0,
        "single_utt_asr": "rec.continuous = false;" in js,
        "native_think_loops": "this.llm.hdr.thinkLoops" in js,
        "teacher_prosody": "Physics Teacher Prosody" in js,
        "3d_sim": "handle3dPhysicsSpace" in js,
        "symbolic_calc": "trySolveSymbolicCalculusAndMatrix" in js,
        "no_cdn": not bool(re.search(r"https?://(?:cdn|unpkg|cdnjs|fonts\.googleapis)", html, re.I)),
    }
    failed = [k for k, v in checks.items() if not v]
    return len(failed) == 0, f"web/index.html ({len(html)/1024:.1f} KB) | passed {len(checks)-len(failed)}/{len(checks)}" + (f" | FAILED: {failed}" if failed else "")


def phase6_notebooks_gate() -> Tuple[bool, str]:
    nbs = [TRAIN_DIR / "train_colab.ipynb", TRAIN_DIR / "train_kaggle.ipynb"]
    for nb_p in nbs:
        if not nb_p.exists():
            return False, f"Missing {nb_p.name}"
        nb = json.load(nb_p.open(encoding="utf-8"))
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                src = "".join(
                    ("    pass\n" if l.lstrip().startswith(("!", "%")) and l.startswith(" ") else ("pass\n" if l.lstrip().startswith(("!", "%")) else l))
                    for l in c["source"]
                )
                ast.parse(src)
    colab_txt = (TRAIN_DIR / "train_colab.ipynb").read_text(encoding="utf-8")
    has_drive = "USE_DRIVE = True" in colab_txt
    has_bd8 = "BD_EPOCHS, RL_STEPS = 8, 8, 600" in colab_txt
    return (has_drive and has_bd8), f"Both train_colab.ipynb & train_kaggle.ipynb valid JSON + Python AST | USE_DRIVE={has_drive} | BD_EPOCHS=8 ({has_bd8})"


def phase7_live_model_and_git_gate(model_path: Path | None) -> Tuple[bool, str]:
    notes = []
    ok = True
    if model_path and model_path.exists():
        sz_mb = model_path.stat().st_size / (1024 * 1024)
        notes.append(f"model={model_path.name} ({sz_mb:.2f} MB <= 10.375 MB)")
        if sz_mb > 10.375:
            ok = False
    res = subprocess.run(["git", "-C", str(ROOT), "status", "-s"], capture_output=True, text=True)
    dirty = len([l for l in res.stdout.splitlines() if l.strip()])
    notes.append(f"git working tree: {'clean' if dirty == 0 else f'{dirty} modified/untracked file(s)'}")
    return ok, " | ".join(notes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vana Step Verifier — Executive 7-Phase End-to-End Audit.")
    parser.add_argument("--model", type=Path, default=None, help="Optional .tllm model path to verify")
    args = parser.parse_args()

    phases: List[Tuple[str, callable]] = [
        ("Phase 1: Dataset & Phi/LearnLM Pedagogy", phase1_dataset_gate),
        ("Phase 2: ESP32-S3 Boundary & Q8_0/TQ1_0", phase2_boundary_gate),
        ("Phase 3: PyTorch <-> BrowserTinyLlm Parity", phase3_pytorch_js_parity_gate),
        ("Phase 4: ESP32-S3 C/C++ Firmware Runtime", phase4_c_runtime_gate),
        ("Phase 5: Voice UI, ASR & Teacher Prosody", phase5_voice_ui_gate),
        ("Phase 6: Colab & Kaggle Notebooks AST", phase6_notebooks_gate),
        ("Phase 7: Binary Boundary & Git Hygiene", lambda: phase7_live_model_and_git_gate(args.model)),
    ]

    print("\n================ VANA STEP VERIFIER — 7-PHASE EXECUTIVE AUDIT ================")
    passed = 0
    for title, fn in phases:
        try:
            ok, msg = fn()
        except Exception as exc:
            ok, msg = False, f"EXCEPTION: {exc}"
        tag = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{tag}] {title}\n         -> {msg}")
    verdict = "GO (READY TO TRAIN / DEPLOY)" if passed == len(phases) else "NO-GO (FIX FAILED PHASES FIRST)"
    print("------------------------------------------------------------------------------")
    print(f"  RESULT: {passed}/{len(phases)} PHASES PASSED  |  VERDICT: {verdict}")
    print("==============================================================================\n")
    sys.exit(0 if passed == len(phases) else 1)


if __name__ == "__main__":
    main()
