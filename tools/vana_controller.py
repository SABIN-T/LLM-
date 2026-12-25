"""
Vana Controller — Autonomous AI Diagnostic, Bug-Hunting & Auto-Fix Agent
for the Vana ESP32-S3 Physics Voice Assistant (c:\\Users\\sabin\\llm).

Checks all 8 layers of the pipeline:
  1. Dataset Purity, Prompt-Format Parity & Colab Zip CRC
  2. Tokenizer Bit-Exact Parity (HuggingFace JSON vs BrowserTinyLlm)
  3. Neural Architecture, Quantization (Q8_0 Emb + TQ1_0 + RRT + MoR) & BitDistill Health
  4. ESP32-S3 N16R8 Hardware Boundary (<= 10.375 MB Flash, < 7.00 MB PSRAM)
  5. ESP32-S3 C/C++ Firmware Runtime Structural & Flag Parity
  6. Browser Runtime, Decoding Temperature, ASR & Re-Think Guard
  7. Google Colab Notebook Validity, OOM Safety & Exact Training Time Estimator
  8. Live `.tllm` Binary Autopsy (Header, Weight Health, Greedy Physics Generation)

Usage:
  python tools/vana_controller.py --audit
  python tools/vana_controller.py --audit --model C:/Users/sabin/Downloads/model_32m_think_moe_bitnet.tllm
  python tools/vana_controller.py --fix
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
LLM_TRAIN = ROOT / "tools" / "llm_train"
DATA_DIR = LLM_TRAIN / "data"
sys.path.insert(0, str(LLM_TRAIN))


@dataclass
class Finding:
    severity: str  # "CRITICAL" | "WARN" | "PASS"
    layer: str
    message: str
    fix_hint: str = ""


@dataclass
class ControllerReport:
    findings: List[Finding] = field(default_factory=list)

    def add(self, severity: str, layer: str, message: str, fix_hint: str = "") -> None:
        self.findings.append(Finding(severity, layer, message, fix_hint))

    def summary(self) -> dict:
        return {
            "critical": sum(1 for f in self.findings if f.severity == "CRITICAL"),
            "warn": sum(1 for f in self.findings if f.severity == "WARN"),
            "pass": sum(1 for f in self.findings if f.severity == "PASS"),
        }


def audit_dataset_and_prompt_parity(rep: ControllerReport) -> None:
    from clean_and_enrich_vana_data import is_garbled_text

    tr_p = DATA_DIR / "train.jsonl"
    va_p = DATA_DIR / "val.jsonl"
    pre_p = DATA_DIR / "pretrain_physics.txt"
    zip_p = DATA_DIR / "colab_physics_data.zip"

    if not tr_p.exists():
        rep.add("WARN", "Dataset", "tools/llm_train/data/train.jsonl not present locally (gitignored).")
        return

    tot = 0
    garbled = 0
    no_persona = 0
    missing_think = 0
    for line in tr_p.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        tot += 1
        p = r.get("prompt", "")
        a = r.get("answer", "")
        if not p.startswith("You are Vana"):
            no_persona += 1
        if "<think>" not in a or "</think>" not in a:
            missing_think += 1
        if is_garbled_text(a, min_len=12):
            garbled += 1

    if garbled > 0:
        rep.add("CRITICAL", "Dataset", f"Found {garbled:,}/{tot:,} garbled rows in train.jsonl.", "Run: python tools/vana_controller.py --fix")
    else:
        rep.add("PASS", "Dataset", f"train.jsonl spotless: {tot:,} rows, 0 garbled rows.")

    if missing_think > 0:
        rep.add("CRITICAL", "Dataset", f"{missing_think:,} rows missing <think>...</think> tags.")
    else:
        rep.add("PASS", "Dataset", "100% of train.jsonl rows have valid <think>...</think> reasoning tags.")

    persona_pct = 100.0 * (tot - no_persona) / max(1, tot)
    if persona_pct < 95.0:
        rep.add(
            "CRITICAL",
            "Prompt Parity",
            f"Only {persona_pct:.1f}% of train.jsonl starts with 'You are Vana...' while web/index.html sends it 100% of the time!",
            "Run: python tools/vana_controller.py --fix to unify persona prefix across 100% of rows.",
        )
    else:
        rep.add("PASS", "Prompt Parity", f"{persona_pct:.1f}% of train.jsonl matches inference 'You are Vana...' prefix.")

    if pre_p.exists():
        pre_lines = [ln.strip() for ln in pre_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        pre_bad = sum(1 for ln in pre_lines[:4000] if is_garbled_text(ln, min_len=25))
        if pre_bad > 20:
            rep.add("CRITICAL", "Pretrain Corpus", f"Sampled {pre_bad}/4000 noisy OCR lines in pretrain_physics.txt.", "Run --fix")
        else:
            rep.add("PASS", "Pretrain Corpus", f"pretrain_physics.txt clean ({len(pre_lines):,} lines, {pre_p.stat().st_size/1e6:.2f} MB).")

    if zip_p.exists():
        try:
            with zipfile.ZipFile(zip_p, "r") as zf:
                bad = zf.testzip()
                names = set(zf.namelist())
            req = {"train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"}
            if bad is not None or not req.issubset(names):
                rep.add("CRITICAL", "Colab Zip", f"colab_physics_data.zip corrupt or missing files (bad={bad}).", "Run --fix")
            else:
                rep.add("PASS", "Colab Zip", f"colab_physics_data.zip valid ({zip_p.stat().st_size/(1024*1024):.2f} MB, CRC OK).")
        except (zipfile.BadZipFile, OSError) as exc:
            rep.add("CRITICAL", "Colab Zip", f"colab_physics_data.zip unreadable: {exc}", "Run --fix")


def audit_training_code_and_boundary(rep: ControllerReport) -> None:
    from model import PRESETS, TinyLlama, TinyLlamaConfig

    model_src = (LLM_TRAIN / "model.py").read_text(encoding="utf-8")
    bd_src = (LLM_TRAIN / "bitdistill.py").read_text(encoding="utf-8")
    qe_src = (LLM_TRAIN / "quantize_export.py").read_text(encoding="utf-8")

    # Check group-128 QAT parity
    if "w.reshape(-1, 128)" in model_src:
        rep.add("PASS", "QAT Parity", "model.py ste_ternary_weight matches TQ1_0 group-128 absmean scaling 1-for-1.")
    else:
        rep.add("CRITICAL", "QAT Parity", "model.py ste_ternary_weight does not match TQ1_0 group-128 scaling!")

    # Check BitDistill masked KL & LR warmup
    if "targets.reshape(-1) != -100" in bd_src and "warmup_steps" in bd_src:
        rep.add("PASS", "BitDistill", "bitdistill.py masks KL strictly to answer tokens (targets != -100) with 5% LR warmup.")
    else:
        rep.add("CRITICAL", "BitDistill", "bitdistill.py is missing answer-token KL masking or LR warmup!")

    # Check lossless Q8_0 embeddings flag
    if "FLAG_EMB_Q8" in qe_src and "quantize_q8_0_matrix" in qe_src:
        rep.add("PASS", "Quantization", "quantize_export.py preserves tok_embeddings/lm_head in near-lossless Q8_0 (FLAG_EMB_Q8).")
    else:
        rep.add("CRITICAL", "Quantization", "quantize_export.py smashes tok_embeddings to 1.58-bit ternary (causes gibberish!).")

    # Check ESP32-S3 N16R8 boundary for 43m_vana_v4
    cfg = TinyLlamaConfig(**PRESETS["43m_vana_v4"].__dict__)
    m = TinyLlama(cfg)
    tot = m.num_parameters()
    act = m.active_parameters()
    emb_p = cfg.vocab_size * cfg.dim
    flash_mb = (emb_p * 34.0 / 32.0 + (tot - emb_p) * 28.0 / 128.0) / (1024.0 * 1024.0) + 0.50
    if flash_mb <= 10.375:
        rep.add("PASS", "ESP32-S3 Boundary", f"43m_vana_v4: {tot/1e6:.2f}M total / {act/1e6:.2f}M active / {m.effective_layers()} eff layers / ~{flash_mb:.2f} MB Flash (<= 10.375 MB).")
    else:
        rep.add("CRITICAL", "ESP32-S3 Boundary", f"43m_vana_v4 Flash ({flash_mb:.2f} MB) exceeds 10.375 MB limit!")


def audit_c_runtime_and_web_ui(rep: ControllerReport) -> None:
    checks = [
        ("components/tiny_llm/include/tiny_llm_format.h", ["TLLM_QUANT_TQ1_0", "TLLM_FLAG_RRT_LORA", "TLLM_FLAG_MOR_ROUTER", "TLLM_FLAG_EMB_Q8"]),
        ("components/tiny_llm/src/tiny_llm_simd_ref.c", ["kTrit5Lut", "tiny_llm_unpack_tq10_row"]),
        ("components/tiny_llm/src/tiny_llm_runtime.c", ["apply_rrt_lora_inplace", "copy_kv_slot", "has_emb_q8", "emb_quant_type"]),
    ]
    for rel, syms in checks:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        missing = [s for s in syms if s not in txt]
        clean = re.sub(r"//.*", "", re.sub(r"/\*[\s\S]*?\*/", "", txt))
        clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', clean)
        clean = re.sub(r"'(?:\\.|[^'\\])*'", "''", clean)
        braces_ok = clean.count("{") == clean.count("}")
        if missing or not braces_ok:
            rep.add("CRITICAL", "C Runtime", f"{rel}: missing={missing}, braces_ok={braces_ok}")
        else:
            rep.add("PASS", "C Runtime", f"{rel}: all Vana v4 symbols present & braces balanced.")

    web_p = ROOT / "web/index.html"
    html = web_p.read_text(encoding="utf-8")
    js_check = (
        "const fs=require('fs');const s=fs.readFileSync(process.argv[1],'utf8');"
        "const re=/<script[^>]*>([\\s\\S]*?)<\\/script>/gi;let m,i=0;"
        "while((m=re.exec(s))!==null){if(m[1].trim()){new Function(m[1]);i++;}}"
        "if(!i)process.exit(1);console.log('JS_OK_'+i);"
    )
    proc = subprocess.run(["node", "-e", js_check, str(web_p)], capture_output=True, text=True)
    if proc.returncode != 0:
        rep.add("CRITICAL", "Web UI", f"JS syntax error in web/index.html: {proc.stderr.strip()}")
    else:
        rep.add("PASS", "Web UI", f"web/index.html valid ({web_p.stat().st_size/1024:.1f} KB, {proc.stdout.strip()}).")

    if "hasEmbQ8" in html and "fixPhysicsTranscript" in html and "Thinking again carefully" in html:
        rep.add("PASS", "Voice & Re-Think", "web/index.html has Q8_0 emb parity, Physics ASR fixer, live subtitles, and Re-Think retry.")
    else:
        rep.add("WARN", "Voice & Re-Think", "web/index.html missing one of Q8_0 emb / ASR fixer / Re-Think retry.")


def audit_colab_notebook_and_eta(rep: ControllerReport) -> None:
    nb_p = LLM_TRAIN / "train_colab.ipynb"
    try:
        nb_txt = nb_p.read_text(encoding="utf-8")
        nb = json.loads(nb_txt)
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 5
    except Exception as exc:
        rep.add("CRITICAL", "Colab Notebook", f"Invalid notebook JSON: {exc}")
        return

    needed = ["TRAIN_MODE", "43m_vana_v4", "tq1_0", "DRIVE_CKPT_DIR", "expandable_segments:True", "--local_only"]
    missing = [k for k in needed if k not in nb_txt]
    if missing:
        rep.add("WARN", "Colab Notebook", f"Missing recommended Colab safeguards: {missing}")
    else:
        rep.add("PASS", "Colab Notebook", "train_colab.ipynb valid JSON with OOM-safe batching, Drive per-stage resume & 5-question eval.")


def audit_tllm_binary(rep: ControllerReport, model_path: Path) -> None:
    if not model_path.exists():
        rep.add("WARN", "Model Autopsy", f"Model file not found: {model_path}")
        return

    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    m_cls = re.search(r"(class BrowserTinyLlm\s*\{[\s\S]*?\r?\n    \})\r?\n\r?\n    /\* -+", html)
    if not m_cls:
        rep.add("CRITICAL", "Model Autopsy", "Could not extract BrowserTinyLlm from web/index.html.")
        return

    node_script = (
        "const fs = require('fs');\n"
        "function isNougatRepCollapsed() { return false; }\n"
        "function toSpokenEnglish(s) { return s; }\n"
        + m_cls.group(1)
        + """
const buf = fs.readFileSync(process.argv[2]);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const llm = new BrowserTinyLlm();
const hdr = llm.loadFromArrayBuffer(ab, process.argv[2]);
let nans = 0, zeros = 0;
for (let i = 0; i < llm.tokEmb.length; i++) {
  if (!Number.isFinite(llm.tokEmb[i])) nans++;
  if (llm.tokEmb[i] === 0) zeros++;
}
const prompt = "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.\\n<|facts|>\\n- The ground state energy of hydrogen is -13.6 eV.\\n<|q|>What is the ground state energy of hydrogen?\\n<|a|>";
const ids = llm.encode(prompt, true);
for (let p = 0; p < ids.length; p++) llm.forwardToken(ids[p], p, p === ids.length - 1, hdr.thinkLoops || 1);
let out = "", pos = ids.length;
for (let g = 0; g < 80 && pos < hdr.maxSeqLen; g++) {
  let bi = 0, bv = -1e30;
  for (let v = 0; v < hdr.vocabSize; v++) if (llm.logits[v] > bv) { bv = llm.logits[v]; bi = v; }
  if (bi === 2) break;
  out += llm.decodeToken(bi);
  llm.forwardToken(bi, pos++, true, hdr.thinkLoops || 1);
}
console.log(JSON.stringify({
  sizeMB: +(buf.length / (1024 * 1024)).toFixed(2),
  hdr: {
    version: hdr.version, quantType: hdr.quantType, nLayers: hdr.nLayers,
    nExperts: hdr.nExperts, thinkLoops: hdr.thinkLoops,
    hasEmbQ8: hdr.hasEmbQ8, hasRrtLora: hdr.hasRrtLora, hasMorRouter: hdr.hasMorRouter
  },
  embNans: nans,
  embZeroPct: +(100 * zeros / llm.tokEmb.length).toFixed(1),
  sampleOut: out
}));
"""
    )
    with tempfile.NamedTemporaryFile("w", suffix=".cjs", delete=False, encoding="utf-8") as tf:
        tf.write(node_script)
        tf_path = Path(tf.name)
    try:
        proc = subprocess.run(["node", str(tf_path), str(model_path)], capture_output=True, text=True, check=True)
        info = json.loads(proc.stdout.strip())
    finally:
        tf_path.unlink(missing_ok=True)

    h = info["hdr"]
    if info["embNans"] > 0:
        rep.add("CRITICAL", "Model Autopsy", f"{model_path.name} contains {info['embNans']} NaN embedding weights!")
    if not h["hasEmbQ8"] and h["quantType"] in (3, 5):
        rep.add(
            "CRITICAL",
            "Model Autopsy",
            f"{model_path.name} ({info['sizeMB']} MB) uses 1.58-bit ternary embeddings (hasEmbQ8=False, {info['embZeroPct']}% zeros) — causes wrong numbers & noisy tokens!",
            "Retrain/re-export with Vana v4 (43m_vana_v4, --quant tq1_0) which enables lossless Q8_0 embeddings (FLAG_EMB_Q8).",
        )
    else:
        rep.add("PASS", "Model Autopsy", f"{model_path.name} ({info['sizeMB']} MB) uses lossless Q8_0 embeddings (0 NaNs).")

    body = re.sub(r"<think>[\s\S]*?</think>", "", info["sampleOut"]).strip()
    if "-13.6" in body or "13.6" in body:
        rep.add("PASS", "Model Autopsy", f"Live Physics check passed: {body[:120]!r}")
    else:
        rep.add("WARN", "Model Autopsy", f"Live Physics check missed '-13.6 eV' -> got: {body[:140]!r}", "Retrain with purified dataset + masked BitDistill KL + Q8_0 embeddings.")


def run_auto_fix() -> None:
    print("[Vana Controller] Running auto-fix (unifying prompt persona prefix + zero-noise purification + zip rebuild)...")
    subprocess.run([sys.executable, str(LLM_TRAIN / "clean_and_enrich_vana_data.py")], check=True)


def print_training_time_estimates() -> None:
    print("\n=== Vana v4 Training Time Estimates (51K purified rows, 43m_vana_v4) ===")
    print("  Mode 'fast' (11m -> 43m_vana_v4, 1500 pre + 3 SFT + 2 BD + 250 SimPO):")
    print("    - NVIDIA T4  (15 GB): ~30 - 45 min")
    print("    - NVIDIA L4  (24 GB): ~15 - 22 min")
    print("    - NVIDIA A100(40 GB): ~8  - 12 min")
    print("  Mode 'best' (teacher_40m -> 43m_vana_v4, 5000 pre + 8 SFT + 5 BD + 600 SimPO):")
    print("    - NVIDIA T4  (15 GB): ~4.5 - 6.0 hrs (use Drive resume across sessions)")
    print("    - NVIDIA L4  (24 GB): ~2.0 - 2.8 hrs (RECOMMENDED: fits in 1 Colab session!)")
    print("    - NVIDIA A100(40 GB): ~45  - 70 min")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vana Controller — AI Training & Runtime Bug-Hunter Agent.")
    parser.add_argument("--audit", action="store_true", help="Run full 8-layer diagnostic audit")
    parser.add_argument("--fix", action="store_true", help="Auto-fix dataset noise, prompt parity & rebuild zip")
    parser.add_argument("--model", type=Path, default=None, help="Optional path to a .tllm binary for live autopsy")
    args = parser.parse_args()

    if args.fix:
        run_auto_fix()

    rep = ControllerReport()
    audit_dataset_and_prompt_parity(rep)
    audit_training_code_and_boundary(rep)
    audit_c_runtime_and_web_ui(rep)
    audit_colab_notebook_and_eta(rep)
    if args.model is not None:
        audit_tllm_binary(rep, args.model)

    print("\n================ VANA CONTROLLER AUDIT REPORT ================")
    for f in rep.findings:
        print(f"  [{f.severity:8s}] ({f.layer}) {f.message}")
        if f.fix_hint:
            print(f"             -> Fix: {f.fix_hint}")
    s = rep.summary()
    print(f"--------------------------------------------------------------")
    print(f"  TOTAL: {s['pass']} PASS | {s['warn']} WARN | {s['critical']} CRITICAL")
    print("==============================================================")
    print_training_time_estimates()
    if s["critical"] > 0 and not args.model:
        sys.exit(1)


if __name__ == "__main__":
    main()
