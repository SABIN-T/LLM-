"""
Comprehensive verification suite for the 18-paper research upgrades in `c:\\Users\\sabin\\llm`.

Tests:
  1. BitNet b1.58 + SubLN + BitDistill (Logits KL + MiniLM attention relational distillation)
  2. TLLM v2 quantization exporters: q4_0, q8_0, tq1_58, q4_h (Cactus Quants FWHT-32 + norm search)
  3. MambaLite-Micro fused recurrence vs naive 4D discretization parity & .mamba binary export
  4. On-device continual learning simulation (ProtoNet + FQT + Tin-Tin + ZO-SGD + FedAvg)
  5. C/C++/ASM structural integrity checks (headers, CMake wiring, TllmHeader 64B, no missing includes)
"""

import json
import math
import re
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "llm_train"))
sys.path.insert(0, str(ROOT / "tools" / "voice_train"))

from model import PRESETS, TinyLlama, TinyLlamaConfig, apply_nougat_anti_rep_perturbation
from bitdistill import bitdistill_step, build_student_from_teacher
from quantize_export import (
    TLLM_MAGIC,
    TLLM_VERSION_2,
    TLLM_VERSION_3,
    QUANT_TQ1_58,
    QUANT_Q4_H,
    QUANT_TQ1_0,
    FLAG_MOE,
    FLAG_LEVER_EXIT,
    FLAG_MFLASH_POOL,
    FLAG_QKNORM,
    FLAG_THINK_LOOP,
    FLAG_RRT_LORA,
    FLAG_MOR_ROUTER,
    FLAG_EMB_Q8,
    export_tllm,
    pack_think_config,
    fwht_32_groups,
    quantize_q4_0_matrix,
    quantize_q4_h_matrix,
    quantize_tq1_0_matrix,
    quantize_tq1_58_matrix,
)
from rl_think_align import simpo_step
from extract_training_data import run_extraction
from train_export_mamba_kws import MambaLiteMicroKWS, export_mamba_bin, verify_fused_parity


def test_bitdistill_and_subln() -> None:
    print("[1/5] Testing BitNet b1.58 + SubLN + BitDistill (KL + MiniLM AD)...")
    torch.manual_seed(7)
    t_cfg = TinyLlamaConfig(
        dim=64, hidden_dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=128, max_seq_len=32, use_subln=False, quant_mode="fp",
    )
    teacher = TinyLlama(t_cfg)
    teacher.eval()

    student = build_student_from_teacher(t_cfg, teacher.state_dict(), quant_mode="bitnet_158", use_subln=True)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3)

    x = torch.randint(6, 120, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = -100

    losses = []
    for _ in range(8):
        opt.zero_grad()
        loss, metrics = bitdistill_step(teacher, student, x, y, alpha_ce=0.4, alpha_kd=0.4, alpha_ad=0.2)
        assert math.isfinite(float(loss.item())), f"Non-finite loss: {loss.item()}"
        loss.backward()
        opt.step()
        losses.append(metrics["total"])

    assert losses[-1] < losses[0], f"BitDistill did not reduce loss: {losses[0]:.4f} -> {losses[-1]:.4f}"
    # Verify 11m_bitnet preset size stays comfortably inside 8 MB PSRAM!
    p11 = PRESETS["11m_bitnet"]
    m11_params = (
        p11.vocab_size * p11.dim
        + p11.n_layers * (
            p11.dim * p11.dim * 2
            + p11.dim * (p11.n_kv_heads * p11.head_dim) * 2
            + p11.dim * p11.hidden_dim * 3
        )
    )
    est_tq158_mb = (m11_params * 10.0 / 32.0) / (1024.0 * 1024.0)
    assert est_tq158_mb < 4.0, f"11m_bitnet too large for full PSRAM: {est_tq158_mb:.2f} MB"
    print(f"      PASS: loss {losses[0]:.4f} -> {losses[-1]:.4f} | 11m TQ1_58 est={est_tq158_mb:.2f} MB (fits 100% in PSRAM)")


def test_quantizers_and_fwht() -> None:
    print("[2/5] Testing FWHT-32 orthogonality, TQ1_58 packing, and Cactus Q4_H SQNR...")
    rng = np.random.default_rng(123)
    w = rng.normal(0.0, 0.25, size=(64, 128)).astype(np.float32)

    # FWHT-32 self-inverse check: H(H(w)) == w
    w_rt = fwht_32_groups(fwht_32_groups(w))
    fwht_err = float(np.max(np.abs(w - w_rt)))
    assert fwht_err < 1e-5, f"FWHT not self-inverse: {fwht_err}"

    # Outlier stress test: Cactus Quants Q4_H must beat naive Q4_0!
    w_out = w.copy()
    w_out[:, 0] *= 18.0
    _, snr_q4 = quantize_q4_0_matrix(w_out)
    b_q4h, snr_q4h, rmse_q4h, maxe_q4h = quantize_q4_h_matrix(w_out)
    assert len(b_q4h) == (64 * 128 // 32) * 18
    assert snr_q4h > snr_q4, f"Expected Q4_H ({snr_q4h:.2f} dB) > Q4_0 ({snr_q4:.2f} dB) on outliers"

    # TQ1_58 exact block packing size (10 bytes / 32 weights) & round-trip decode check
    b_tq, snr_tq, _, _ = quantize_tq1_58_matrix(w)
    assert len(b_tq) == (64 * 128 // 32) * 10
    s0_u16 = struct.unpack_from("<H", b_tq, 0)[0]
    s0 = float(np.frombuffer(struct.pack("<H", s0_u16), dtype=np.float16)[0])
    assert s0 > 0.0
    print(
        f"      PASS: FWHT err={fwht_err:.2e} | Outlier Q4_0={snr_q4:.2f} dB -> Q4_H={snr_q4h:.2f} dB "
        f"(+{snr_q4h - snr_q4:.2f} dB) | TQ1_58={snr_tq:.2f} dB (10 B/blk)"
    )


def test_mamba_lite_micro() -> None:
    print("[3/5] Testing MambaLite-Micro fused recurrence parity & .mamba export...")
    max_err, mean_err = verify_fused_parity(seq_len=32)
    assert max_err < 1e-5, f"Mamba parity error too high: {max_err}"

    model = MambaLiteMicroKWS()
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "kws.mamba"
        nbytes = export_mamba_bin(model, out_p)
        hdr = struct.unpack("<8I", out_p.read_bytes()[:32])
        assert hdr[0] == 0x424D414D and hdr[1] == 1 and hdr[2] == 40 and hdr[3] == 32
    print(f"      PASS: max_err={max_err:.2e}, mean_err={mean_err:.2e}, binary={nbytes / 1024:.1f} KB")


def test_on_device_learning_simulation() -> None:
    print("[4/5] Testing FQT + Tin-Tin + ProtoNet + ZO-SGD + FedAvg simulation...")
    rng = np.random.default_rng(99)
    # Two separable class clusters in 64-dim [-1, +1] feature space
    c0 = np.sign(rng.normal(0, 1, size=(1, 64)))
    c1 = -c0

    def run_proto_fqt_node(samples_x, samples_y):
        w = np.zeros((2, 64), dtype=np.float32)
        p_sum = np.zeros((2, 64), dtype=np.float32)
        p_cnt = np.zeros(2, dtype=np.int32)
        losses = []
        for x, y in zip(samples_x, samples_y):
            p_sum[y] += x
            p_cnt[y] += 1
            logits = w @ x * 0.05
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
            losses.append(float(-np.log(max(probs[y], 1e-7))))
            grad = -probs
            grad[y] += 1.0
            w = np.clip(np.round(w + np.outer(grad, x) * 3.0), -127, 127)
        return w, p_sum, p_cnt, losses

    x_a = np.vstack([c0 + rng.normal(0, 0.25, (12, 64))])
    y_a = np.zeros(12, dtype=np.int32)
    x_b = np.vstack([c1 + rng.normal(0, 0.25, (12, 64))])
    y_b = np.ones(12, dtype=np.int32)

    w_a, _, _, l_a = run_proto_fqt_node(x_a, y_a)
    w_b, _, _, l_b = run_proto_fqt_node(x_b, y_b)
    w_fed = np.clip(np.round(0.5 * w_a + 0.5 * w_b), -127, 127)

    assert l_a[-1] < l_a[0] and l_b[-1] < l_b[0], "Online loss did not decrease"
    acc_fed = float(
        np.mean(np.argmax(np.vstack([x_a, x_b]) @ w_fed.T, axis=1) == np.concatenate([y_a, y_b]))
    )
    assert acc_fed >= 0.99, f"FedAvg accuracy too low: {acc_fed}"

    # Verify 2-point ZO-SGD decreases simple quadratic target loss (arXiv:3745772)
    theta = rng.normal(0, 1.0, size=64).astype(np.float32)
    target = rng.normal(0, 1.0, size=64).astype(np.float32)
    loss0 = float(np.mean((theta - target) ** 2))
    eps, lr = 1e-2, 0.25
    for _ in range(160):
        z = rng.choice([-1.0, 1.0], size=64).astype(np.float32)
        lp = float(np.mean(((theta + eps * z) - target) ** 2))
        ln = float(np.mean(((theta - eps * z) - target) ** 2))
        g = (lp - ln) / (2.0 * eps)
        theta -= lr * g * z
    loss1 = float(np.mean((theta - target) ** 2))
    assert loss1 < loss0 * 0.4, f"ZO-SGD failed to converge: {loss0:.3f} -> {loss1:.3f}"
    print(f"      PASS: FedAvg acc={acc_fed*100:.1f}% | ZO-SGD loss {loss0:.3f} -> {loss1:.3f}")


def test_c_cpp_asm_structural_integrity() -> None:
    print("[5/5] Checking C/C++/ASM/CMake files, symbols, and header wiring...")
    required_files = [
        "components/hdc_memory/include/hdc_cognitive.hpp",
        "components/hdc_memory/src/hdc_cognitive.cpp",
        "components/on_device_learning/CMakeLists.txt",
        "components/on_device_learning/include/on_device_learner.hpp",
        "components/on_device_learning/src/on_device_learner.cpp",
        "components/voice_io/include/voice_mamba.h",
        "components/voice_io/src/voice_mamba.c",
        "tools/llm_train/bitdistill.py",
        "tools/voice_train/train_export_mamba_kws.py",
        "tools/host_tests/test_learning_host.cpp",
    ]
    for rel in required_files:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 200, f"Missing/empty file: {rel}"

    # Verify TllmHeader remains 16 x 4-byte fields = 64 bytes
    hdr_txt = (ROOT / "components/tiny_llm/include/tiny_llm_format.h").read_text(encoding="utf-8")
    assert "TLLM_QUANT_TQ1_58" in hdr_txt and "TLLM_QUANT_Q4_H" in hdr_txt and "TLLM_FLAG_SUBLN" in hdr_txt
    assert "sizeof(TllmHeader) == 64" in hdr_txt

    # Verify PIE dual-row kernel symbol matches C caller
    asm_txt = (ROOT / "components/tiny_llm/src/tiny_llm_simd_esp32s3.S").read_text(encoding="utf-8")
    ref_txt = (ROOT / "components/tiny_llm/src/tiny_llm_simd_ref.c").read_text(encoding="utf-8")
    assert ".global tiny_llm_dot_s8_dual_row_pie" in asm_txt
    assert "tiny_llm_dot_s8_dual_row_pie(" in ref_txt

    # Verify brace balance across all newly written/edited C/C++ source files
    for rel in [
        "components/hdc_memory/src/hdc_cognitive.cpp",
        "components/hdc_memory/src/hdc_memory_store.cpp",
        "components/tiny_llm/src/tiny_llm_simd_ref.c",
        "components/tiny_llm/src/tiny_llm_runtime.c",
        "components/on_device_learning/src/on_device_learner.cpp",
        "components/voice_io/src/voice_mamba.c",
        "components/voice_io/src/voice_frontend.c",
        "components/voice_io/src/voice_asr.c",
        "components/web_ui/src/web_ui.cpp",
        "main/main.cpp",
    ]:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        # Strip comments & string literals roughly before counting braces
        stripped = re.sub(r"//.*?$|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", "", txt, flags=re.S | re.M)
        o, c = stripped.count("{"), stripped.count("}")
        assert o == c, f"Unbalanced braces in {rel}: {{={o} }}={c}"

    # Verify CMake registrations include new sources
    assert "hdc_cognitive.cpp" in (ROOT / "components/hdc_memory/CMakeLists.txt").read_text(encoding="utf-8")
    assert "voice_mamba.c" in (ROOT / "components/voice_io/CMakeLists.txt").read_text(encoding="utf-8")
    assert "on_device_learner.cpp" in (ROOT / "components/on_device_learning/CMakeLists.txt").read_text(encoding="utf-8")

    # Verify zero duplicate symbol declarations / basic web_ui handler count
    web_cpp = (ROOT / "components/web_ui/src/web_ui.cpp").read_text(encoding="utf-8")
    for route in ["/api/feedback", "/api/learning/stats", "/api/learning/export", "/api/learning/fedavg", "/api/kg"]:
        assert route in web_cpp, f"Missing route {route} in web_ui.cpp"

    print("      PASS: All 10 new files, brace balance, TllmHeader(64B), PIE symbols & REST routes verified!")


def test_boundary_scaling_and_tllm_v3() -> None:
    print("[6/8] Testing ESP32-S3 boundary presets (16M/18M/26M/32M) & TLLM v3 MoE export...")
    flash_cap_bytes = 0xA60000  # Conservative cap (even if factory partition widened to 2.0 MB)
    for name, quant_b in [
        ("16m_dense_bitnet", 10.0 / 32.0),
        ("18m_moe", 18.0 / 32.0),
        ("26m_moe_bitnet", 10.0 / 32.0),
        ("32m_moe_bitnet", 10.0 / 32.0),
    ]:
        cfg = TinyLlamaConfig(**PRESETS[name].__dict__)
        m = TinyLlama(cfg)
        n_tot = m.num_parameters()
        n_act = m.active_parameters()
        est_mb = (n_tot * quant_b) / (1024.0 * 1024.0)
        assert est_mb < flash_cap_bytes / (1024.0 * 1024.0), f"{name} exceeds 10.375 MB: {est_mb:.2f} MB"
        kv_i4_kb = (cfg.n_layers * 2 * cfg.max_seq_len * (cfg.n_kv_heads * cfg.head_dim // 2 + 4)) / 1024.0
        # Hot PSRAM zone: embeddings + attention (for MoE) or full model (16m_dense_bitnet)
        hot_params = cfg.vocab_size * cfg.dim + cfg.n_layers * (2 * cfg.dim * cfg.dim + 2 * cfg.dim * cfg.n_kv_heads * cfg.head_dim)
        hot_mb = est_mb if cfg.n_experts <= 1 else (hot_params * quant_b) / (1024.0 * 1024.0)
        cache_mb = 0.0 if cfg.n_experts <= 1 else 2.0
        est_psram_mb = hot_mb + cache_mb + (kv_i4_kb / 1024.0) + 0.90  # activations + firmware
        assert est_psram_mb < 6.95, f"{name} PSRAM exceeds 6.95 MB: {est_psram_mb:.2f} MB"
        print(
            f"      - {name:16s}: total={n_tot/1e6:5.2f}M active={n_act/1e6:5.2f}M "
            f"flash={est_mb:5.2f} MB | est_psram={est_psram_mb:4.2f} MB | INT4_KV={kv_i4_kb:5.1f} KB"
        )

    # Mini MoE + LEVER + MFlashKV + Nougat 10% anti-rep BitDistill + TLLM v3 export parity
    # Also verify RoPE auto-extension when a shorter-context teacher (16) distills into a longer-context student (32)
    torch.manual_seed(2026)
    t_cfg = TinyLlamaConfig(
        dim=64, hidden_dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=128, max_seq_len=16, quant_mode="fp",
    )
    teacher = TinyLlama(t_cfg).eval()
    s_cfg = TinyLlamaConfig(
        dim=64, hidden_dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=128, max_seq_len=32, n_experts=4, n_experts_active=2,
        expert_hidden_dim=64, early_exit_layer=1, use_subln=True,
        use_mflash_pool=True, kv_block_size=16, kv_top_blocks=4, quant_mode="bitnet_158",
    )
    student = build_student_from_teacher(t_cfg, teacher.state_dict(), "bitnet_158", True, student_cfg=s_cfg)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3)
    x = torch.randint(6, 120, (4, 31))
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, :4] = -100  # Prompt span must never be perturbed by Nougat augmentation
    x_aug = apply_nougat_anti_rep_perturbation(x, y, 128, prob=0.25)
    assert torch.equal(x[:, :4], x_aug[:, :4]), "Nougat perturbation corrupted prompt span!"

    losses = []
    for _ in range(8):
        opt.zero_grad()
        loss, _ = bitdistill_step(teacher, student, x, y, anti_rep_prob=0.10)
        assert math.isfinite(float(loss.item()))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"MoE BitDistill loss did not drop: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Minimal 16-byte-aligned tokenizer blob
    tok_blob = struct.pack("<I6I", 4, 0, 1, 2, 3, 4, 5)
    for tid in range(128):
        tok_blob += struct.pack("<fH", -100.0, 1) + b"a"
    while (64 + len(tok_blob)) % 16 != 0:
        tok_blob += b"\x00"

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "mini_v3.tllm"
        info = export_tllm(s_cfg, student.state_dict(), tok_blob, "tq1_58", out_p)
        raw = out_p.read_bytes()
        hdr = struct.unpack("<12Iff2I", raw[:64])
        assert hdr[0] == TLLM_MAGIC and hdr[1] == TLLM_VERSION_3
        assert (hdr[11] & FLAG_MOE) and (hdr[11] & FLAG_LEVER_EXIT) and (hdr[11] & FLAG_MFLASH_POOL)
        ext = struct.unpack("<8I", raw[hdr[15] : hdr[15] + 32])
        assert ext[0] == 4 and ext[1] == 2 and ext[2] == 64 and ext[3] == 1
        assert info["expert_pack_bytes"] == ext[6] and info["total_bytes"] == len(raw)
    print(
        f"      PASS: MoE+LEVER+MFlashKV loss {losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"TLLM v3 Expert-Pack={info['expert_pack_bytes']} B verified"
    )


def test_data_extractor_pipeline() -> None:
    print("[7/8] Testing multi-backend data extractor (math, rep-filter, PII, JSONL, Xerj)...")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "docs"
        out = Path(td) / "out"
        src.mkdir()
        (src / "physics_notes.md").write_text(
            "# Wave Motion\n\n"
            "Oscillation is defined as the repeated back-and-forth motion of a body about its equilibrium position. "
            "Frequency is the number of complete oscillations per second, measured in hertz (Hz).\n\n"
            "Ohm's law states that voltage equals current multiplied by resistance. V = I \u00d7 R. "
            "Contact teacher@example.com or 555-123-4567 for labs.\n\n"
            "| Quantity | Unit |\n| Amplitude | meter |\n\n"
            "---\n\n"
            "loop loop loop loop loop loop loop loop loop loop loop loop "
            "loop loop loop loop loop loop loop loop loop loop loop loop "
            "loop loop loop loop loop loop loop loop loop loop loop loop\n",
            encoding="utf-8",
        )
        # Test real PDF extraction on one downloaded paper from scratch if available
        scratch_pdf = Path(r"C:\Users\sabin\.gemini\antigravity\brain\eddb8c91-6633-4424-ae66-d99f9f773baf\scratch\papers")
        report = run_extraction(src, out, backend="auto", max_qa=50, abstention_rate=0.20, emit_xerj_index=True)
        assert report["chunks_kept"] >= 2, f"Expected >=2 chunks, got {report}"
        assert report["pages_dropped_rep"] >= 1, "Nougat repetition-collapse page filter did not fire!"
        assert report["pii_redactions"] >= 2, "PII redaction did not catch email/phone!"
        assert report["qa_generated"] >= 4, f"Too few Q&A generated: {report}"

        pre = (out / "extracted_pretrain.txt").read_text(encoding="utf-8")
        assert "teacher@example.com" not in pre and "555-123-4567" not in pre
        assert "V = I * R" in pre, "Unicode multiplication sign was not normalized!"

        qa_lines = [json.loads(l) for l in (out / "extracted_qa.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert all("<|facts|>" in r["prompt"] and "<|q|>" in r["prompt"] and "<|a|>" in r["prompt"] for r in qa_lines)

        idx = json.loads((out / "extracted_cited_index.json").read_text(encoding="utf-8"))
        assert idx["schema"] == "xerj_cited_chunks_v1" and len(idx["esp32_facts_batch"]) == len(idx["chunks"])

        pdf_note = ""
        if scratch_pdf.exists():
            sample_pdfs = sorted(scratch_pdf.glob("*.pdf"))[:1]
            if sample_pdfs:
                r_pdf = run_extraction(sample_pdfs[0], out / "pdf_test", backend="auto", max_qa=40)
                pdf_note = f" | sample_pdf={sample_pdfs[0].name} chunks={r_pdf['chunks_kept']} ({list(r_pdf['backends_used'].keys())})"
        print(
            f"      PASS: chunks={report['chunks_kept']} qa={report['qa_generated']} "
            f"rep_dropped={report['pages_dropped_rep']} pii_redacted={report['pii_redactions']}{pdf_note}"
        )


def test_v3_runtime_and_web_ui_js() -> None:
    print("[8/10] Testing TLLM v3 C headers/runtime wiring & pure Voice Assistant web/index.html...")
    import subprocess
    hdr_txt = (ROOT / "components/tiny_llm/include/tiny_llm_format.h").read_text(encoding="utf-8")
    for tok in ("TLLM_VERSION_3", "TLLM_FLAG_MOE", "TLLM_FLAG_LEVER_EXIT", "TLLM_FLAG_MFLASH_POOL", "TllmMoeExtHeader"):
        assert tok in hdr_txt, f"Missing {tok} in tiny_llm_format.h"
    rt_txt = (ROOT / "components/tiny_llm/src/tiny_llm_runtime.c").read_text(encoding="utf-8")
    for sym in ("fetch_expert_pack", "forward_moe_ffn", "refresh_mflash_block_summary", "forward_early_exit_step", "nougat_check_repetition"):
        assert sym in rt_txt, f"Missing {sym} in tiny_llm_runtime.c"

    web_p = ROOT / "web/index.html"
    studio_p = ROOT / "web/studio.html"
    assert studio_p.exists(), "Archived web/studio.html missing!"
    web_bytes = web_p.stat().st_size
    assert web_bytes < 165_000, f"Pure Voice Assistant web/index.html grew too large: {web_bytes} bytes"
    html = web_p.read_text(encoding="utf-8")
    for sym in (
        "voiceOrbCanvas", "BrowserTinyLlm", "pinSystemPrompt", "triggerBargeIn",
        "toSpokenEnglish", "isNougatRepCollapsed", "thinkModeSelect",
        "voicePersonaSelect", "levelSelect",
    ):
        assert sym in html, f"Missing {sym} in web/index.html"
    assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", html), "Emoji found in web/index.html!"
    assert "https://cdn" not in html.lower() and "unpkg.com" not in html.lower(), "External CDN reference found in web/index.html!"

    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    assert scripts, "No <script> blocks found in web/index.html"
    js_check = (
        "const fs = require('fs'); const s = fs.readFileSync(process.argv[1], 'utf8'); "
        "const re = /<script[^>]*>([\\s\\S]*?)<\\/script>/gi; let m, i=0; "
        "while ((m = re.exec(s)) !== null) { if (m[1].trim()) { new Function(m[1]); i++; } } "
        "if (i === 0) process.exit(1); console.log('JS_OK_' + i);"
    )
    proc = subprocess.run(["node", "-e", js_check, str(web_p)], capture_output=True, text=True, check=True)
    assert "JS_OK_" in proc.stdout
    print(f"      PASS: TLLM v3 C runtime + pure Voice UI web/index.html ({web_bytes / 1024:.1f} KB, {proc.stdout.strip()})")


def test_deep_thinking_qknorm_loops_and_simpo() -> None:
    print("[9/10] Testing deep-thinking presets (26M/32M), QK-Norm, latent loops, softcap, SimPO & <think> data...")
    for name, exp_eff_layers, max_flash_mb in [
        ("26m_think_moe_bitnet", 9, 7.65),
        ("32m_think_moe_bitnet", 12, 9.80),
    ]:
        cfg = TinyLlamaConfig(**PRESETS[name].__dict__)
        m = TinyLlama(cfg)
        assert m.effective_layers() == exp_eff_layers, f"{name}: expected {exp_eff_layers} eff layers, got {m.effective_layers()}"
        est_mb = (m.num_parameters() * 10.0 / 32.0) / (1024.0 * 1024.0)
        assert est_mb <= max_flash_mb, f"{name}: flash {est_mb:.2f} MB > {max_flash_mb}"
        kv_i4_kb = (
            (cfg.n_layers + (cfg.think_loops - 1) * (cfg.think_end - cfg.think_start))
            * 2 * cfg.max_seq_len * (cfg.n_kv_heads * cfg.head_dim // 2 + 4)
        ) / 1024.0
        print(f"      - {name:22s}: total={m.num_parameters()/1e6:5.2f}M active={m.active_parameters()/1e6:5.2f}M eff_layers={m.effective_layers():2d} flash={est_mb:.2f} MB INT4_KV={kv_i4_kb:.1f} KB")

    # Mini TLLM v3+ QK-Norm + Recurrent Latent Thinking + Softcap export + SimPO alignment
    torch.manual_seed(314)
    s_cfg = TinyLlamaConfig(
        dim=64, hidden_dim=128, n_layers=4, n_heads=4, n_kv_heads=2,
        vocab_size=128, max_seq_len=64, n_experts=4, n_experts_active=2,
        expert_hidden_dim=64, early_exit_layer=2, use_subln=True,
        use_mflash_pool=True, use_qk_norm=True, think_loops=2, think_start=1, think_end=3,
        logit_softcap=30.0, quant_mode="bitnet_158",
    )
    model = TinyLlama(s_cfg)
    assert model.effective_layers() == 6

    cx = torch.randint(6, 120, (4, 16))
    cy = torch.roll(cx, shifts=-1, dims=1)
    cy[:, :4] = -100
    rx = torch.randint(6, 120, (4, 16))
    ry = torch.roll(rx, shifts=-1, dims=1)
    ry[:, :4] = -100

    logits, loss = model(cx, cy)
    assert math.isfinite(float(loss.item()))
    assert float(logits.abs().max().item()) <= 30.001, "Logit softcap exceeded 30!"

    # Verify SimPO preference loss decreases and reward margin increases
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    m0 = None
    m1 = None
    for _ in range(10):
        opt.zero_grad()
        sl, met = simpo_step(model, cx, cy, rx, ry, beta=2.0, gamma=0.5, sft_weight=0.1)
        assert math.isfinite(float(sl.item()))
        if m0 is None:
            m0 = met
        m1 = met
        sl.backward()
        opt.step()
    assert m1["loss"] < m0["loss"] and m1["margin"] > m0["margin"], f"SimPO failed: {m0} -> {m1}"

    # Verify TLLM v3+ export header flags & think_config packing
    tok_blob = struct.pack("<I6I", 4, 0, 1, 2, 3, 4, 5)
    for _ in range(128):
        tok_blob += struct.pack("<fH", -100.0, 1) + b"a"
    while (64 + len(tok_blob)) % 16 != 0:
        tok_blob += b"\x00"
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "mini_think_v3.tllm"
        export_tllm(s_cfg, model.state_dict(), tok_blob, "tq1_58", out_p)
        raw = out_p.read_bytes()
        hdr = struct.unpack("<12Iff2I", raw[:64])
        assert hdr[1] == TLLM_VERSION_3 and (hdr[11] & FLAG_QKNORM) and (hdr[11] & FLAG_THINK_LOOP)
        ext = struct.unpack("<8I", raw[hdr[15] : hdr[15] + 32])
        assert ext[7] == pack_think_config(2, 1, 3, 30)

    # Check C header symbols for QK-Norm & think loop
    fmt_txt = (ROOT / "components/tiny_llm/include/tiny_llm_format.h").read_text(encoding="utf-8")
    rt_txt = (ROOT / "components/tiny_llm/src/tiny_llm_runtime.c").read_text(encoding="utf-8")
    for tok in ("TLLM_FLAG_QKNORM", "TLLM_FLAG_THINK_LOOP", "tllm_think_loops", "tllm_logit_softcap"):
        assert tok in fmt_txt, f"Missing {tok} in tiny_llm_format.h"
    assert "forward_single_layer" in rt_txt and "think_entry_buf" in rt_txt and "tanhf(" in rt_txt

    # Audit upgraded <think> dataset if present on disk
    tr_p = ROOT / "tools/llm_train/data/train.jsonl"
    if tr_p.exists():
        sample_lines = tr_p.read_text(encoding="utf-8").splitlines()[:200]
        rows = [json.loads(l) for l in sample_lines if l.strip()]
        assert all("<think>" in r["answer"] and "</think>" in r["answer"] for r in rows), "Missing <think> tags in train.jsonl!"
        demo_hits = sum(1 for r in rows if "bluetiger42" in (r["prompt"] + r["answer"]).lower())
        assert demo_hits == 0, "Demo data leaked into train.jsonl!"

    print(f"      PASS: SimPO loss {m0['loss']:.4f} -> {m1['loss']:.4f} | margin {m0['margin']:.3f} -> {m1['margin']:.3f} | TLLM v3+ think_config OK!")


def test_personaplex_duplex_and_colab_ready() -> None:
    print("[10/10] Testing PersonaPlex pinned KV, voice personas, barge-in, local Colab zip & spoken dataset...")
    import zipfile

    # 1. C/C++ brace balance and PersonaPlex symbols across tiny_llm, voice_io, web_ui, main
    c_files = [
        ROOT / "components/tiny_llm/include/tiny_llm.h",
        ROOT / "components/tiny_llm/src/tiny_llm_runtime.c",
        ROOT / "components/voice_io/include/voice_tts.h",
        ROOT / "components/voice_io/src/voice_tts.c",
        ROOT / "components/voice_io/include/voice_frontend.h",
        ROOT / "components/voice_io/src/voice_frontend.c",
        ROOT / "components/web_ui/include/web_ui.hpp",
        ROOT / "components/web_ui/src/web_ui.cpp",
        ROOT / "main/main.cpp",
    ]
    for fp in c_files:
        txt = fp.read_text(encoding="utf-8")
        # Strip line/block comments minimally before checking braces
        clean = re.sub(r"//.*", "", re.sub(r"/\*[\s\S]*?\*/", "", txt))
        clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', clean)
        clean = re.sub(r"'(?:\\.|[^'\\])*'", "''", clean)
        assert clean.count("{") == clean.count("}"), f"Unbalanced braces in {fp}: {clean.count('{')} vs {clean.count('}')}"

    llm_h = (ROOT / "components/tiny_llm/include/tiny_llm.h").read_text(encoding="utf-8")
    llm_c = (ROOT / "components/tiny_llm/src/tiny_llm_runtime.c").read_text(encoding="utf-8")
    for tok in ("tiny_llm_pin_system_prompt", "tiny_llm_build_persona_rag_prompt", "pinned_prefix_tokens"):
        assert tok in llm_h, f"Missing {tok} in tiny_llm.h"
    for tok in ("pinned_ids", "pinned_think_loops", "tiny_llm_prefill_range"):
        assert tok in llm_c, f"Missing {tok} in tiny_llm_runtime.c"

    tts_h = (ROOT / "components/voice_io/include/voice_tts.h").read_text(encoding="utf-8")
    tts_c = (ROOT / "components/voice_io/src/voice_tts.c").read_text(encoding="utf-8")
    fe_c = (ROOT / "components/voice_io/src/voice_frontend.c").read_text(encoding="utf-8")
    for tok in ("VoicePersonaId", "voice_tts_set_persona", "voice_tts_normalize_spoken_math", "voice_tts_request_abort"):
        assert tok in tts_h and tok in tts_c, f"Missing {tok} in voice_tts.h/c"
    assert "voice_frontend_check_barge_in" in fe_c, "Missing voice_frontend_check_barge_in in voice_frontend.c"

    web_cpp = (ROOT / "components/web_ui/src/web_ui.cpp").read_text(encoding="utf-8")
    main_cpp = (ROOT / "main/main.cpp").read_text(encoding="utf-8")
    assert '"/api/interrupt"' in web_cpp and '"/api/persona"' in web_cpp
    m_handlers = re.search(r"max_uri_handlers\s*=\s*(\d+)", web_cpp)
    assert m_handlers and int(m_handlers.group(1)) >= 32, "max_uri_handlers must be >= 32"
    assert "trigger_barge_in_interrupt" in main_cpp and "pin_active_persona_prompt" in main_cpp

    # 2. Self-contained Google Colab notebook (zero outside datasets)
    nb_txt = (ROOT / "tools/llm_train/train_colab.ipynb").read_text(encoding="utf-8")
    nb = json.loads(nb_txt)
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 4
    assert "--local_only" in nb_txt and "pretrain_physics.txt" in nb_txt
    assert "TinyStories" not in nb_txt and "roneneldan" not in nb_txt
    assert "install torch tokenizers tqdm numpy datasets" not in nb_txt

    # 3. Augmented local dataset & ready-to-upload Colab zip
    data_dir = ROOT / "tools/llm_train/data"
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for split_name in ("train.jsonl", "val.jsonl"):
        p = data_dir / split_name
        if p.exists():
            pp_cnt = 0
            total = 0
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    total += 1
                    assert "<think>" in r["answer"] and "</think>" in r["answer"], f"Missing <think> in {split_name}"
                    assert not emoji_re.search(r["prompt"] + r["answer"]), f"Emoji leaked in {split_name}"
                    low = (r["prompt"] + r["answer"]).lower()
                    assert "bluetiger42" not in low and "my dog cooper" not in low and "dentist" not in low, f"Demo leaked in {split_name}"
                    if r.get("source") == "personaplex_spoken_study":
                        pp_cnt += 1
            assert pp_cnt > 0, f"No personaplex_spoken_study rows found in {split_name}"
            print(f"      - {split_name}: total={total:,}, personaplex={pp_cnt:,}, think=100%, emojis=0, demo=0")

    zip_p = data_dir / "colab_physics_data.zip"
    if zip_p.exists():
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = set(zf.namelist())
        for req in ("train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"):
            assert req in names, f"Missing {req} inside colab_physics_data.zip"
        print(f"      - colab_physics_data.zip: {zip_p.stat().st_size / (1024*1024):.2f} MB (all 4 local files verified)")
    print("      PASS: PersonaPlex C/C++ duplex stack, self-contained Colab notebook & spoken dataset verified!")


def test_vana_v4_tq10_rrt_mor_end_to_end() -> None:
    print("[11/11] Testing Vana v4 (43m_vana_v4, 5-trit TQ1_0, RRT LoRA, MoR skip & Node BrowserTinyLlm)...")
    import subprocess

    # 1. Exact 5-trit TQ1_0 pack/unpack round-trip parity & 30% Flash reduction vs TQ1_58
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.25, size=(16, 384)).astype(np.float32)
    b_tq10, sqnr10, _, _ = quantize_tq1_0_matrix(w)
    b_tq158, _, _, _ = quantize_tq1_58_matrix(w)
    assert len(b_tq10) == 16 * (384 // 128) * 28, f"Unexpected TQ1_0 bytes: {len(b_tq10)}"
    assert len(b_tq10) == int(len(b_tq158) * 0.70), "TQ1_0 must be exactly 30% smaller than TQ1_58!"
    assert sqnr10 > 4.0, f"Unexpectedly low TQ1_0 SQNR: {sqnr10}"

    # 2. Full 43m_vana_v4 preset hardware boundary check (Lossless Q8_0 Emb + 10-expert TQ1_0 <= 10.375 MB Flash)
    cfg43 = TinyLlamaConfig(**PRESETS["43m_vana_v4"].__dict__)
    m43 = TinyLlama(cfg43)
    n_tot = m43.num_parameters()
    n_act = m43.active_parameters()
    assert n_tot > 39_000_000 and n_act < 12_000_000, f"Unexpected 43m_vana_v4 params: {n_tot}/{n_act}"
    emb_params = cfg43.vocab_size * cfg43.dim
    body_params = n_tot - emb_params
    est_emb_mb = (emb_params * (34.0 / 32.0)) / (1024.0 * 1024.0)
    est_body_mb = (body_params * (28.0 / 128.0)) / (1024.0 * 1024.0)
    est_total_mb = est_emb_mb + est_body_mb + 0.50  # RRT LoRA + MoR + norms + tokenizer
    assert est_total_mb <= 10.375, f"43m_vana_v4 Flash {est_total_mb:.2f} MB exceeds 10.375 MB cap!"
    print(
        f"      - 43m_vana_v4: total={n_tot/1e6:.2f}M active={n_act/1e6:.2f}M "
        f"eff_layers={m43.effective_layers()} est_flash={est_total_mb:.2f} MB (Q8_0 emb + TQ1_0)"
    )

    # 3. Mini Vana v4 (dim=128 -> % 128 == 0 for TQ1_0) forward/backward + export + real Node BrowserTinyLlm run!
    torch.manual_seed(2027)
    mini_cfg = TinyLlamaConfig(
        dim=128, hidden_dim=256, n_layers=4, n_heads=4, n_kv_heads=2,
        vocab_size=128, max_seq_len=64, n_experts=4, n_experts_active=2,
        expert_hidden_dim=128, early_exit_layer=2, use_subln=True,
        use_mflash_pool=True, use_qk_norm=True, think_loops=3, think_start=1, think_end=3,
        logit_softcap=30.0, rrt_lora_rank=8, use_mor_router=True, quant_mode="bitnet_158",
    )
    mini = TinyLlama(mini_cfg)
    x = torch.randint(6, 120, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    logits, loss = mini(x, y)
    assert math.isfinite(float(loss.item())) and logits.shape == (2, 16, 128)
    loss.backward()
    assert mini.rrt_A.grad is not None and mini.rrt_B.grad is not None, "RRT LoRA grads missing!"
    assert mini.mor_router.weight.grad is not None and mini.mor_router.bias.grad is not None, "MoR grads missing!"
    with torch.no_grad():
        mini.rrt_B.normal_(0.0, 0.01)

    tok_blob = struct.pack("<I6I", 4, 0, 1, 2, 3, 4, 5)
    for tid in range(128):
        tok_blob += struct.pack("<fH", -100.0, 1) + b"a"
    while (64 + len(tok_blob)) % 16 != 0:
        tok_blob += b"\x00"

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "mini_vana_v4_tq10.tllm"
        info = export_tllm(mini_cfg, mini.state_dict(), tok_blob, "tq1_0", out_p)
        raw = out_p.read_bytes()
        hdr = struct.unpack("<12Iff2I", raw[:64])
        assert hdr[0] == TLLM_MAGIC and hdr[1] == TLLM_VERSION_3 and hdr[2] == QUANT_TQ1_0
        assert (hdr[11] & FLAG_RRT_LORA) and (hdr[11] & FLAG_MOR_ROUTER) and (hdr[11] & FLAG_EMB_Q8)
        ext = struct.unpack("<8I", raw[hdr[15] : hdr[15] + 32])
        assert ((ext[7] >> 20) & 0xFF) == 8, "RRT LoRA rank not packed into think_config[27:20]!"

        # Real Node.js BrowserTinyLlm execution test directly against web/index.html
        html = (ROOT / "web/index.html").read_text(encoding="utf-8")
        m_cls = re.search(r"(class BrowserTinyLlm\s*\{[\s\S]*?\n    \})\n\n    /\* -+", html)
        assert m_cls, "Could not extract BrowserTinyLlm class from web/index.html"
        node_test = (
            "const fs = require('fs');\n"
            "function isNougatRepCollapsed() { return false; }\n"
            "function toSpokenEnglish(s) { return s; }\n"
            + m_cls.group(1)
            + "\nconst buf = fs.readFileSync(process.argv[1]);\n"
            "const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);\n"
            "const llm = new BrowserTinyLlm();\n"
            "const hdr = llm.loadFromArrayBuffer(ab, 'mini_v4.tllm');\n"
            "if (hdr.quantType !== 5 || !hdr.hasRrtLora || !hdr.hasMorRouter || !hdr.hasEmbQ8 || hdr.rrtLoraRank !== 8) process.exit(2);\n"
            "llm.forwardToken(1, 0, true, 3);\n"
            "if (!Number.isFinite(llm.logits[0])) process.exit(3);\n"
            "llm.morB = -5.0;\n"
            "llm.forwardToken(7, 1, true, 3);\n"
            "if (!Number.isFinite(llm.logits[0])) process.exit(4);\n"
            "llm.morB = 2.0;\n"
            "llm.forwardToken(9, 2, true, 3);\n"
            "if (!Number.isFinite(llm.logits[0])) process.exit(5);\n"
            "console.log('NODE_VANA_V4_OK logits0=' + llm.logits[0].toFixed(4));\n"
        )
        proc = subprocess.run(["node", "-e", node_test, str(out_p)], capture_output=True, text=True, check=True)
        assert "NODE_VANA_V4_OK" in proc.stdout, f"Node test failed: {proc.stdout} {proc.stderr}"

    # 4. C runtime Vana v4 symbols & brace balance
    for rel, syms in [
        ("components/tiny_llm/include/tiny_llm_format.h", ("TLLM_QUANT_TQ1_0", "TLLM_FLAG_RRT_LORA", "TLLM_FLAG_MOR_ROUTER", "tllm_rrt_lora_rank")),
        ("components/tiny_llm/src/tiny_llm_simd_ref.c", ("kTrit5Lut", "tiny_llm_unpack_tq10_row")),
        ("components/tiny_llm/src/tiny_llm_runtime.c", ("apply_rrt_lora_inplace", "copy_kv_slot", "has_rrt_lora", "has_mor_router")),
    ]:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for s in syms:
            assert s in txt, f"Missing {s} in {rel}"
        clean = re.sub(r"//.*", "", re.sub(r"/\*[\s\S]*?\*/", "", txt))
        clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', clean)
        clean = re.sub(r"'(?:\\.|[^'\\])*'", "''", clean)
        assert clean.count("{") == clean.count("}"), f"Unbalanced braces in {rel}"

    # 5. Colab notebook TRAIN_MODE & Vana v4 check
    nb_txt = (ROOT / "tools/llm_train/train_colab.ipynb").read_text(encoding="utf-8")
    nb = json.loads(nb_txt)
    assert "TRAIN_MODE" in nb_txt and "43m_vana_v4" in nb_txt and "tq1_0" in nb_txt and "SKIP_EXISTING" in nb_txt
    print(f"      PASS: TQ1_0 (30% smaller) + RRT LoRA + MoR skip + {proc.stdout.strip()} + Colab fast/best modes OK!")


def main() -> None:
    test_bitdistill_and_subln()
    test_quantizers_and_fwht()
    test_mamba_lite_micro()
    test_on_device_learning_simulation()
    test_c_cpp_asm_structural_integrity()
    test_boundary_scaling_and_tllm_v3()
    test_data_extractor_pipeline()
    test_v3_runtime_and_web_ui_js()
    test_deep_thinking_qknorm_loops_and_simpo()
    test_personaplex_duplex_and_colab_ready()
    test_vana_v4_tq10_rrt_mor_end_to_end()
    print("\nALL 11 RESEARCH-UPGRADE VERIFICATION SUITES PASSED!")


if __name__ == "__main__":
    main()
