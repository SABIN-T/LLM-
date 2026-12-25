"""
Quantize a trained TinyLlama PyTorch checkpoint to Q4_0 (INT4) or Q8_0 (INT8)
and export a single self-contained `.tllm` v1 binary ready to flash to ESP32-S3.

Binary format (TLLM v1):
  - 64-byte little-endian header
  - Embedded 4,096-vocab BPE tokenizer table (padded to 16-byte boundary)
  - FP32 RMSNorm weights (loaded once into PSRAM on init)
  - Quantized row-major matrices in exact streaming order (group_size=32, FP16 scales):
      tok_embeddings -> [layer 0..L-1: wq, wk, wv, wo, w1, w3, w2] -> (optional lm_head)

Usage:
  python quantize_export.py --checkpoint checkpoints/tinyllama_11m_best.pt \
      --tokenizer data/tokenizer.json --quant q4_0 --out build/model_11m_q4.tllm
"""

import argparse
import json
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from model import TinyLlamaConfig

TLLM_MAGIC = 0x4D4C4C54  # "TLLM"
TLLM_VERSION = 1
TLLM_VERSION_2 = 2
TLLM_VERSION_3 = 3
QUANT_Q8_0 = 1
QUANT_Q4_0 = 2
QUANT_TQ1_58 = 3
QUANT_Q4_H = 4
QUANT_TQ1_0 = 5  # 5 trits/byte in 128-weight blocks (28 B / 128 = 1.75 bits/weight)
GROUP_SIZE = 32
TQ1_0_BLOCK_WEIGHTS = 128
TQ1_0_BLOCK_BYTES = 28
FLAG_TIED_EMB = 1 << 0
FLAG_SUBLN = 1 << 1
FLAG_INT4_KV = 1 << 2
FLAG_MOE = 1 << 3
FLAG_LEVER_EXIT = 1 << 4
FLAG_MFLASH_POOL = 1 << 5
FLAG_QKNORM = 1 << 6
FLAG_THINK_LOOP = 1 << 7
FLAG_RRT_LORA = 1 << 8
FLAG_MOR_ROUTER = 1 << 9
FLAG_EMB_Q8 = 1 << 10  # Keep tok_embeddings & lm_head in near-lossless Q8_0 (38 dB) for ternary models!


def pack_think_config(loops: int, start: int, end: int, softcap_int: int, rrt_rank: int = 0) -> int:
    """Pack latent-thinking, Gemma-3 softcap, and RRT LoRA rank into 32-bit TllmMoeExtHeader.think_config."""
    return (
        (max(1, int(loops)) & 0xF)
        | ((max(0, int(start)) & 0xF) << 4)
        | ((max(0, int(end)) & 0xF) << 8)
        | ((max(0, min(255, int(round(softcap_int)))) & 0xFF) << 12)
        | ((max(0, min(255, int(rrt_rank))) & 0xFF) << 20)
    )


def fwht_32_groups(w: np.ndarray) -> np.ndarray:
    """Orthonormal 32-point Fast Walsh-Hadamard Transform per group (Cactus Quants, 2610.38739v1)."""
    orig_shape = w.shape
    v = w.astype(np.float32).reshape(-1, 32).copy()
    step = 1
    while step < 32:
        stride = step * 2
        for i in range(0, 32, stride):
            a = v[:, i : i + step].copy()
            b = v[:, i + step : i + stride].copy()
            v[:, i : i + step] = a + b
            v[:, i + step : i + stride] = a - b
        step = stride
    v *= np.float32(1.0 / np.sqrt(32.0))
    return v.reshape(orig_shape)


def _metrics_db(orig: np.ndarray, recon: np.ndarray) -> Tuple[float, float, float]:
    diff = orig.astype(np.float32) - recon.astype(np.float32)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_err = float(np.max(np.abs(diff)))
    sig_pow = float(np.sum(orig.astype(np.float32) ** 2)) + 1e-12
    err_pow = float(np.sum(diff * diff)) + 1e-12
    sqnr_db = float(10.0 * np.log10(sig_pow / err_pow))
    return sqnr_db, rmse, max_err


def quantize_tq1_58_matrix(w: np.ndarray, group_size: int = GROUP_SIZE) -> Tuple[bytes, float, float, float]:
    """
    BitNet b1.58 ternary quantization (group_size=32, 10 bytes/block = 2.5 bits/weight packed):
      uint16 scale_f16 (absmean scale per 32-element group)
      uint8  trits[8]  (4 x 2-bit codes per byte: 0->-1, 1->0, 2->+1)
    """
    _, cols = w.shape
    assert cols % group_size == 0
    w32 = w.astype(np.float32).reshape(-1, group_size)
    scales_f16 = np.mean(np.abs(w32), axis=1).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scale = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    q = np.clip(np.round(w32 * inv_scale), -1, 1).astype(np.int8)

    recon = q.astype(np.float32) * scales_f32[:, None]
    sqnr_db, rmse, max_err = _metrics_db(w32, recon)

    u = (q + 1).astype(np.uint8)  # {0, 1, 2}
    packed = (
        (u[:, 0::4] & 0x03)
        | ((u[:, 1::4] & 0x03) << 2)
        | ((u[:, 2::4] & 0x03) << 4)
        | ((u[:, 3::4] & 0x03) << 6)
    )
    scale_bytes = scales_f16.view(np.uint16).astype("<u2").view(np.uint8).reshape(-1, 2)
    combined = np.concatenate([scale_bytes, packed], axis=1)  # [N_blocks, 10]
    return combined.tobytes(), sqnr_db, rmse, max_err


def quantize_tq1_0_matrix(w: np.ndarray) -> Tuple[bytes, float, float, float]:
    """
    Vana v4 5-trit-per-byte BitNet ternary packing (128-weight blocks, 28 bytes/block = 1.75 bits/weight):
      uint16 scale_f16 (absmean scale per 128-element block)
      uint8  trits[26] (25 bytes x 5 trits = 125 trits + 1 byte x 3 trits = 128 trits, base-3 in 0..242)
    Saves 30% Flash vs TQ1_58 with identical {-1, 0, +1} ternary alphabet and O(1) LUT decode.
    """
    _, cols = w.shape
    assert cols % TQ1_0_BLOCK_WEIGHTS == 0, f"TQ1_0 requires cols ({cols}) % 128 == 0"
    w128 = w.astype(np.float32).reshape(-1, TQ1_0_BLOCK_WEIGHTS)
    scales_f16 = np.mean(np.abs(w128), axis=1).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scale = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    q = np.clip(np.round(w128 * inv_scale), -1, 1).astype(np.int8)

    recon = q.astype(np.float32) * scales_f32[:, None]
    sqnr_db, rmse, max_err = _metrics_db(w128, recon)

    u = (q + 1).astype(np.uint16)  # {0, 1, 2}
    u5 = u[:, :125].reshape(-1, 25, 5)
    b25 = (
        u5[..., 0]
        + 3 * u5[..., 1]
        + 9 * u5[..., 2]
        + 27 * u5[..., 3]
        + 81 * u5[..., 4]
    ).astype(np.uint8)
    b_last = (u[:, 125] + 3 * u[:, 126] + 9 * u[:, 127] + 27 + 81).astype(np.uint8)[:, None]
    scale_bytes = scales_f16.view(np.uint16).astype("<u2").view(np.uint8).reshape(-1, 2)
    combined = np.concatenate([scale_bytes, b25, b_last], axis=1)  # [N_blocks, 28]
    return combined.tobytes(), sqnr_db, rmse, max_err


def quantize_q4_h_matrix(w: np.ndarray, group_size: int = GROUP_SIZE) -> Tuple[bytes, float, float, float]:
    """
    Hadamard-rotated Q4_0 with optimal group-norm clipping search (Cactus Quants, 2610.38739v1).
    Spreads weight outliers across all 32 entries via orthonormal FWHT-32 before quantization.
    """
    _, cols = w.shape
    assert cols % group_size == 0
    w_rot = fwht_32_groups(w).reshape(-1, group_size)
    max_abs = np.max(np.abs(w_rot), axis=1)

    # Search clipping multipliers [0.85, 0.90, 0.95, 1.00, 1.05] per group to minimize MSE
    best_err = np.full(w_rot.shape[0], np.inf, dtype=np.float32)
    best_scales_f16 = (max_abs / 7.0).astype(np.float16)
    best_q = np.zeros_like(w_rot, dtype=np.int8)

    for mult in (0.85, 0.90, 0.95, 1.00, 1.05):
        s_f16 = ((max_abs * mult) / 7.0).astype(np.float16)
        s_f32 = s_f16.astype(np.float32)
        inv_s = np.where(s_f32 > 0.0, 1.0 / s_f32, 0.0)[:, None]
        q_try = np.clip(np.round(w_rot * inv_s), -8, 7).astype(np.int8)
        r_try = q_try.astype(np.float32) * s_f32[:, None]
        err = np.sum((w_rot - r_try) ** 2, axis=1)
        better = err < best_err
        best_err[better] = err[better]
        best_scales_f16[better] = s_f16[better]
        best_q[better] = q_try[better]

    recon_rot = best_q.astype(np.float32) * best_scales_f16.astype(np.float32)[:, None]
    recon = fwht_32_groups(recon_rot.reshape(w.shape))
    sqnr_db, rmse, max_err = _metrics_db(w, recon)

    q_u8 = (best_q.astype(np.int16) + 8).astype(np.uint8)
    packed_nibbles = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)
    scale_bytes = best_scales_f16.view(np.uint16).astype("<u2").view(np.uint8).reshape(-1, 2)
    combined = np.concatenate([scale_bytes, packed_nibbles], axis=1)  # [N_blocks, 18]
    return combined.tobytes(), sqnr_db, rmse, max_err


def quantize_q4_0_matrix(w: np.ndarray, group_size: int = GROUP_SIZE) -> Tuple[bytes, float]:
    """
    Group-wise symmetric 4-bit quantization (signed [-8, +7], biased by +8 into nibbles).
    Layout per 32 weights (18 bytes):
      uint16 scale_f16  (max_abs / 7.0)
      uint8  qs[16]     (lo nibble = q[2j]+8, hi nibble = q[2j+1]+8)
    Returns (packed_bytes, sqnr_db).
    """
    rows, cols = w.shape
    assert cols % group_size == 0, f"cols={cols} must be divisible by group_size={group_size}"
    w32 = w.astype(np.float32).reshape(-1, group_size)
    max_abs = np.max(np.abs(w32), axis=1)
    scales_f16 = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    inv_scale = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    q = np.clip(np.round(w32 * inv_scale), -8, 7).astype(np.int8)

    # Measure reconstruction SQNR
    recon = q.astype(np.float32) * scales_f32[:, None]
    sig_pow = float(np.sum(w32 * w32)) + 1e-12
    err_pow = float(np.sum((w32 - recon) ** 2)) + 1e-12
    sqnr_db = 10.0 * np.log10(sig_pow / err_pow)

    # Pack nibbles: lo = q[:, 0::2] + 8, hi = q[:, 1::2] + 8
    q_u8 = (q.astype(np.int16) + 8).astype(np.uint8)
    packed_nibbles = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)  # [N_blocks, 16]
    scale_bytes = scales_f16.view(np.uint16).astype("<u2").view(np.uint8).reshape(-1, 2)

    combined = np.concatenate([scale_bytes, packed_nibbles], axis=1)  # [N_blocks, 18]
    return combined.tobytes(), sqnr_db


def quantize_q8_0_matrix(w: np.ndarray, group_size: int = GROUP_SIZE) -> Tuple[bytes, float]:
    """
    Group-wise symmetric 8-bit quantization (signed [-127, +127]).
    Layout per 32 weights (34 bytes):
      uint16 scale_f16  (max_abs / 127.0)
      int8   qs[32]
    """
    rows, cols = w.shape
    assert cols % group_size == 0
    w32 = w.astype(np.float32).reshape(-1, group_size)
    max_abs = np.max(np.abs(w32), axis=1)
    scales_f16 = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    inv_scale = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    q = np.clip(np.round(w32 * inv_scale), -127, 127).astype(np.int8)

    recon = q.astype(np.float32) * scales_f32[:, None]
    sig_pow = float(np.sum(w32 * w32)) + 1e-12
    err_pow = float(np.sum((w32 - recon) ** 2)) + 1e-12
    sqnr_db = 10.0 * np.log10(sig_pow / err_pow)

    scale_bytes = scales_f16.view(np.uint16).astype("<u2").view(np.uint8).reshape(-1, 2)
    combined = np.concatenate([scale_bytes, q.view(np.uint8)], axis=1)  # [N_blocks, 34]
    return combined.tobytes(), sqnr_db


def serialize_tokenizer(tokenizer_json_path: Path, vocab_size: int) -> bytes:
    """
    Extracts vocab pieces and BPE merge priority scores from HuggingFace tokenizer.json.
    Special tokens (0..5) get fixed IDs. Earlier BPE merges get higher scores so the C
    runtime's greedy pair-merge loop reproduces BPE encoding faithfully.
    """
    data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab_map = data["model"]["vocab"]
    merges = data["model"].get("merges", [])

    # Invert vocab: id -> piece string
    id_to_piece: List[str] = [""] * vocab_size
    for piece, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = piece

    # Assign merge scores: earlier merge rank -> higher score (0 is highest, negative decreases)
    scores = np.full(vocab_size, -1e6, dtype=np.float32)
    for rank, merge in enumerate(merges):
        if isinstance(merge, list):
            merged_piece = "".join(merge)
        else:
            merged_piece = merge.replace(" ", "")
        tid = vocab_map.get(merged_piece)
        if tid is not None and 0 <= tid < vocab_size:
            scores[tid] = -float(rank)

    # Convert Metaspace '▁' (U+2581) to literal ASCII space ' ' for ultra-simple C UTF-8 handling
    pieces_bytes: List[bytes] = []
    max_tok_len = 0
    for tid in range(vocab_size):
        piece = id_to_piece[tid].replace("\u2581", " ")
        b = piece.encode("utf-8")
        pieces_bytes.append(b)
        max_tok_len = max(max_tok_len, len(b))

    special_ids = [0, 1, 2, 3, 4, 5]  # pad, bos, eos, facts, q, a
    out = bytearray()
    out += struct.pack("<I6I", max_tok_len, *special_ids)
    for tid in range(vocab_size):
        b = pieces_bytes[tid]
        out += struct.pack("<fH", float(scores[tid]), len(b))
        out += b

    # Pad to 16-byte boundary
    while (64 + len(out)) % 16 != 0:
        out.append(0)
    return bytes(out)


def _row_bytes(cols: int, quant_type: int) -> int:
    if quant_type == QUANT_TQ1_0:
        assert cols % TQ1_0_BLOCK_WEIGHTS == 0, f"TQ1_0 requires cols ({cols}) % 128 == 0"
        return (cols // TQ1_0_BLOCK_WEIGHTS) * TQ1_0_BLOCK_BYTES
    blk = 10 if quant_type == QUANT_TQ1_58 else (18 if quant_type in (QUANT_Q4_0, QUANT_Q4_H) else 34)
    return (cols // GROUP_SIZE) * blk


def export_tllm(
    cfg: TinyLlamaConfig,
    sd: dict,
    tok_blob: bytes,
    quant_name: str,
    out_path: Path,
    min_snr_db: float = 12.0,
) -> dict:
    """Export a TinyLlama checkpoint as a TLLM v1, v2, or v3 (MoE/LEVER/MFlashKV/Vana v4) binary."""
    quant_map = {
        "q4_0": QUANT_Q4_0,
        "q8_0": QUANT_Q8_0,
        "tq1_58": QUANT_TQ1_58,
        "q4_h": QUANT_Q4_H,
        "tq1_0": QUANT_TQ1_0,
    }
    quant_type = quant_map[quant_name]

    def quant_matrix(mat: np.ndarray) -> Tuple[bytes, float, float, float]:
        if quant_name == "tq1_0":
            return quantize_tq1_0_matrix(mat)
        if quant_name == "tq1_58":
            return quantize_tq1_58_matrix(mat)
        if quant_name == "q4_h":
            return quantize_q4_h_matrix(mat)
        if quant_name == "q4_0":
            b, snr = quantize_q4_0_matrix(mat)
            return b, snr, 0.0, 0.0
        b, snr = quantize_q8_0_matrix(mat)
        return b, snr, 0.0, 0.0

    tokenizer_offset = 64
    weights_offset = tokenizer_offset + len(tok_blob)
    assert weights_offset % 16 == 0

    is_moe = cfg.n_experts > 1
    has_lever = 0 < cfg.early_exit_layer < cfg.n_layers
    has_mflash = bool(cfg.use_mflash_pool)
    has_qknorm = bool(getattr(cfg, "use_qk_norm", False))
    think_loops = int(getattr(cfg, "think_loops", 1))
    think_start = int(getattr(cfg, "think_start", 0))
    think_end = int(getattr(cfg, "think_end", 0))
    softcap = float(getattr(cfg, "logit_softcap", 0.0))
    has_think_loop = think_loops > 1 and 0 <= think_start < think_end <= cfg.n_layers
    rrt_rank = int(getattr(cfg, "rrt_lora_rank", 0)) if (has_think_loop and "rrt_A" in sd and "rrt_B" in sd) else 0
    has_rrt_lora = rrt_rank > 0
    has_mor_router = bool(getattr(cfg, "use_mor_router", False) and has_think_loop and "mor_router.weight" in sd)
    use_v3 = bool(
        is_moe or has_lever or has_mflash or has_qknorm or has_think_loop or softcap > 0.0
        or has_rrt_lora or has_mor_router or quant_name == "tq1_0"
    )
    # BitNet b1.58 / llama.cpp TQ1_0 rule: NEVER smash tok_embeddings/lm_head to 1.58-bit ternary (prevents gibberish!)
    use_emb_q8 = bool(use_v3 and quant_name == "tq1_0")
    use_v2 = bool((not use_v3) and (cfg.use_subln or quant_name in ("tq1_58", "q4_h")))
    version = TLLM_VERSION_3 if use_v3 else (TLLM_VERSION_2 if use_v2 else TLLM_VERSION)

    flags = (
        (FLAG_TIED_EMB if cfg.tied_embeddings else 0)
        | (FLAG_SUBLN if cfg.use_subln else 0)
        | (FLAG_MOE if is_moe else 0)
        | (FLAG_LEVER_EXIT if has_lever else 0)
        | (FLAG_MFLASH_POOL if has_mflash else 0)
        | (FLAG_QKNORM if has_qknorm else 0)
        | (FLAG_THINK_LOOP if has_think_loop else 0)
        | (FLAG_RRT_LORA if has_rrt_lora else 0)
        | (FLAG_MOR_ROUTER if has_mor_router else 0)
        | (FLAG_EMB_Q8 if use_emb_q8 else 0)
    )
    header = struct.pack(
        "<12Iff2I",
        TLLM_MAGIC,
        version,
        quant_type,
        GROUP_SIZE,
        cfg.dim,
        cfg.hidden_dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.vocab_size,
        cfg.max_seq_len,
        flags,
        float(cfg.rope_theta),
        float(cfg.rms_norm_eps),
        tokenizer_offset,
        weights_offset,
    )
    assert len(header) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sqnrs: List[float] = []
    warnings = 0
    hot_zone_bytes = 0
    cold_zone_bytes = 0
    expert_pack_bytes = 0
    kv_dim = cfg.n_kv_heads * cfg.head_dim

    def _to_np(key: str) -> np.ndarray:
        t = sd[key]
        return t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32)

    with out_path.open("wb") as f:
        f.write(header)
        f.write(tok_blob)

        if use_v3:
            row_d = _row_bytes(cfg.dim, quant_type)
            row_eh = _row_bytes(cfg.expert_hidden_dim, quant_type)
            if is_moe:
                expert_pack_bytes = (cfg.expert_hidden_dim * row_d * 2) + (cfg.dim * row_eh)
            think_cfg_u32 = pack_think_config(
                think_loops if has_think_loop else 1,
                think_start if has_think_loop else 0,
                think_end if has_think_loop else 0,
                int(round(softcap)) if softcap > 0.0 else 0,
                rrt_rank if has_rrt_lora else 0,
            )
            ext_hdr = struct.pack(
                "<8I",
                cfg.n_experts if is_moe else 0,
                cfg.n_experts_active if is_moe else 0,
                cfg.expert_hidden_dim if is_moe else 0,
                cfg.early_exit_layer if has_lever else 0,
                cfg.kv_block_size,
                cfg.kv_top_blocks,
                expert_pack_bytes,
                think_cfg_u32,
            )
            assert len(ext_hdr) == 32
            f.write(ext_hdr)

        # 1. FP32 RMSNorm weights
        for l in range(cfg.n_layers):
            f.write(_to_np(f"layers.{l}.rms_att.weight").astype("<f4").tobytes())
            f.write(_to_np(f"layers.{l}.rms_ffn.weight").astype("<f4").tobytes())
        f.write(_to_np("rms_final.weight").astype("<f4").tobytes())

        # 1b. Optional BitDistill SubLN RMSNorm weights
        if cfg.use_subln:
            for l in range(cfg.n_layers):
                f.write(_to_np(f"layers.{l}.attn.subln.weight").astype("<f4").tobytes())
                f.write(_to_np(f"layers.{l}.ffn.subln.weight").astype("<f4").tobytes())

        if use_v3:
            # 1c. Optional LEVER early-exit norm
            if has_lever:
                f.write(_to_np("rms_early_exit.weight").astype("<f4").tobytes())
            # 1d. Optional MoE router weights (FP32, row-major [n_experts, dim])
            if is_moe:
                for l in range(cfg.n_layers):
                    rw = _to_np(f"layers.{l}.ffn.router.weight").astype("<f4")
                    assert rw.shape == (cfg.n_experts, cfg.dim)
                    f.write(rw.tobytes())
            # 1e. Optional MFlashKV 4x Softmax Pool channel weights (FP32 [kv_dim])
            if has_mflash:
                for l in range(cfg.n_layers):
                    pw = _to_np(f"layers.{l}.attn.pool_w").astype("<f4")
                    assert pw.shape == (kv_dim,)
                    f.write(pw.tobytes())
            # 1f. Optional Gemma-3 / Qwen3 per-head QK-Norm weights (FP32 [head_dim])
            if has_qknorm:
                for l in range(cfg.n_layers):
                    qn = _to_np(f"layers.{l}.attn.q_norm.weight").astype("<f4")
                    kn = _to_np(f"layers.{l}.attn.k_norm.weight").astype("<f4")
                    assert qn.shape == (cfg.head_dim,) and kn.shape == (cfg.head_dim,)
                    f.write(qn.tobytes())
                    f.write(kn.tobytes())
            # 1g. Optional Huginn-style latent-thinking loop RMSNorm (FP32 [dim])
            if has_think_loop:
                tn = _to_np("think_norm.weight").astype("<f4")
                assert tn.shape == (cfg.dim,)
                f.write(tn.tobytes())
            # 1h. Optional Vana v4 RRT depth-wise per-loop LoRA (FP32 [think_loops, span, rank, dim] x 2)
            if has_rrt_lora:
                span = think_end - think_start
                ra = _to_np("rrt_A").astype("<f4")
                rb = _to_np("rrt_B").astype("<f4")
                assert ra.shape == (think_loops, span, rrt_rank, cfg.dim)
                assert rb.shape == (think_loops, span, rrt_rank, cfg.dim)
                f.write(ra.tobytes())
                f.write(rb.tobytes())
            # 1i. Optional Vana v4 MoR token-level recursion router (FP32 [dim] + [1] bias)
            if has_mor_router:
                mw = _to_np("mor_router.weight").astype("<f4").reshape(cfg.dim)
                mb = _to_np("mor_router.bias").astype("<f4").reshape(1)
                f.write(mw.tobytes())
                f.write(mb.tobytes())

            # 2. Selective Persistence HOT ZONE (contiguous for 1-shot PSRAM pinning):
            #    tok_embeddings -> all attention [wq, wk, wv, wo] -> optional lm_head
            hot_start = f.tell()
            if use_emb_q8:
                q_bytes, sqnr = quantize_q8_0_matrix(_to_np("tok_embeddings.weight"))
                rmse, max_err = 0.0, 0.0
            else:
                q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np("tok_embeddings.weight"))
            sqnrs.append(sqnr)
            f.write(q_bytes)
            if sqnr < min_snr_db:
                print(f"  [SNR WARN] tok_embeddings: SQNR={sqnr:.2f} dB RMSE={rmse:.5f} MaxErr={max_err:.5f}")
                warnings += 1

            for l in range(cfg.n_layers):
                for key in (
                    f"layers.{l}.attn.wq.weight",
                    f"layers.{l}.attn.wk.weight",
                    f"layers.{l}.attn.wv.weight",
                    f"layers.{l}.attn.wo.weight",
                ):
                    q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np(key))
                    sqnrs.append(sqnr)
                    f.write(q_bytes)
                    if sqnr < min_snr_db:
                        print(f"  [SNR WARN] {key}: SQNR={sqnr:.2f} dB RMSE={rmse:.5f} MaxErr={max_err:.5f}")
                        warnings += 1

            if not cfg.tied_embeddings:
                if use_emb_q8:
                    q_bytes, sqnr = quantize_q8_0_matrix(_to_np("lm_head.weight"))
                else:
                    q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np("lm_head.weight"))
                sqnrs.append(sqnr)
                f.write(q_bytes)
            hot_zone_bytes = f.tell() - hot_start

            # 3. Contiguous Expert-Pack COLD ZONE (SSD-LLaMA single-burst layout)
            cold_start = f.tell()
            if is_moe:
                for l in range(cfg.n_layers):
                    for e in range(cfg.n_experts):
                        ep_start = f.tell()
                        for key in (
                            f"layers.{l}.ffn.experts.{e}.w1.weight",
                            f"layers.{l}.ffn.experts.{e}.w3.weight",
                            f"layers.{l}.ffn.experts.{e}.w2.weight",
                        ):
                            q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np(key))
                            sqnrs.append(sqnr)
                            f.write(q_bytes)
                            if sqnr < min_snr_db:
                                print(f"  [SNR WARN] {key}: SQNR={sqnr:.2f} dB RMSE={rmse:.5f} MaxErr={max_err:.5f}")
                                warnings += 1
                        assert (f.tell() - ep_start) == expert_pack_bytes
            else:
                for l in range(cfg.n_layers):
                    for key in (
                        f"layers.{l}.ffn.w1.weight",
                        f"layers.{l}.ffn.w3.weight",
                        f"layers.{l}.ffn.w2.weight",
                    ):
                        q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np(key))
                        sqnrs.append(sqnr)
                        f.write(q_bytes)
                        if sqnr < min_snr_db:
                            print(f"  [SNR WARN] {key}: SQNR={sqnr:.2f} dB RMSE={rmse:.5f} MaxErr={max_err:.5f}")
                            warnings += 1
            cold_zone_bytes = f.tell() - cold_start
        else:
            # Legacy v1 / v2 exact streaming order (100% backward compatible)
            q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np("tok_embeddings.weight"))
            sqnrs.append(sqnr)
            f.write(q_bytes)
            if sqnr < min_snr_db:
                print(f"  [SNR WARN] tok_embeddings: SQNR={sqnr:.2f} dB RMSE={rmse:.5f} MaxErr={max_err:.5f}")
                warnings += 1

            for l in range(cfg.n_layers):
                for key in [
                    f"layers.{l}.attn.wq.weight",
                    f"layers.{l}.attn.wk.weight",
                    f"layers.{l}.attn.wv.weight",
                    f"layers.{l}.attn.wo.weight",
                    f"layers.{l}.ffn.w1.weight",
                    f"layers.{l}.ffn.w3.weight",
                    f"layers.{l}.ffn.w2.weight",
                ]:
                    q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np(key))
                    sqnrs.append(sqnr)
                    f.write(q_bytes)
                    if sqnr < min_snr_db:
                        print(f"  [SNR WARN] {key}: SQNR={sqnr:.2f} dB RMSE={rmse:.5f} MaxErr={max_err:.5f}")
                        warnings += 1

            if not cfg.tied_embeddings:
                q_bytes, sqnr, rmse, max_err = quant_matrix(_to_np("lm_head.weight"))
                sqnrs.append(sqnr)
                f.write(q_bytes)

    total_bytes = out_path.stat().st_size
    kv_bytes = cfg.n_layers * 2 * cfg.max_seq_len * (kv_dim + 4)
    return {
        "version": version,
        "flags": flags,
        "total_bytes": total_bytes,
        "hot_zone_bytes": hot_zone_bytes,
        "cold_zone_bytes": cold_zone_bytes,
        "expert_pack_bytes": expert_pack_bytes,
        "mean_sqnr_db": float(np.mean(sqnrs)) if sqnrs else 0.0,
        "warnings": warnings,
        "kv_int8_bytes": kv_bytes,
        "kv_int4_bytes": kv_bytes // 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and export TinyLlama to .tllm binary.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--quant", choices=["q4_0", "q8_0", "tq1_58", "q4_h", "tq1_0"], default="q4_0")
    parser.add_argument("--min_snr_db", type=float, default=12.0, help="te-comp per-layer SNR warning threshold")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = TinyLlamaConfig(**ckpt["config"])
    sd = ckpt["model_state_dict"]
    tok_blob = serialize_tokenizer(args.tokenizer, cfg.vocab_size)
    info = export_tllm(cfg, sd, tok_blob, args.quant, args.out, min_snr_db=args.min_snr_db)

    total_bytes = info["total_bytes"]
    print(f"Exported {args.out} ({total_bytes:,} bytes = {total_bytes / (1024*1024):.2f} MB) [TLLM v{info['version']}]")
    print(
        f"  Quantization     : {args.quant} (group_size={GROUP_SIZE}, SubLN={cfg.use_subln}, "
        f"MoE={cfg.n_experts}x{cfg.expert_hidden_dim}, LEVER={cfg.early_exit_layer}, MFlash={cfg.use_mflash_pool})"
    )
    print(f"  Mean SQNR        : {info['mean_sqnr_db']:.2f} dB | Warnings: {info['warnings']}")
    if info["version"] == TLLM_VERSION_3:
        print(
            f"  Hot PSRAM Zone   : {info['hot_zone_bytes'] / (1024*1024):.2f} MB | "
            f"Cold Flash Zone  : {info['cold_zone_bytes'] / (1024*1024):.2f} MB | "
            f"Expert-Pack Size : {info['expert_pack_bytes'] / 1024:.1f} KB"
        )
    print(
        f"  INT8 KV Cache RAM: {info['kv_int8_bytes'] / 1024.0:.1f} KB | "
        f"INT4 KV Cache RAM: {info['kv_int4_bytes'] / 1024.0:.1f} KB (ctx={cfg.max_seq_len})"
    )
    if total_bytes > 0xAE0000:
        print("  [WARNING] Model exceeds 10.875 MB llm_weights partition in partitions.csv!")


if __name__ == "__main__":
    main()
