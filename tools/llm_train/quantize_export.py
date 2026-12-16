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
QUANT_Q8_0 = 1
QUANT_Q4_0 = 2
GROUP_SIZE = 32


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and export TinyLlama to .tllm binary.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = TinyLlamaConfig(**ckpt["config"])
    sd = ckpt["model_state_dict"]

    quant_type = QUANT_Q4_0 if args.quant == "q4_0" else QUANT_Q8_0
    quant_fn = quantize_q4_0_matrix if args.quant == "q4_0" else quantize_q8_0_matrix

    tok_blob = serialize_tokenizer(args.tokenizer, cfg.vocab_size)
    tokenizer_offset = 64
    weights_offset = tokenizer_offset + len(tok_blob)
    assert weights_offset % 16 == 0

    flags = 1 if cfg.tied_embeddings else 0
    header = struct.pack(
        "<12Iff2I",
        TLLM_MAGIC,
        TLLM_VERSION,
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sqnrs: List[float] = []

    with args.out.open("wb") as f:
        f.write(header)
        f.write(tok_blob)

        # 1. FP32 RMSNorm weights
        for l in range(cfg.n_layers):
            f.write(sd[f"layers.{l}.rms_att.weight"].float().numpy().astype("<f4").tobytes())
            f.write(sd[f"layers.{l}.rms_ffn.weight"].float().numpy().astype("<f4").tobytes())
        f.write(sd["rms_final.weight"].float().numpy().astype("<f4").tobytes())

        # 2. Quantized token embeddings
        q_bytes, sqnr = quant_fn(sd["tok_embeddings.weight"].numpy())
        sqnrs.append(sqnr)
        f.write(q_bytes)

        # 3. Quantized layer projections in exact forward-pass streaming order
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
                q_bytes, sqnr = quant_fn(sd[key].numpy())
                sqnrs.append(sqnr)
                f.write(q_bytes)

        # 4. Optional untied LM head
        if not cfg.tied_embeddings:
            q_bytes, sqnr = quant_fn(sd["lm_head.weight"].numpy())
            sqnrs.append(sqnr)
            f.write(q_bytes)

    total_bytes = args.out.stat().st_size
    kv_bytes = cfg.n_layers * 2 * cfg.max_seq_len * (cfg.n_kv_heads * cfg.head_dim + 4)
    print(f"Exported {args.out} ({total_bytes:,} bytes = {total_bytes / (1024*1024):.2f} MB)")
    print(f"  Quantization     : {args.quant} (group_size={GROUP_SIZE}) | Mean SQNR: {np.mean(sqnrs):.2f} dB")
    print(f"  INT8 KV Cache RAM: {kv_bytes / 1024.0:.1f} KB (ctx={cfg.max_seq_len})")
    if total_bytes > 0xAE0000:
        print("  [WARNING] Model exceeds 10.875 MB llm_weights partition in partitions.csv!")


if __name__ == "__main__":
    main()
