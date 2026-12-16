"""
Generate a valid deterministic random-weight `.tllm` v1 binary (zero PyTorch dependency!)
for immediately verifying the ESP32-S3 C/SIMD runtime, batched-prefill parity, and tok/s
benchmarks before full GPU training.

Usage:
  python make_dummy_model.py --preset 11m --quant q4_0 --out dummy_11m_q4.tllm
  python make_dummy_model.py --preset tiny_test --quant q4_0 --out tiny_test_q4.tllm
"""

import argparse
import math
import random
import struct
from pathlib import Path

TLLM_MAGIC = 0x4D4C4C54
TLLM_VERSION = 1
QUANT_Q8_0 = 1
QUANT_Q4_0 = 2
GROUP_SIZE = 32

PRESETS = {
    "tiny_test": dict(dim=64, hidden_dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=256, max_seq_len=64),
    "6m":        dict(dim=288, hidden_dim=768, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256),
    "11m":       dict(dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256),
    "20m":       dict(dim=384, hidden_dim=1024, n_layers=12, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256),
}


def float_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def make_dummy_tokenizer(vocab_size: int) -> bytes:
    specials = ["<|pad|>", "<|bos|>", "<|eos|>", "<|facts|>", "<|q|>", "<|a|>"]
    pieces = []
    scores = []
    for i in range(vocab_size):
        if i < len(specials):
            pieces.append(specials[i].encode("utf-8"))
            scores.append(-1e6)
        elif i < len(specials) + 95:
            ch = chr(32 + (i - len(specials)))
            pieces.append(ch.encode("utf-8"))
            scores.append(-5000.0)
        elif i == len(specials) + 95:
            pieces.append(b"\n")
            scores.append(-5000.0)
        else:
            pieces.append(f"t{i}".encode("utf-8"))
            scores.append(-float(i))

    max_len = max(len(p) for p in pieces)
    out = bytearray()
    out += struct.pack("<I6I", max_len, 0, 1, 2, 3, 4, 5)
    for sc, p in zip(scores, pieces):
        out += struct.pack("<fH", sc, len(p))
        out += p
    while (64 + len(out)) % 16 != 0:
        out.append(0)
    return bytes(out)


def write_quant_matrix(f, rows: int, cols: int, quant_type: int, rng: random.Random) -> None:
    blocks_per_row = cols // GROUP_SIZE
    scale_bits = float_to_f16_bits(0.02 / math.sqrt(cols))
    scale_hdr = struct.pack("<H", scale_bits)
    for _ in range(rows * blocks_per_row):
        f.write(scale_hdr)
        if quant_type == QUANT_Q4_0:
            buf = bytearray(16)
            for j in range(16):
                q0 = rng.randint(-6, 6) + 8
                q1 = rng.randint(-6, 6) + 8
                buf[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
            f.write(buf)
        else:
            buf = bytearray(32)
            for j in range(32):
                buf[j] = rng.randint(-64, 64) & 0xFF
            f.write(buf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a synthetic .tllm binary for testing/benchmarking.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="11m")
    parser.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    quant_type = QUANT_Q4_0 if args.quant == "q4_0" else QUANT_Q8_0
    rng = random.Random(args.seed)

    tok_blob = make_dummy_tokenizer(cfg["vocab_size"])
    weights_offset = 64 + len(tok_blob)
    header = struct.pack(
        "<12Iff2I",
        TLLM_MAGIC,
        TLLM_VERSION,
        quant_type,
        GROUP_SIZE,
        cfg["dim"],
        cfg["hidden_dim"],
        cfg["n_layers"],
        cfg["n_heads"],
        cfg["n_kv_heads"],
        cfg["vocab_size"],
        cfg["max_seq_len"],
        1,  # tied_embeddings
        10000.0,
        1e-5,
        64,
        weights_offset,
    )

    kv_dim = cfg["n_kv_heads"] * (cfg["dim"] // cfg["n_heads"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(header)
        f.write(tok_blob)
        ones = struct.pack(f"<{cfg['dim']}f", *([1.0] * cfg["dim"]))
        for _ in range(cfg["n_layers"] * 2 + 1):
            f.write(ones)
        write_quant_matrix(f, cfg["vocab_size"], cfg["dim"], quant_type, rng)
        for _ in range(cfg["n_layers"]):
            write_quant_matrix(f, cfg["dim"], cfg["dim"], quant_type, rng)         # wq
            write_quant_matrix(f, kv_dim, cfg["dim"], quant_type, rng)             # wk
            write_quant_matrix(f, kv_dim, cfg["dim"], quant_type, rng)             # wv
            write_quant_matrix(f, cfg["dim"], cfg["dim"], quant_type, rng)         # wo
            write_quant_matrix(f, cfg["hidden_dim"], cfg["dim"], quant_type, rng)  # w1
            write_quant_matrix(f, cfg["hidden_dim"], cfg["dim"], quant_type, rng)  # w3
            write_quant_matrix(f, cfg["dim"], cfg["hidden_dim"], quant_type, rng)  # w2

    sz = args.out.stat().st_size
    print(f"Wrote synthetic model {args.out} ({sz:,} bytes = {sz / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
