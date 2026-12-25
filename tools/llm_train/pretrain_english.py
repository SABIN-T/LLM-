"""
Stage 1 Generative Real-English Pre-Training for ESP32-S3 TinyLlama (11M).

Why Two-Stage Training makes an 11M ESP32-S3 model far more generative (at 0 KB extra RAM/Flash):
  - Stage 1 (this script): Pre-trains TinyLlama on clean, child-safe natural English prose
    streamed from Hugging Face `roneneldan/TinyStories` (~3-5M tokens) so the transformer
    learns genuine English grammar, synonyms, storytelling, and free-form sentence creation.
  - Stage 2 (`train.py --init_from checkpoints/tinyllama_11m_pretrained.pt`): Fine-tunes that
    fluent English checkpoint on your 80,000 Talking-Teacher Q&A pairs so it stays strictly
    grounded in uploaded PDFs and refuses cleanly when facts are missing.

Usage:
  1. Prepare clean English corpus (before BPE tokenizer so tokenizer learns real English words):
       python pretrain_english.py --prepare_only --stories 15000
  2. Train 4,096-vocab BPE tokenizer on both Talking-Teacher Q&A + English corpus:
       python train_tokenizer.py --vocab_size 4096 --extra_txt data/pretrain_english.txt
  3. Run Stage 1 generative pre-training on T4 GPU (~8-10 min):
       python pretrain_english.py --preset 11m --steps 2000 --batch_size 64
"""

import argparse
import math
import re
import time
from pathlib import Path
from typing import List

import torch
from tokenizers import Tokenizer
from tqdm import tqdm

from model import PRESETS, TinyLlama, TinyLlamaConfig


def clean_child_safe_english(text: str) -> str:
    """Keep clean ASCII English prose (zero emojis, normalized whitespace)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    return text


def prepare_english_corpus(out_txt: Path, max_stories: int, local_only: bool = False) -> bool:
    """Use local corpus directly (zero external downloads in --local_only mode)."""
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    if out_txt.exists() and out_txt.stat().st_size > 10_000:
        print(f"Using local pre-training corpus: {out_txt} ({out_txt.stat().st_size / 1e6:.2f} MB)")
        return True
    if local_only:
        print(f"Error: --local_only set, but local corpus not found or too small: {out_txt}")
        return False

    try:
        from datasets import load_dataset
    except ImportError:
        print("Notice: 'datasets' package not installed; skipping Stage 1 English pre-training.")
        return False

    try:
        print(f"Streaming up to {max_stories} clean English stories from roneneldan/TinyStories...")
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        written = 0
        with out_txt.open("w", encoding="utf-8") as f:
            for row in ds:
                raw = row.get("text", "")
                clean = clean_child_safe_english(raw)
                if 120 <= len(clean) <= 1800:
                    f.write(clean.replace("\n", " ") + "\n")
                    written += 1
                    if written >= max_stories:
                        break
        print(f"Saved {written:,} clean English texts to {out_txt} ({out_txt.stat().st_size / 1e6:.2f} MB)")
        return written >= 500
    except Exception as exc:
        print(f"Notice: Could not stream TinyStories ({exc}); Stage 2 fine-tuning will run standalone.")
        return False


def build_token_stream(txt_path: Path, tokenizer: Tokenizer, extra_txt: Path | None = None) -> torch.Tensor:
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    ids: List[int] = []
    sources = [txt_path]
    if extra_txt is not None and extra_txt.exists():
        sources.append(extra_txt)
    for src in sources:
        with src.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ids.append(bos_id)
                ids.extend(tokenizer.encode(line).ids)
                ids.append(eos_id)
    print(f"Tokenized Stage 1 corpus ({len(sources)} source(s)): {len(ids):,} tokens")
    return torch.tensor(ids, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 real-English pre-training for ESP32-S3 TinyLlama.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="11m")
    parser.add_argument("--stories", type=int, default=15000)
    default_corpus = Path("data/pretrain_physics.txt")
    if not default_corpus.exists():
        default_corpus = Path("data/pretrain_english.txt")
    parser.add_argument("--corpus", type=Path, default=default_corpus)
    parser.add_argument("--extra_corpus", type=Path, default=None, help="Optional extracted_pretrain.txt from extract_training_data.py")
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/tinyllama_11m_pretrained.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--local_only", action="store_true", help="Never download external datasets; require local corpus")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile fused kernels on CUDA")
    parser.add_argument("--prepare_only", action="store_true")
    args = parser.parse_args()

    ok = prepare_english_corpus(args.corpus, args.stories, local_only=args.local_only)
    if args.prepare_only or not ok:
        return

    if not args.tokenizer.exists():
        print(f"Tokenizer {args.tokenizer} not found; run train_tokenizer.py first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    token_stream = build_token_stream(args.corpus, tokenizer, extra_txt=args.extra_corpus)

    cfg: TinyLlamaConfig = TinyLlamaConfig(**PRESETS[args.preset].__dict__)
    cfg.vocab_size = tokenizer.get_vocab_size()
    seq_len = cfg.max_seq_len
    if len(token_stream) < seq_len + 2:
        print("English corpus too short for pre-training; skipping.")
        return

    model = TinyLlama(cfg).to(device)
    raw_model = model
    if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("Enabled torch.compile() fused kernels on CUDA.")
        except Exception as exc:
            print(f"Notice: torch.compile skipped ({exc}); using eager CUDA.")
    print(
        f"Stage 1 Pre-Training: preset={args.preset} | total={raw_model.num_parameters():,} | "
        f"active={raw_model.active_parameters():,} | steps={args.steps} | device={device}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = max(20, int(0.05 * args.steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    max_start = len(token_stream) - seq_len - 1
    model.train()
    t0 = time.time()
    print(f"[Stage 1/4 Pretrain] Total steps: {args.steps:,} (batch_size={args.batch_size})", flush=True)
    pbar = tqdm(range(1, args.steps + 1), desc="Stage 1 Pretrain")
    for step in pbar:
        starts = torch.randint(0, max_start, (args.batch_size,))
        batch = torch.stack([token_stream[s : s + seq_len] for s in starts])
        x = batch[:, :-1].contiguous().to(device, non_blocking=True)
        y = batch[:, 1:].contiguous().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % 100 == 0 or step == args.steps:
            elapsed = time.time() - t0
            eta = (elapsed / step) * (args.steps - step)
            em, es = divmod(int(elapsed), 60)
            rm, rs = divmod(int(eta), 60)
            pct = 100.0 * step / args.steps
            print(f"  [Stage 1] step {step:,}/{args.steps:,} ({pct:5.1f}%) | loss={loss.item():.4f} | elapsed {em:02d}:{es:02d} | time left {rm:02d}:{rs:02d}", flush=True)
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "preset": args.preset,
            "config": cfg.__dict__,
            "model_state_dict": raw_model.state_dict(),
            "stage": "pretrain_english",
            "steps": args.steps,
        },
        args.out,
    )
    print(f"Saved Stage 1 fluent-English pretrained checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
