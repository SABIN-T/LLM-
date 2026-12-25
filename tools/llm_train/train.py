"""
PyTorch training & grounded Q&A fine-tuning script for ESP32-S3 TinyLlama.

Trains a TinyLlama model (default: 11m preset, ~5.9 MB at Q4_0) with loss strictly
masked to the `<|a|> ... <|eos|>` answer span so the model learns to:
  - Fluently rewrite retrieved facts into concise spoken answers
  - Ignore irrelevant distractor facts
  - Refuse cleanly when the answer is missing from retrieved facts

Usage:
  python generate_dataset.py
  python train_tokenizer.py
  python train.py --preset 11m --epochs 6 --batch_size 64
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer
from tqdm import tqdm

from model import PRESETS, TinyLlama, TinyLlamaConfig, apply_nougat_anti_rep_perturbation


class GroundedQaDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer: Tokenizer, max_seq_len: int):
        self.samples: List[Tuple[List[int], List[int]]] = []
        self.max_seq_len = max_seq_len
        self.pad_id = tokenizer.token_to_id("<|pad|>")
        self.bos_id = tokenizer.token_to_id("<|bos|>")
        self.eos_id = tokenizer.token_to_id("<|eos|>")

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                prompt_ids = [self.bos_id] + tokenizer.encode(row["prompt"]).ids
                answer_ids = tokenizer.encode(row["answer"]).ids + [self.eos_id]

                full_ids = (prompt_ids + answer_ids)[:max_seq_len]
                # Causal LM shift: input = full[:-1], target = full[1:]
                # Mask prompt tokens with -100 so loss focuses 100% on faithful answer generation.
                inp = full_ids[:-1]
                tgt = full_ids[1:]
                prompt_mask_len = max(0, len(prompt_ids) - 1)
                for i in range(min(prompt_mask_len, len(tgt))):
                    tgt[i] = -100
                self.samples.append((inp, tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def make_dynamic_collate(pad_id: int, max_len: int):
    """Pad each batch only to ceil(longest_sample / 16) * 16 (~2x faster + ~40% less VRAM!)."""
    def _collate(batch):
        longest = max(len(inp) for inp, _ in batch)
        target_len = min(max_len, ((longest + 15) // 16) * 16)
        xs = [inp + [pad_id] * (target_len - len(inp)) for inp, _ in batch]
        ys = [tgt + [-100] * (target_len - len(tgt)) for _, tgt in batch]
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)
    return _collate


@torch.no_grad()
def evaluate(model: TinyLlama, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += float(loss.item())
        steps += 1
    model.train()
    return total_loss / max(1, steps)


@torch.no_grad()
def preview_generations(model: TinyLlama, tokenizer: Tokenizer, device: torch.device) -> None:
    import re
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    tests = [
        (
            "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Student.\n"
            "<|facts|>\n- The ground state energy of hydrogen is -13.6 eV.\n"
            "<|q|>What is the ground state energy of hydrogen?\n<|a|>"
        ),
        (
            "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.\n"
            "<|facts|>\n- Heisenberg uncertainty principle: Delta x times Delta p >= hbar / 2.\n"
            "<|q|>What does Heisenberg uncertainty mean?\n<|a|>"
        ),
    ]
    print("\n--- Validation Generation Samples ---")
    for prompt in tests:
        ids = [bos_id] + tokenizer.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=120, eos_id=eos_id, temperature=0.0)
        gen_ids = out[0, len(ids) :].tolist()
        if eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        spoken = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip() or raw
        print("Q:", prompt.split("<|q|>")[1].split("\n<|a|>")[0])
        print("Vana:", spoken)
    print("-------------------------------------\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train grounded TinyLlama for ESP32-S3.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="11m")
    parser.add_argument("--train_data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val_data", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    parser.add_argument("--init_from", type=Path, default=None, help="Optional pretrained .pt checkpoint")
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--anti_rep_prob", type=float, default=0.10, help="Nougat Sec. 5.4 token perturbation prob")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    # Copy preset config instead of mutating global PRESETS dict
    cfg: TinyLlamaConfig = TinyLlamaConfig(**PRESETS[args.preset].__dict__)
    cfg.vocab_size = tokenizer.get_vocab_size()
    model = TinyLlama(cfg).to(device)

    if args.init_from is not None and args.init_from.exists():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"Loaded Stage 1 pretrained weights from {args.init_from}")
    elif args.init_from is not None:
        print(f"Notice: {args.init_from} not found; training from scratch.")

    n_params = model.num_parameters()
    n_active = model.active_parameters()
    est_tq_mb = (n_params * 10.0 / 32.0) / (1024.0 * 1024.0)
    est_q4_mb = (n_params * 18.0 / 32.0) / (1024.0 * 1024.0)
    print(
        f"Model preset={args.preset} | total={n_params:,} | active={n_active:,} | "
        f"est TQ1_58={est_tq_mb:.2f} MB | est Q4_H={est_q4_mb:.2f} MB | device={device}"
    )

    raw_model = model
    if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, dynamic=True)
            print("Enabled torch.compile(dynamic=True) fused kernels on CUDA.")
        except Exception as exc:
            print(f"Notice: torch.compile skipped ({exc}); using eager CUDA.")

    train_ds = GroundedQaDataset(args.train_data, tokenizer, cfg.max_seq_len)
    val_ds = GroundedQaDataset(args.val_data, tokenizer, cfg.max_seq_len)
    dyn_collate = make_dynamic_collate(train_ds.pad_id, cfg.max_seq_len - 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=dyn_collate, num_workers=2 if device.type == "cuda" else 0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=dyn_collate, num_workers=2 if device.type == "cuda" else 0, pin_memory=(device.type == "cuda"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    t0 = time.time()
    global_step = 0
    print(f"[Stage 2/4 SFT] Epochs: {args.epochs} x {len(train_loader):,} steps/ep = {total_steps:,} total steps", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            if args.anti_rep_prob > 0.0:
                x = apply_nougat_anti_rep_perturbation(x, y, cfg.vocab_size, prob=args.anti_rep_prob)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            if global_step % 150 == 0 or global_step == total_steps:
                elapsed = time.time() - t0
                eta = (elapsed / global_step) * (total_steps - global_step)
                em, es = divmod(int(elapsed), 60)
                rm, rs = divmod(int(eta), 60)
                pct = 100.0 * global_step / total_steps
                print(f"  [Stage 2 Ep {epoch}/{args.epochs}] step {global_step:,}/{total_steps:,} ({pct:5.1f}%) | loss={loss.item():.4f} | elapsed {em:02d}:{es:02d} | time left {rm:02d}:{rs:02d}", flush=True)
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        val_loss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} validation loss: {val_loss:.4f}")
        preview_generations(raw_model, tokenizer, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = args.out_dir / f"tinyllama_{args.preset}_best.pt"
            torch.save(
                {
                    "config": cfg.__dict__,
                    "model_state_dict": raw_model.state_dict(),
                    "val_loss": val_loss,
                },
                ckpt_path,
            )
            print(f"Saved best checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()
