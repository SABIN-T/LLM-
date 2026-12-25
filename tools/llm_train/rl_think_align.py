"""
SimPO (Simple Preference Optimization) Reasoning Alignment for ESP32-S3 TinyLlama.

Aligns a `<think>...</think>` SFT / BitDistill checkpoint toward crisp, grounded,
ChatGPT/Gemini/Qwen3-style reasoning traces WITHOUT needing a second reference model
in VRAM (zero extra memory overhead!):

  L_simpo = -logsigmoid(beta * (avg_logp(chosen) - avg_logp(rejected) - gamma))
            + sft_weight * CE(chosen)

Auto-builds `(chosen, rejected)` reasoning pairs directly from `data/train.jsonl`:
  - chosen   : clean grounded `<think>...</think>` + structured answer
  - rejected : corrupted negative (missing `<think>`, echoed repetition loop, or wrong-fact answer)

Usage (Colab T4 GPU):
  python rl_think_align.py --checkpoint checkpoints/tinyllama_26m_think_moe_bitnet_best.pt \
      --train_data data/train.jsonl --tokenizer data/tokenizer.json \
      --steps 400 --batch_size 16 --lr 5e-5 \
      --out checkpoints/tinyllama_26m_think_moe_bitnet_simpo.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import TinyLlama, TinyLlamaConfig


def sequence_avg_logprob(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute length-normalized average log-probability over non-masked target tokens."""
    B, T, V = logits.shape
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = (targets != -100)
    safe_tgt = targets.clamp(min=0)
    tok_lp = log_probs.gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp * mask.float()
    lengths = mask.float().sum(dim=-1).clamp(min=1.0)
    return tok_lp.sum(dim=-1) / lengths


def simpo_step(
    model: TinyLlama,
    chosen_x: torch.Tensor,
    chosen_y: torch.Tensor,
    rejected_x: torch.Tensor,
    rejected_y: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.1,
) -> Tuple[torch.Tensor, dict]:
    """Single reference-free SimPO preference optimization step."""
    c_logits, c_ce = model(chosen_x, chosen_y)
    r_logits, _ = model(rejected_x, None)

    c_lp = sequence_avg_logprob(c_logits, chosen_y)
    r_lp = sequence_avg_logprob(r_logits, rejected_y)

    margin = c_lp - r_lp
    pref_loss = -F.logsigmoid(beta * (margin - gamma)).mean()
    loss = pref_loss + sft_weight * (c_ce if c_ce is not None else 0.0)
    reward_acc = float((margin > 0.0).float().mean().item())
    return loss, {
        "loss": float(loss.item()),
        "pref_loss": float(pref_loss.item()),
        "margin": float(margin.mean().item()),
        "reward_acc": reward_acc,
    }


def make_rejected_answer(chosen_ans: str, alt_ans: str, rng: random.Random, has_facts: bool = False) -> str:
    """Generate a realistic negative response (false refusal, repetition loop, garble, missing <think>, or wrong fact)."""
    r = rng.random()
    is_chosen_refusal = "don't cover that" in chosen_ans.lower()
    if has_facts and (not is_chosen_refusal) and r < 0.25:
        # Negative 0: false refusal when the answer IS present in <|facts|>!
        return "<think>1. Check notes.</think>\nI want to stay honest with you—your uploaded notes don't cover that question yet."
    if r < 0.45 and "</think>" in chosen_ans:
        # Negative 1: skips thinking entirely and outputs terse/unreasoned tail
        tail = chosen_ans.split("</think>", 1)[1].strip()
        words = tail.split()
        return " ".join(words[: max(4, len(words) // 2)])
    if r < 0.72:
        # Negative 2: degenerate repetition loop (teaches Nougat-style anti-loop preference!)
        base = chosen_ans.split("</think>")[-1].strip()
        frag = " ".join(base.split()[:6]) or "The answer is"
        return f"{frag}. {frag}. {frag}. {frag}."
    if r < 0.88:
        # Negative 3: leaked scratchpad / garbled OCR symbol-soup (teaches zero-noise preference!)
        return "1. Identify topic State Physics units:0 over 2 L, level equals unknown. 2. Verify whilecOL plus 3ot|pluu."
    # Negative 4: off-topic / wrong-fact answer
    return alt_ans.split("</think>")[-1].strip() or "I am guessing something unrelated."


class SimpoPairDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_seq_len: int, max_pairs: int = 8000, seed: int = 42):
        rng = random.Random(seed)
        rows = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if len(rows) > max_pairs:
            rows = rng.sample(rows, k=max_pairs)
        answers_pool = [r["answer"] for r in rows]

        self.pad_id = tokenizer.token_to_id("<|pad|>") or 0
        self.bos_id = tokenizer.token_to_id("<|bos|>") or 1
        self.eos_id = tokenizer.token_to_id("<|eos|>") or 2
        self.max_seq_len = max_seq_len
        self.pairs: List[Tuple[List[int], List[int], List[int], List[int]]] = []

        for r in rows:
            p_ids = [self.bos_id] + tokenizer.encode(r["prompt"]).ids
            c_ids = tokenizer.encode(r["answer"]).ids + [self.eos_id]
            # Use real logged mistake (`rejected`) from Vana self-learning if present!
            has_facts = "- (none)" not in r["prompt"]
            rej_txt = r.get("rejected") or make_rejected_answer(r["answer"], rng.choice(answers_pool), rng, has_facts=has_facts)
            r_ids = tokenizer.encode(rej_txt).ids + [self.eos_id]

            def pack(ans_ids: List[int]) -> Tuple[List[int], List[int]]:
                full = (p_ids + ans_ids)[:max_seq_len]
                inp, tgt = full[:-1], full[1:]
                pm = max(0, len(p_ids) - 1)
                for i in range(min(pm, len(tgt))):
                    tgt[i] = -100
                return inp, tgt

            cx, cy = pack(c_ids)
            rx, ry = pack(r_ids)
            self.pairs.append((cx, cy, rx, ry))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        return self.pairs[idx]


def make_simpo_dynamic_collate(pad_id: int, max_len: int):
    def _collate(batch):
        longest = max(max(len(cx), len(rx)) for cx, _, rx, _ in batch)
        tlen = min(max_len, ((longest + 15) // 16) * 16)
        cxs = [cx + [pad_id] * (tlen - len(cx)) for cx, _, _, _ in batch]
        cys = [cy + [-100] * (tlen - len(cy)) for _, cy, _, _ in batch]
        rxs = [rx + [pad_id] * (tlen - len(rx)) for _, _, rx, _ in batch]
        rys = [ry + [-100] * (tlen - len(ry)) for _, _, _, ry in batch]
        return (
            torch.tensor(cxs, dtype=torch.long),
            torch.tensor(cys, dtype=torch.long),
            torch.tensor(rxs, dtype=torch.long),
            torch.tensor(rys, dtype=torch.long),
        )
    return _collate


def main() -> None:
    parser = argparse.ArgumentParser(description="SimPO reference-free reasoning alignment for TinyLlama.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train_data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--sft_weight", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = TinyLlamaConfig(**ckpt["config"])
    model = TinyLlama(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.train()

    tok = Tokenizer.from_file(str(args.tokenizer))
    ds = SimpoPairDataset(args.train_data, tok, cfg.max_seq_len)
    dyn_collate = make_simpo_dynamic_collate(ds.pad_id, cfg.max_seq_len - 1)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=dyn_collate, num_workers=2 if device.type == "cuda" else 0, pin_memory=(device.type == "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = 0
    t0 = time.time()
    print(f"[Stage 4/4 SimPO] Total steps: {args.steps:,} (batch_size={args.batch_size})", flush=True)
    while step < args.steps:
        for cx, cy, rx, ry in loader:
            cx, cy, rx, ry = cx.to(device, non_blocking=True), cy.to(device, non_blocking=True), rx.to(device, non_blocking=True), ry.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, m = simpo_step(model, cx, cy, rx, ry, beta=args.beta, gamma=args.gamma, sft_weight=args.sft_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 25 == 0 or step == args.steps:
                elapsed = time.time() - t0
                eta = (elapsed / step) * (args.steps - step)
                em, es = divmod(int(elapsed), 60)
                rm, rs = divmod(int(eta), 60)
                pct = 100.0 * step / args.steps
                print(f"  [Stage 4] step {step:,}/{args.steps:,} ({pct:5.1f}%) | loss={m['loss']:.4f} margin={m['margin']:.3f} acc={m['reward_acc']*100:.1f}% | elapsed {em:02d}:{es:02d} | time left {rm:02d}:{rs:02d}", flush=True)
            if step >= args.steps:
                break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "model_state_dict": model.state_dict()}, args.out)
    print(f"Saved SimPO-aligned thinking checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
