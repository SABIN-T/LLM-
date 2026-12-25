"""
BitDistill 3-Stage Distillation Trainer (arXiv:2510.13998v1) for ESP32-S3 TinyLlama.

Transforms a full-precision TinyLlama checkpoint into a variance-stabilized SubLN
1.58-bit ternary BitNet (`bitnet_158` -> ~2.8 MB, 100% PSRAM-resident on ESP32-S3!)
or group-32 Q4_0 QAT (`q4_qat`) student using:
  - Stage 1: SubLN variance stabilization (before attn.wo & ffn.w2)
  - Stage 2: Continued pre-training / warm-up in quantized space
  - Stage 3: Dual Knowledge Distillation:
      (a) Logits KL-divergence (temperature tau)
      (b) Single-layer MiniLM self-relational Q/K/V attention distillation (L_AD)

Usage:
  python bitdistill.py --preset 11m_bitnet --teacher checkpoints/tinyllama_11m_best.pt \
      --train_data data/train.jsonl --tokenizer data/tokenizer.json \
      --epochs 4 --out checkpoints/tinyllama_11m_bitnet_best.pt
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import PRESETS, TinyLlama, TinyLlamaConfig, apply_nougat_anti_rep_perturbation


def kl_logits_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temp: float = 2.0,
    targets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BitDistill Eq. (8)-(9): temperature-scaled KL divergence over valid answer tokens (FP32-safe under AMP)."""
    s_flat = student_logits.reshape(-1, student_logits.size(-1))
    t_flat = teacher_logits.reshape(-1, teacher_logits.size(-1))
    if targets is not None:
        mask = targets.reshape(-1) != -100
        if bool(mask.any()):
            s_flat = s_flat[mask]
            t_flat = t_flat[mask]
    p_t = F.softmax(t_flat.float() / temp, dim=-1)
    log_p_s = F.log_softmax(s_flat.float() / temp, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp)


def attention_relation_loss(
    student_rels: List[torch.Tensor], teacher_rels: List[torch.Tensor]
) -> torch.Tensor:
    """BitDistill / MiniLM Eq. (11)-(12): KL over Q-Q^T, K-K^T, V-V^T relational maps (FP32-safe under AMP)."""
    total = torch.zeros((), device=student_rels[0].device, dtype=torch.float32)
    for r_s, r_t in zip(student_rels, teacher_rels):
        rs_f = r_s.float()
        rt_f = r_t.float()
        if rs_f.shape != rt_f.shape:
            rs_f = rs_f.mean(dim=1)
            rt_f = rt_f.mean(dim=1)
        log_rs = rs_f.clamp(min=1e-7).log().reshape(-1, rs_f.size(-1))
        rt = rt_f.clamp(min=1e-7).reshape(-1, rt_f.size(-1))
        total = total + F.kl_div(log_rs, rt, reduction="batchmean")
    return total / float(len(student_rels))


def build_student_from_teacher(
    teacher_cfg: TinyLlamaConfig,
    teacher_sd: dict,
    quant_mode: str = "bitnet_158",
    use_subln: bool = True,
    student_cfg: Optional[TinyLlamaConfig] = None,
) -> TinyLlama:
    if student_cfg is None:
        student_cfg = TinyLlamaConfig(
            dim=teacher_cfg.dim,
            hidden_dim=teacher_cfg.hidden_dim,
            n_layers=teacher_cfg.n_layers,
            n_heads=teacher_cfg.n_heads,
            n_kv_heads=teacher_cfg.n_kv_heads,
            vocab_size=teacher_cfg.vocab_size,
            max_seq_len=teacher_cfg.max_seq_len,
            rms_norm_eps=teacher_cfg.rms_norm_eps,
            rope_theta=teacher_cfg.rope_theta,
            tied_embeddings=teacher_cfg.tied_embeddings,
            dropout=teacher_cfg.dropout,
            use_subln=use_subln,
            quant_mode=quant_mode,
        )
    else:
        student_cfg = TinyLlamaConfig(**student_cfg.__dict__)
        student_cfg.vocab_size = teacher_cfg.vocab_size
        student_cfg.use_subln = use_subln
        student_cfg.quant_mode = quant_mode

    student = TinyLlama(student_cfg)
    # Non-strict load initializes matching weights (embeddings, attention, norms); move to CPU cleanly for device safety
    load_sd = {
        k: v.detach().cpu()
        for k, v in teacher_sd.items()
        if k in student.state_dict() and student.state_dict()[k].shape == v.shape
    }
    student.load_state_dict(load_sd, strict=False)

    # Dense teacher -> Sparse MoE student: upcycle FFN slices with tiny symmetry-breaking noise
    if student_cfg.n_experts > 1 and teacher_cfg.n_experts <= 1:
        eh = student_cfg.expert_hidden_dim
        with torch.no_grad():
            for l in range(min(teacher_cfg.n_layers, student_cfg.n_layers)):
                tw1 = teacher_sd.get(f"layers.{l}.ffn.w1.weight")
                tw3 = teacher_sd.get(f"layers.{l}.ffn.w3.weight")
                tw2 = teacher_sd.get(f"layers.{l}.ffn.w2.weight")
                if tw1 is None or tw3 is None or tw2 is None:
                    continue
                for e, exp in enumerate(student.layers[l].ffn.experts):
                    # Staggered slice wrap so experts diversify cleanly across hidden dims (strict device/dtype match!)
                    if tw1.size(0) >= eh:
                        dev, dt = exp.w1.weight.device, exp.w1.weight.dtype
                        t1 = tw1.detach().to(device=dev, dtype=dt)
                        t3 = tw3.detach().to(device=dev, dtype=dt)
                        t2 = tw2.detach().to(device=dev, dtype=dt)
                        start = ((e * eh) // 2) % max(1, t1.size(0) - eh + 1)
                        exp.w1.weight.copy_(t1[start : start + eh] + 1e-3 * torch.randn_like(exp.w1.weight))
                        exp.w3.weight.copy_(t3[start : start + eh] + 1e-3 * torch.randn_like(exp.w3.weight))
                        exp.w2.weight.copy_(t2[:, start : start + eh] + 1e-3 * torch.randn_like(exp.w2.weight))
    return student


def bitdistill_step(
    teacher: TinyLlama,
    student: TinyLlama,
    input_ids: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    alpha_ce: float = 0.4,
    alpha_kd: float = 0.4,
    alpha_ad: float = 0.2,
    temp: float = 2.0,
    rel_layer_idx: int = -1,
    anti_rep_prob: float = 0.0,
) -> Tuple[torch.Tensor, dict]:
    """Run one BitDistill optimization step combining CE + Logits KL + Attention Relation KD + MoE/LEVER aux."""
    s_inp = input_ids
    if anti_rep_prob > 0.0 and targets is not None:
        s_inp = apply_nougat_anti_rep_perturbation(
            input_ids, targets, student.cfg.vocab_size, prob=anti_rep_prob
        )
    with torch.no_grad():
        t_logits, _, t_rels = teacher(
            input_ids, targets=None, return_attn_relations=True, rel_layer_idx=rel_layer_idx
        )
    s_logits, s_ce, s_rels = student(
        s_inp, targets=targets, return_attn_relations=True, rel_layer_idx=rel_layer_idx
    )

    l_kd = kl_logits_loss(s_logits, t_logits, temp, targets=targets)
    l_ad = attention_relation_loss(s_rels, t_rels)
    if s_ce is None:
        loss = alpha_kd * l_kd + alpha_ad * l_ad
        ce_val = 0.0
    else:
        loss = alpha_ce * s_ce + alpha_kd * l_kd + alpha_ad * l_ad
        ce_val = float(s_ce.item())

    return loss, {
        "total": float(loss.item()),
        "ce": ce_val,
        "kd": float(l_kd.item()),
        "ad": float(l_ad.item()),
        "moe_aux": float(student.last_aux_loss),
        "ee_loss": float(student.last_early_exit_loss),
    }


class JsonlDistillDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_seq_len: int):
        self.samples = []
        self.pad_id = tokenizer.token_to_id("<|pad|>") or 0
        self.bos_id = tokenizer.token_to_id("<|bos|>") or 1
        self.eos_id = tokenizer.token_to_id("<|eos|>") or 2
        self.max_seq_len = max_seq_len
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                p_ids = [self.bos_id] + tokenizer.encode(row["prompt"]).ids
                a_ids = tokenizer.encode(row["answer"]).ids + [self.eos_id]
                full = (p_ids + a_ids)[:max_seq_len]
                inp = full[:-1]
                tgt = full[1:]
                pm = max(0, len(p_ids) - 1)
                for i in range(min(pm, len(tgt))):
                    tgt[i] = -100
                self.samples.append((inp, tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def make_dynamic_collate(pad_id: int, max_len: int):
    """Pad each batch only to ceil(longest_sample / 16) * 16 (~2x faster BitDistill!)."""
    def _collate(batch):
        longest = max(len(inp) for inp, _ in batch)
        target_len = min(max_len, ((longest + 15) // 16) * 16)
        xs = [inp + [pad_id] * (target_len - len(inp)) for inp, _ in batch]
        ys = [tgt + [-100] * (target_len - len(tgt)) for _, tgt in batch]
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)
    return _collate


def main() -> None:
    parser = argparse.ArgumentParser(description="BitDistill 3-stage QAT/1.58-bit distillation trainer.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="11m_bitnet")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--train_data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    parser.add_argument("--quant_mode", choices=["bitnet_158", "q4_qat"], default="bitnet_158")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temp", type=float, default=2.0)
    parser.add_argument("--anti_rep_prob", type=float, default=0.10, help="Nougat Sec. 5.4 token perturbation prob")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/tinyllama_bitdistill_best.pt"))
    args = parser.parse_args()

    from tokenizers import Tokenizer
    from tqdm import tqdm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preset_cfg = TinyLlamaConfig(**PRESETS[args.preset].__dict__)
    ckpt = torch.load(args.teacher, map_location=device, weights_only=False)
    t_cfg = TinyLlamaConfig(**ckpt["config"])
    t_cfg.quant_mode = "fp"
    t_cfg.max_seq_len = max(t_cfg.max_seq_len, preset_cfg.max_seq_len)
    teacher = TinyLlama(t_cfg).to(device)
    teacher.load_state_dict(ckpt["model_state_dict"], strict=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = build_student_from_teacher(
        t_cfg, teacher.state_dict(), quant_mode=args.quant_mode, use_subln=True, student_cfg=preset_cfg
    ).to(device)
    print(
        f"BitDistill student={args.preset} | total={student.num_parameters():,} | "
        f"active={student.active_parameters():,} | experts={student.cfg.n_experts} | "
        f"ctx={student.cfg.max_seq_len} (teacher ctx={t_cfg.max_seq_len})"
    )

    tok = Tokenizer.from_file(str(args.tokenizer))
    ds = JsonlDistillDataset(args.train_data, tok, student.cfg.max_seq_len)
    dyn_collate = make_dynamic_collate(ds.pad_id, student.cfg.max_seq_len - 1)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=dyn_collate, num_workers=2 if device.type == "cuda" else 0, pin_memory=(device.type == "cuda"))

    raw_student = student
    if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            teacher = torch.compile(teacher, dynamic=True)
            student = torch.compile(student, dynamic=True)
            print("Enabled torch.compile(dynamic=True) for teacher & student on CUDA.")
        except Exception as exc:
            print(f"Notice: torch.compile skipped ({exc}); using eager CUDA.")

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    total_steps = max(1, args.epochs * len(loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    global_step = 0
    print(f"[Stage 3/4 BitDistill] Epochs: {args.epochs} x {len(loader):,} steps/ep = {total_steps:,} total steps", flush=True)
    for epoch in range(1, args.epochs + 1):
        student.train()
        running = 0.0
        pbar = tqdm(loader, desc=f"BitDistill Ep {epoch}/{args.epochs}", leave=True)
        for step, (x, y) in enumerate(pbar):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            # Stage 2 warm-up: first half of epoch 1 uses KL+AD only; Stage 3 adds CE
            alpha_ce = 0.0 if (epoch == 1 and step < len(loader) // 2) else 0.4
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, metrics = bitdistill_step(
                    teacher, student, x, y,
                    alpha_ce=alpha_ce, alpha_kd=0.4, alpha_ad=0.2,
                    temp=args.temp, rel_layer_idx=-1,
                    anti_rep_prob=args.anti_rep_prob,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += metrics["total"]
            global_step += 1
            if global_step % 150 == 0 or global_step == total_steps:
                elapsed = time.time() - t0
                eta = (elapsed / global_step) * (total_steps - global_step)
                em, es = divmod(int(elapsed), 60)
                rm, rs = divmod(int(eta), 60)
                pct = 100.0 * global_step / total_steps
                print(f"  [Stage 3 Ep {epoch}/{args.epochs}] step {global_step:,}/{total_steps:,} ({pct:5.1f}%) | loss={metrics['total']:.4f} | elapsed {em:02d}:{es:02d} | time left {rm:02d}:{rs:02d}", flush=True)
            if (step + 1) % 20 == 0 or (step + 1) == len(loader):
                pbar.set_postfix(loss=f"{metrics['total']:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")
        print(f"BitDistill Epoch {epoch}/{args.epochs} avg_loss={running / max(1, len(loader)):.4f}")
        torch.save({"config": raw_student.cfg.__dict__, "model_state_dict": raw_student.state_dict()}, args.out)
        print(f"Saved BitDistill checkpoint (epoch {epoch}) -> {args.out}")


if __name__ == "__main__":
    main()
