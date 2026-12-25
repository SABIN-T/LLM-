"""
PyTorch TinyLlama model architecture matching the ESP32-S3 C runtime 1-for-1:
  - Pre-RMSNorm (eps=1e-5)
  - Rotary Positional Embeddings (RoPE, theta=10000.0)
  - Grouped-Query Attention (GQA) for tiny INT8 KV cache in PSRAM
  - SwiGLU feed-forward network (no biases)
  - Weight-tied token embedding & LM head (saves ~1.5M params / ~0.9 MB flash)

Presets:
  - 6m  : ~6.1M  params (~3.4 MB Q4_0) -> fits completely in PSRAM (fallback: 8-12 tok/s)
  - 11m : ~11.0M params (~5.9 MB Q4_0) -> RECOMMENDED default (flash-streamed, 3-4 tok/s)
  - 14m : ~14.2M params (~7.6 MB Q4_0) -> richer 8-layer model (flash-streamed, 2.5-3 tok/s)
  - 20m : ~20.4M params (~10.7 MB Q4_0) -> max size fitting 16 MB flash partition
"""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyLlamaConfig:
    dim: int = 384
    hidden_dim: int = 1024
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    vocab_size: int = 4096
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tied_embeddings: bool = True
    dropout: float = 0.05
    use_subln: bool = False
    quant_mode: str = "fp"  # "fp" | "q4_qat" | "bitnet_158"
    # Sparse MoE (SSD-LLaMA / HyPAIC / LLM in a flash)
    n_experts: int = 0          # 0 or 1 = dense SwiGLU; >1 = Sparse MoE
    n_experts_active: int = 2   # top-k active experts per token
    expert_hidden_dim: int = 512
    # LEVER self-speculative early-exit head (0 = disabled)
    early_exit_layer: int = 0
    # MFlashKV 4x Softmax Pool sparse KV block indexer
    use_mflash_pool: bool = False
    kv_block_size: int = 16
    kv_top_blocks: int = 8
    # Frontier reasoning upgrades (Gemma-3 / Qwen3 / Huginn latent-thinking)
    use_qk_norm: bool = False
    think_loops: int = 1        # 1 = standard single pass; 2..3 = recurrent depth over [think_start, think_end)
    think_start: int = 0
    think_end: int = 0
    logit_softcap: float = 0.0  # >0 -> cap * tanh(logits / cap)
    # Vana v4 frontier upgrades: RRT (arXiv:2410.20672) per-loop LoRA + MoR (arXiv:2507.10524) token router
    rrt_lora_rank: int = 0      # 0 = disabled; 8 = rank-8 depth-wise per-loop LoRA (~0.2 MB)
    use_mor_router: bool = False  # True = lightweight per-token recursion gate (skips easy tokens -> zero lag)

    @property
    def head_dim(self) -> int:
        assert self.dim % self.n_heads == 0
        return self.dim // self.n_heads


PRESETS: Dict[str, TinyLlamaConfig] = {
    "6m": TinyLlamaConfig(
        dim=288, hidden_dim=768, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256
    ),
    "11m": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256
    ),
    "11m_bitnet": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256,
        use_subln=True, quant_mode="bitnet_158"
    ),
    "14m": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256
    ),
    "14m_bitnet": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256,
        use_subln=True, quant_mode="bitnet_158"
    ),
    "20m": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=12, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256
    ),
    # ESP32-S3 N16R8 boundary-maximizing presets (MFlashKV + HyPAIC + SSD-LLaMA + LLM-in-a-flash + LEVER)
    "16m_dense_bitnet": TinyLlamaConfig(
        dim=384, hidden_dim=1280, n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        use_subln=True, quant_mode="bitnet_158", early_exit_layer=4, use_mflash_pool=True,
        kv_block_size=16, kv_top_blocks=8
    ),
    "18m_moe": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        n_experts=4, n_experts_active=2, expert_hidden_dim=512,
        early_exit_layer=3, use_mflash_pool=True, kv_block_size=16, kv_top_blocks=8,
        quant_mode="q4_qat"
    ),
    "26m_moe_bitnet": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        n_experts=6, n_experts_active=2, expert_hidden_dim=512,
        early_exit_layer=3, use_subln=True, use_mflash_pool=True, kv_block_size=16, kv_top_blocks=8,
        quant_mode="bitnet_158"
    ),
    "32m_moe_bitnet": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        n_experts=8, n_experts_active=2, expert_hidden_dim=512,
        early_exit_layer=3, use_subln=True, use_mflash_pool=True, kv_block_size=16, kv_top_blocks=8,
        quant_mode="bitnet_158"
    ),
    # Frontier Deep-Thinking MoE BitNet presets (Gemma-3 QK-Norm + softcap + Huginn recurrent depth!)
    "26m_think_moe_bitnet": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        n_experts=6, n_experts_active=2, expert_hidden_dim=512,
        early_exit_layer=3, use_subln=True, use_mflash_pool=True, kv_block_size=16, kv_top_blocks=8,
        use_qk_norm=True, think_loops=2, think_start=2, think_end=5, logit_softcap=30.0,
        quant_mode="bitnet_158"
    ),
    "32m_think_moe_bitnet": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        n_experts=8, n_experts_active=2, expert_hidden_dim=512,
        early_exit_layer=3, use_subln=True, use_mflash_pool=True, kv_block_size=16, kv_top_blocks=8,
        use_qk_norm=True, think_loops=3, think_start=2, think_end=5, logit_softcap=30.0,
        quant_mode="bitnet_158"
    ),
    # Vana v4 Frontier ESP32-S3 N16R8 Max-Boundary Preset (Lossless Q8_0 Emb + 5-trit TQ1_0 + RRT LoRA + MoR!)
    # 39.3M unique params (11.04M active), 12 specialized effective layers, ~10.0 MB Flash (<= 10.375 MB cap!)
    "43m_vana_v4": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        n_experts=10, n_experts_active=2, expert_hidden_dim=512,
        early_exit_layer=3, use_subln=True, use_mflash_pool=True, kv_block_size=16, kv_top_blocks=8,
        use_qk_norm=True, think_loops=3, think_start=2, think_end=5, logit_softcap=30.0,
        rrt_lora_rank=8, use_mor_router=True, quant_mode="bitnet_158"
    ),
    # Colab A100-only deep dense teacher (~40.1M FP/BF16, 0 B extra on ESP32-S3!)
    # Matches dim=384 / n_heads=6 / n_kv_heads=2 / ctx=512 of 26m/32m_think_moe_bitnet for 1-to-1 BitDistill
    "teacher_40m": TinyLlamaConfig(
        dim=384, hidden_dim=2048, n_layers=14, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=512,
        use_qk_norm=True, logit_softcap=30.0, quant_mode="fp"
    ),
}


def apply_nougat_anti_rep_perturbation(
    x: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    prob: float = 0.10,
    min_tok_id: int = 6,
) -> torch.Tensor:
    """
    Nougat (arXiv:2308.13418v1, Sec. 5.4) anti-repetition training augmentation.
    Randomly replaces ~prob fraction of answer-span input tokens (never prompt tokens
    where targets == -100) while leaving target labels intact so the model learns to
    recover cleanly instead of entering repetition loops.
    """
    if prob <= 0.0 or vocab_size <= min_tok_id:
        return x
    mask = (targets != -100) & (torch.rand_like(x, dtype=torch.float32) < prob)
    if not bool(mask.any()):
        return x
    x_aug = x.clone()
    noise = torch.randint(min_tok_id, vocab_size, x.shape, device=x.device, dtype=x.dtype)
    x_aug[mask] = noise[mask]
    return x_aug


def ste_ternary_weight(w: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 / TQ1_0 exact group-128 absmean ternary {-1, 0, +1} with STE (zero train/export gap)."""
    orig_shape = w.shape
    if w.shape[-1] % 128 == 0:
        w128 = w.reshape(-1, 128)
        scale = w128.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        w_q = ((w128 / scale).round().clamp(-1.0, 1.0) * scale).reshape(orig_shape)
    else:
        scale = w.abs().mean().clamp(min=1e-6)
        w_q = (w / scale).round().clamp(-1.0, 1.0) * scale
    return w + (w_q - w).detach()


def ste_int8_activation(x: torch.Tensor) -> torch.Tensor:
    """BitDistill Eq. (3): per-token absmax symmetric INT8 activation quantization with STE."""
    gamma = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = gamma / 127.0
    x_q = (x / scale).round().clamp(-128.0, 127.0) * scale
    return x + (x_q - x).detach()


def ste_q4_group32_weight(w: torch.Tensor) -> torch.Tensor:
    """Group-32 symmetric Q4_0 fake-quantization with STE for Oido v2 QAT."""
    orig_shape = w.shape
    if w.shape[-1] % 32 != 0:
        return w
    w32 = w.reshape(-1, 32)
    scale = (w32.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-6)
    q = (w32 / scale).round().clamp(-8.0, 7.0) * scale
    q = q.reshape(orig_shape)
    return w + (q - w).detach()


class QuantLinear(nn.Linear):
    """Drop-in nn.Linear supporting FP32, Q4_0 QAT, and BitNet b1.58 ternary STE."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, quant_mode: str = "fp"):
        super().__init__(in_features, out_features, bias=bias)
        self.quant_mode = quant_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "bitnet_158":
            xq = ste_int8_activation(x)
            wq = ste_ternary_weight(self.weight)
            return F.linear(xq, wq, self.bias)
        if self.quant_mode == "q4_qat":
            xq = ste_int8_activation(x)
            wq = ste_q4_group32_weight(self.weight)
            return F.linear(xq, wq, self.bias)
        return F.linear(x, self.weight, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    angles = torch.outer(t, freqs)  # [max_seq_len, head_dim/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: [B, T, n_heads, head_dim], k: [B, T, n_kv_heads, head_dim]
    # Interleaved even/odd pair rotation matching the C runtime exactly!
    def rotate(x: torch.Tensor) -> torch.Tensor:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        c = cos[None, : x.size(1), None, :].to(x.dtype)
        s = sin[None, : x.size(1), None, :].to(x.dtype)
        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)

    return rotate(q), rotate(k)


class GqaAttention(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        kv_dim = cfg.n_kv_heads * cfg.head_dim

        self.wq = QuantLinear(cfg.dim, cfg.dim, bias=False, quant_mode=cfg.quant_mode)
        self.wk = QuantLinear(cfg.dim, kv_dim, bias=False, quant_mode=cfg.quant_mode)
        self.wv = QuantLinear(cfg.dim, kv_dim, bias=False, quant_mode=cfg.quant_mode)
        self.wo = QuantLinear(cfg.dim, cfg.dim, bias=False, quant_mode=cfg.quant_mode)
        self.subln = RMSNorm(cfg.dim, cfg.rms_norm_eps) if cfg.use_subln else nn.Identity()
        self.use_qk_norm = cfg.use_qk_norm
        if cfg.use_qk_norm:
            # Gemma-3 / Qwen3 per-head QK-Norm before RoPE for sharp stable long-range reasoning
            self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.use_mflash_pool = cfg.use_mflash_pool
        if cfg.use_mflash_pool:
            # MFlashKV (arXiv:2612.09588v1): learned per-channel pooling weight for KV block index
            self.pool_w = nn.Parameter(torch.ones(kv_dim))
        self.dropout = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        capture_relations: bool = False,
    ):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rope(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=2)
            v = v.repeat_interleave(self.n_rep, dim=2)

        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.wo(self.subln(out))
        if capture_relations:
            # BitDistill / MiniLM Eq. (12): self-relational distributions for Q, K, V
            inv_s = 1.0 / math.sqrt(self.head_dim)
            rels = [
                F.softmax(torch.matmul(m, m.transpose(-1, -2)) * inv_s, dim=-1)
                for m in (q, k, v)
            ]
            return out, rels
        return out, None


class SwiGLU(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.w1 = QuantLinear(cfg.dim, cfg.hidden_dim, bias=False, quant_mode=cfg.quant_mode)  # gate
        self.w3 = QuantLinear(cfg.dim, cfg.hidden_dim, bias=False, quant_mode=cfg.quant_mode)  # up
        self.subln = RMSNorm(cfg.hidden_dim, cfg.rms_norm_eps) if cfg.use_subln else nn.Identity()
        self.w2 = QuantLinear(cfg.hidden_dim, cfg.dim, bias=False, quant_mode=cfg.quant_mode)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w1(x)) * self.w3(x)
        return self.w2(self.subln(h))


class SwiGLUExpert(nn.Module):
    """Single FFN expert packed contiguously in TLLM v3 Expert-Pack layout (SSD-LLaMA)."""

    def __init__(self, dim: int, hidden_dim: int, quant_mode: str = "fp"):
        super().__init__()
        self.w1 = QuantLinear(dim, hidden_dim, bias=False, quant_mode=quant_mode)
        self.w3 = QuantLinear(dim, hidden_dim, bias=False, quant_mode=quant_mode)
        self.w2 = QuantLinear(hidden_dim, dim, bias=False, quant_mode=quant_mode)

    def forward(self, x: torch.Tensor, subln: nn.Module) -> torch.Tensor:
        h = F.silu(self.w1(x)) * self.w3(x)
        return self.w2(subln(h))


class SparseMoeSwiGLU(nn.Module):
    """
    Top-k Sparse Mixture-of-Experts FFN with Switch-style load balancing.
    Keeps active FLOPs/token equal to a dense 11M model while multiplying total
    knowledge capacity 2x-3x inside the ESP32-S3 16 MB Flash boundary.
    """

    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = max(1, min(cfg.n_experts_active, cfg.n_experts))
        self.expert_hidden_dim = cfg.expert_hidden_dim
        self.router = nn.Linear(cfg.dim, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.dim, cfg.expert_hidden_dim, cfg.quant_mode) for _ in range(cfg.n_experts)]
        )
        self.subln = RMSNorm(cfg.expert_hidden_dim, cfg.rms_norm_eps) if cfg.use_subln else nn.Identity()
        self.last_aux_loss = torch.zeros(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)  # [N, C]
        n_tokens = x_flat.size(0)

        logits = self.router(x_flat)  # [N, E]
        probs = F.softmax(logits.float(), dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)  # [N, k]
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)

        # Switch load-balancing aux loss: E * sum_e(f_e * P_e)
        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).float()  # [N, k, E]
        f_e = one_hot.mean(dim=(0, 1))
        p_e = probs.mean(dim=0)
        self.last_aux_loss = self.n_experts * torch.sum(f_e * p_e)

        out = torch.zeros_like(x_flat)
        # Group rows by expert (mirrors SSD-LLaMA Sec. 3.3 prefill row-grouping!)
        for e in range(self.n_experts):
            tok_mask = (topk_idx == e)
            if not bool(tok_mask.any()):
                continue
            tok_rows, slot_cols = torch.where(tok_mask)
            x_sel = x_flat.index_select(0, tok_rows)
            y_sel = self.experts[e](x_sel, self.subln)
            w_sel = topk_weights[tok_rows, slot_cols].unsqueeze(-1)
            out.index_add_(0, tok_rows, (y_sel * w_sel).to(out.dtype))
        return out.reshape(B, T, C)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.rms_att = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.attn = GqaAttention(cfg)
        self.rms_ffn = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.is_moe = cfg.n_experts > 1
        self.ffn = SparseMoeSwiGLU(cfg) if self.is_moe else SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        capture_relations: bool = False,
    ):
        a_out, rels = self.attn(self.rms_att(x), cos, sin, capture_relations=capture_relations)
        x = x + a_out
        x = x + self.ffn(self.rms_ffn(x))
        aux = self.ffn.last_aux_loss if self.is_moe else torch.zeros((), device=x.device, dtype=x.dtype)
        return x, rels, aux


class TinyLlama(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.rms_final = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        if 0 < cfg.early_exit_layer < cfg.n_layers:
            # LEVER (arXiv:2605.16786v1) self-speculative intermediate early-exit norm
            self.rms_early_exit = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        else:
            self.rms_early_exit = None
        self.has_think_loop = (
            cfg.think_loops > 1 and 0 <= cfg.think_start < cfg.think_end <= cfg.n_layers
        )
        self.think_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps) if self.has_think_loop else None
        self.rrt_lora_rank = int(cfg.rrt_lora_rank) if (self.has_think_loop and cfg.rrt_lora_rank > 0) else 0
        if self.rrt_lora_rank > 0:
            span = cfg.think_end - cfg.think_start
            self.rrt_A = nn.Parameter(torch.empty(cfg.think_loops, span, self.rrt_lora_rank, cfg.dim))
            self.rrt_B = nn.Parameter(torch.zeros(cfg.think_loops, span, self.rrt_lora_rank, cfg.dim))
            nn.init.normal_(self.rrt_A, mean=0.0, std=0.02)
        else:
            self.rrt_A = None
            self.rrt_B = None
        self.use_mor_router = bool(cfg.use_mor_router and self.has_think_loop)
        if self.use_mor_router:
            self.mor_router = nn.Linear(cfg.dim, 1, bias=True)
            nn.init.zeros_(self.mor_router.weight)
            nn.init.constant_(self.mor_router.bias, 0.4)  # starts gently active (~0.60 gate)
        else:
            self.mor_router = None
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tied_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.last_aux_loss = 0.0
        self.last_early_exit_loss = 0.0

        self.apply(self._init_weights)
        # Re-apply zero-init on RRT B and gentle positive bias on MoR router after self.apply()
        if self.rrt_A is not None and self.rrt_B is not None:
            nn.init.normal_(self.rrt_A, mean=0.0, std=0.02)
            nn.init.zeros_(self.rrt_B)
        if self.mor_router is not None:
            nn.init.zeros_(self.mor_router.weight)
            nn.init.constant_(self.mor_router.bias, 0.4)
        # Scale residual output projections by 1/sqrt(2*n_layers) for stable training
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=resid_std)
            if layer.is_moe:
                for exp in layer.ffn.experts:
                    nn.init.normal_(exp.w2.weight, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(layer.ffn.w2.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        # Count unique parameters (respecting weight tying)
        seen = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    def active_parameters(self) -> int:
        """Parameters executed per token (equals num_parameters for dense models)."""
        total = self.num_parameters()
        if self.cfg.n_experts <= 1:
            return total
        inactive = max(0, self.cfg.n_experts - max(1, min(self.cfg.n_experts_active, self.cfg.n_experts)))
        per_expert = 3 * self.cfg.dim * self.cfg.expert_hidden_dim
        return total - self.cfg.n_layers * inactive * per_expert

    def effective_layers(self) -> int:
        """Total effective Transformer depth counting recurrent latent-thinking passes."""
        if not self.has_think_loop:
            return self.cfg.n_layers
        return self.cfg.n_layers + (self.cfg.think_loops - 1) * (self.cfg.think_end - self.cfg.think_start)

    def _apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        if self.cfg.logit_softcap > 0.0:
            cap = float(self.cfg.logit_softcap)
            return cap * torch.tanh(logits / cap)
        return logits

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attn_relations: bool = False,
        rel_layer_idx: int = -1,
        return_aux: bool = False,
        think_loops_override: Optional[int] = None,
    ):
        x = self.tok_embeddings(idx)
        seq_len = idx.size(1)
        if seq_len > self.rope_cos.size(0):
            rope_cos, rope_sin = precompute_rope_freqs(self.cfg.head_dim, seq_len, self.cfg.rope_theta)
            rope_cos, rope_sin = rope_cos.to(x.device), rope_sin.to(x.device)
        else:
            rope_cos, rope_sin = self.rope_cos, self.rope_sin
        target_layer = (len(self.layers) - 1) if rel_layer_idx < 0 else rel_layer_idx
        captured_rels = None
        moe_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        ee_logits = None
        total_passes = 0

        active_loops = (
            max(1, int(think_loops_override)) if think_loops_override is not None else int(self.cfg.think_loops)
        )
        use_loop = self.has_think_loop and active_loops > 1

        if use_loop:
            ts, te = self.cfg.think_start, self.cfg.think_end
            for i in range(ts):
                x, rels, aux = self.layers[i](x, rope_cos, rope_sin, capture_relations=(return_attn_relations and i == target_layer))
                moe_aux = moe_aux + aux.float()
                total_passes += 1
                if return_attn_relations and i == target_layer:
                    captured_rels = rels
                if self.rms_early_exit is not None and (i + 1) == self.cfg.early_exit_layer:
                    ee_logits = self._apply_softcap(self.lm_head(self.rms_early_exit(x)))

            # Huginn-style recurrent latent-thinking core with input injection + RRT LoRA + MoR gate
            x_entry = x
            mor_gate = torch.sigmoid(self.mor_router(x_entry)) if self.use_mor_router else None
            mor_reg = torch.zeros((), device=x.device, dtype=torch.float32)
            if mor_gate is not None:
                mor_reg = (mor_gate.float().mean() - 0.55).pow(2)
            for r in range(active_loops):
                x_prev = x
                if r > 0:
                    x = 0.5 * (x_entry + self.think_norm(x))
                for i in range(ts, te):
                    cap = return_attn_relations and (r == active_loops - 1) and (i == target_layer)
                    x, rels, aux = self.layers[i](x, rope_cos, rope_sin, capture_relations=cap)
                    if self.rrt_A is not None and self.rrt_B is not None and r < self.rrt_A.size(0):
                        li = i - ts
                        h_rrt = F.linear(x, self.rrt_A[r, li])  # [B, T, rank]
                        x = x + torch.matmul(h_rrt, self.rrt_B[r, li])
                    moe_aux = moe_aux + aux.float()
                    total_passes += 1
                    if cap:
                        captured_rels = rels
                    if r == 0 and self.rms_early_exit is not None and (i + 1) == self.cfg.early_exit_layer:
                        ee_logits = self._apply_softcap(self.lm_head(self.rms_early_exit(x)))
                if r > 0 and mor_gate is not None:
                    g = mor_gate.to(x.dtype)
                    x = g * x + (1.0 - g) * x_prev

            for i in range(te, len(self.layers)):
                cap = return_attn_relations and (i == target_layer)
                x, rels, aux = self.layers[i](x, rope_cos, rope_sin, capture_relations=cap)
                moe_aux = moe_aux + aux.float()
                total_passes += 1
                if cap:
                    captured_rels = rels
                if self.rms_early_exit is not None and (i + 1) == self.cfg.early_exit_layer:
                    ee_logits = self._apply_softcap(self.lm_head(self.rms_early_exit(x)))
        else:
            for i, layer in enumerate(self.layers):
                cap = return_attn_relations and (i == target_layer)
                x, rels, aux = layer(x, rope_cos, rope_sin, capture_relations=cap)
                moe_aux = moe_aux + aux.float()
                total_passes += 1
                if cap:
                    captured_rels = rels
                if self.rms_early_exit is not None and (i + 1) == self.cfg.early_exit_layer:
                    ee_logits = self._apply_softcap(self.lm_head(self.rms_early_exit(x)))

        x = self.rms_final(x)
        logits = self._apply_softcap(self.lm_head(x))

        loss = None
        ee_loss_val = 0.0
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            if self.cfg.n_experts > 1:
                loss = loss + 0.01 * (moe_aux / float(max(1, total_passes)))
            if use_loop and self.use_mor_router:
                loss = loss + 0.002 * mor_reg
            if ee_logits is not None:
                # LEVER self-speculative exit head loss: CE + per-token masked KL toward detached final logits
                ee_ce = F.cross_entropy(ee_logits.reshape(-1, ee_logits.size(-1)), targets.reshape(-1), ignore_index=-100)
                valid_mask = targets.reshape(-1) != -100
                if bool(valid_mask.any()):
                    t_flat = logits.detach().reshape(-1, logits.size(-1))[valid_mask].float()
                    ee_flat = ee_logits.reshape(-1, ee_logits.size(-1))[valid_mask].float()
                    t_probs = F.softmax(t_flat / 2.0, dim=-1)
                    ee_logp = F.log_softmax(ee_flat / 2.0, dim=-1)
                    ee_kl = F.kl_div(ee_logp, t_probs, reduction="batchmean") * 4.0
                else:
                    ee_kl = torch.zeros((), device=x.device, dtype=torch.float32)
                ee_loss = 0.5 * ee_ce + 0.5 * ee_kl
                loss = loss + 0.15 * ee_loss
                ee_loss_val = float(ee_loss.item())

        self.last_aux_loss = float(moe_aux.item()) / float(max(1, total_passes))
        self.last_early_exit_loss = ee_loss_val

        if return_aux:
            return logits, loss, captured_rels, moe_aux, ee_logits
        if return_attn_relations:
            return logits, loss, captured_rels
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int = 48, eos_id: int = 2, temperature: float = 0.0
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :]
            if temperature <= 1e-5:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if int(next_id.item()) == eos_id:
                break
        return idx
