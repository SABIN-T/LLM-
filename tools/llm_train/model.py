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
    "14m": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256
    ),
    "20m": TinyLlamaConfig(
        dim=384, hidden_dim=1024, n_layers=12, n_heads=6, n_kv_heads=2, vocab_size=4096, max_seq_len=256
    ),
}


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

        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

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
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)  # gate
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)  # up
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.rms_att = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.attn = GqaAttention(cfg)
        self.rms_ffn = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.rms_att(x), cos, sin)
        x = x + self.ffn(self.rms_ffn(x))
        return x


class TinyLlama(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.rms_final = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tied_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*n_layers) for stable training
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
            nn.init.normal_(layer.ffn.w2.weight, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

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

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.tok_embeddings(idx)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        x = self.rms_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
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
