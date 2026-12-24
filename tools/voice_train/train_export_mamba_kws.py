"""
MambaLite-Micro (arXiv:2509.05488v1) PyTorch KWS Model & `.mamba` Binary Exporter.

Exports a compact Selective State-Space Model matching `components/voice_io/src/voice_mamba.c`
bit-for-bit (`MAMB` v1 binary header + FP32 tensors). Includes an exact parity test comparing
the naive 4D materialized discretization (Alg. 1) against the fused on-the-fly recurrence (Alg. 2).

Usage:
  python train_export_mamba_kws.py --out build/mamba_kws.mamba
"""

import argparse
import struct
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAMBA_MAGIC = 0x424D414D  # "MAMB"
MAMBA_VERSION = 1


class MambaLiteMicroKWS(nn.Module):
    def __init__(self, d_in: int = 40, d_model: int = 32, d_state: int = 8, d_conv: int = 4, n_classes: int = 4):
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.n_classes = n_classes

        self.in_proj = nn.Linear(d_in, d_model, bias=True)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=d_conv, groups=d_model, padding=d_conv - 1, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.D_skip = nn.Parameter(torch.ones(d_model))
        self.x_proj_B = nn.Linear(d_model, d_state, bias=False)
        self.x_proj_C = nn.Linear(d_model, d_state, bias=False)
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.constant_(self.dt_proj.bias, -2.0)
        self.head = nn.Linear(d_model, n_classes, bias=True)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_in]
        L = x.size(1)
        u = self.in_proj(x).transpose(1, 2)            # [B, D, L]
        u = self.conv(u)[:, :, :L].transpose(1, 2)     # causal [B, L, D]
        return F.silu(u)

    def forward_naive_4d(self, x: torch.Tensor) -> torch.Tensor:
        """Original Mamba Alg. 1: materializes 4D (B, D, L, N) tensors."""
        B, L, _ = x.shape
        u = self._preprocess(x)                         # [B, L, D]
        A = -torch.exp(self.A_log)                      # [D, N]
        Bm = self.x_proj_B(u)                           # [B, L, N]
        Cm = self.x_proj_C(u)                           # [B, L, N]
        dt = F.softplus(self.dt_proj(u))                # [B, L, D]

        # Materialized 4D tensors A_bar and B_bar_u
        A_bar = torch.exp(torch.einsum("bld,dn->bdln", dt, A))
        B_bar_u = torch.einsum("bld,bln,bld->bdln", dt, Bm, u)

        h = torch.zeros(B, self.d_model, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = A_bar[:, :, t, :] * h + B_bar_u[:, :, t, :]
            y_t = torch.einsum("bdn,bn->bd", h, Cm[:, t, :]) + u[:, t, :] * self.D_skip
            ys.append(y_t)
        y = torch.stack(ys, dim=1)
        return self.head(y)

    def forward_fused(self, x: torch.Tensor) -> torch.Tensor:
        """MambaLite-Micro Alg. 2: on-the-fly discretization, O(BDN) memory."""
        B, L, _ = x.shape
        u = self._preprocess(x)
        A = -torch.exp(self.A_log)
        Bm = self.x_proj_B(u)
        Cm = self.x_proj_C(u)
        dt = F.softplus(self.dt_proj(u))

        h = torch.zeros(B, self.d_model, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            dt_t = dt[:, t, :].unsqueeze(-1)            # [B, D, 1]
            u_t = u[:, t, :].unsqueeze(-1)              # [B, D, 1]
            b_t = Bm[:, t, :].unsqueeze(1)              # [B, 1, N]
            a_bar_t = torch.exp(dt_t * A.unsqueeze(0))
            h = a_bar_t * h + (dt_t * b_t * u_t)
            y_t = torch.einsum("bdn,bn->bd", h, Cm[:, t, :]) + u[:, t, :] * self.D_skip
            ys.append(y_t)
        y = torch.stack(ys, dim=1)
        return self.head(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_fused(x)


def export_mamba_bin(model: MambaLiteMicroKWS, out_path: Path) -> int:
    """Export `.mamba` binary matching `VoiceMambaHeader` + sequential FP32 arrays."""
    header = struct.pack(
        "<8I",
        MAMBA_MAGIC,
        MAMBA_VERSION,
        model.d_in,
        model.d_model,
        model.d_state,
        model.d_conv,
        model.n_classes,
        0,
    )
    arrays = [
        model.in_proj.weight,
        model.in_proj.bias,
        model.conv.weight.squeeze(1),
        model.conv.bias,
        model.A_log,
        model.D_skip,
        model.x_proj_B.weight,
        model.x_proj_C.weight,
        model.dt_proj.weight,
        model.dt_proj.bias,
        model.head.weight,
        model.head.bias,
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        for t in arrays:
            f.write(t.detach().cpu().float().numpy().astype("<f4").tobytes())
    return out_path.stat().st_size


def verify_fused_parity(seq_len: int = 32) -> Tuple[float, float]:
    torch.manual_seed(42)
    m = MambaLiteMicroKWS()
    m.eval()
    x = torch.randn(2, seq_len, m.d_in)
    with torch.no_grad():
        y_naive = m.forward_naive_4d(x)
        y_fused = m.forward_fused(x)
    diff = (y_naive - y_fused).abs()
    return float(diff.max().item()), float(diff.mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MambaLite-Micro KWS binary for ESP32-S3.")
    parser.add_argument("--out", type=Path, default=Path("build/mamba_kws.mamba"))
    args = parser.parse_args()

    max_err, mean_err = verify_fused_parity()
    print(f"Fused vs Naive 4D parity: max_err={max_err:.2e}, mean_err={mean_err:.2e}")
    assert max_err < 1e-5, f"Parity check failed: {max_err}"

    model = MambaLiteMicroKWS()
    nbytes = export_mamba_bin(model, args.out)
    print(f"Exported {args.out} ({nbytes:,} bytes = {nbytes / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
