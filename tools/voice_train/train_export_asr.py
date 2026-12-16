"""
PyTorch Causal Depthwise-Separable Conv1D-CTC Speech Recognizer (ESP32-S3 Streaming ASR).

Matches `components/voice_io/src/voice_asr.c` (VMOD v1 binary format) 1-for-1:
  - Input: 40 log-Mel frames (16 kHz, 25 ms window, 10 ms hop)
  - Causal stem Conv1D (40 -> 128, k=3, stride=2 -> 20 ms frames) + ReLU6
  - 6x Causal Residual Depthwise-Separable Conv1D blocks (k=5, C=128) + ReLU6
  - CTC linear head (128 -> 29 chars: blank, a-z, space, apostrophe)
  - Export size: ~147 KB INT8 (fits completely in PSRAM & 1.875 MB `voice_models` flash)

Usage:
  # Export a synthetic test binary immediately (no dataset needed):
  python train_export_asr.py --export_dummy build/asr_dummy.vmod

  # Train on a manifest JSONL of {"audio_wav": "...", "text": "..."} pairs and export:
  python train_export_asr.py --manifest data/asr_train.jsonl --epochs 20 --out build/asr_int8.vmod
"""

import argparse
import json
import struct
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VMOD_MAGIC = 0x444F4D56  # "VMOD"
VMOD_VERSION = 1
ALPHABET = ["<blank>"] + [chr(ord("a") + i) for i in range(26)] + [" ", "'"]
CHAR_TO_ID = {c: i for i, c in enumerate(ALPHABET)}


class CausalDepthwiseSeparableBlock(nn.Module):
    def __init__(self, channels: int = 128, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.dw = nn.Conv1d(channels, channels, kernel_size, groups=channels, padding=0, bias=True)
        self.pw = nn.Conv1d(channels, channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Strict causal left-padding (K-1, 0) matches streaming ring-buffer C runtime!
        h = F.pad(x, (self.kernel_size - 1, 0))
        h = F.relu6(self.dw(h))
        h = self.pw(h)
        return F.relu6(x + h)


class StreamingConvCtcAsr(nn.Module):
    def __init__(self, n_mels: int = 40, channels: int = 128, n_blocks: int = 6, kernel_size: int = 5):
        super().__init__()
        self.n_mels = n_mels
        self.channels = channels
        self.n_blocks = n_blocks
        self.kernel_size = kernel_size
        self.stride = 2
        self.stem = nn.Conv1d(n_mels, channels, kernel_size=3, stride=2, padding=0, bias=True)
        self.blocks = nn.ModuleList(
            [CausalDepthwiseSeparableBlock(channels, kernel_size) for _ in range(n_blocks)]
        )
        self.head = nn.Conv1d(channels, len(ALPHABET), kernel_size=1, bias=True)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, 40, T]
        x = F.pad(mel, (2, 0))
        x = F.relu6(self.stem(x))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(x)  # [B, 29, T/2]
        return F.log_softmax(logits, dim=1)


def export_vmod_int8(model: StreamingConvCtcAsr, out_path: Path) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("wb") as f:
        # 32-byte VoiceAsrHeader
        f.write(
            struct.pack(
                "<8I",
                VMOD_MAGIC,
                VMOD_VERSION,
                model.n_mels,
                model.channels,
                model.n_blocks,
                model.kernel_size,
                len(ALPHABET),
                model.stride,
            )
        )

        # Stem Conv1D: PyTorch [C, M, 3] -> C runtime layout [C, 3, M]
        sw = model.stem.weight.detach().cpu().numpy().transpose(0, 2, 1).astype(np.float32)
        stem_scale = float(np.max(np.abs(sw)) / 127.0) + 1e-12
        sw_q8 = np.clip(np.round(sw / stem_scale), -127, 127).astype(np.int8)
        f.write(struct.pack("<f", stem_scale))
        f.write(sw_q8.tobytes())
        f.write(model.stem.bias.detach().cpu().numpy().astype("<f4").tobytes())

        # Blocks
        for blk in model.blocks:
            dw = blk.dw.weight.detach().cpu().numpy().reshape(model.channels, model.kernel_size).astype("<f4")
            db = blk.dw.bias.detach().cpu().numpy().astype("<f4")
            f.write(dw.tobytes())
            f.write(db.tobytes())

            pw = blk.pw.weight.detach().cpu().numpy().reshape(model.channels, model.channels).astype(np.float32)
            pw_scales = (np.max(np.abs(pw), axis=1) / 127.0 + 1e-12).astype("<f4")
            pw_q8 = np.clip(np.round(pw / pw_scales[:, None]), -127, 127).astype(np.int8)
            pb = blk.pw.bias.detach().cpu().numpy().astype("<f4")
            f.write(pw_scales.tobytes())
            f.write(pw_q8.tobytes())
            f.write(pb.tobytes())

        # CTC head
        hw = model.head.weight.detach().cpu().numpy().reshape(len(ALPHABET), model.channels).astype("<f4")
        hb = model.head.bias.detach().cpu().numpy().astype("<f4")
        f.write(hw.tobytes())
        f.write(hb.tobytes())

    sz = out_path.stat().st_size
    print(f"Exported INT8 streaming ASR model -> {out_path} ({sz:,} bytes = {sz / 1024.0:.1f} KB)")


def wav_to_logmel40(wav_path: Path) -> np.ndarray:
    """Matches voice_frontend.c: 16 kHz, pre-emph 0.97, 400-pt Hann, 512-pt FFT, 40 log-Mel."""
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    # Pre-emphasis
    pe = np.empty_like(pcm)
    pe[0] = pcm[0]
    pe[1:] = pcm[1:] - 0.97 * pcm[:-1]

    hann = np.hanning(400).astype(np.float32)
    # Build 40 triangular Mel filters (80-7600 Hz)
    mel_lo = 2595.0 * np.log10(1.0 + 80.0 / 700.0)
    mel_hi = 2595.0 * np.log10(1.0 + 7600.0 / 700.0)
    mel_pts = np.linspace(mel_lo, mel_hi, 42)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = hz_pts * 512.0 / 16000.0
    fb = np.zeros((40, 257), dtype=np.float32)
    for m in range(40):
        for k in range(257):
            if bins[m] <= k <= bins[m + 1] and bins[m + 1] > bins[m]:
                fb[m, k] = (k - bins[m]) / (bins[m + 1] - bins[m])
            elif bins[m + 1] < k <= bins[m + 2] and bins[m + 2] > bins[m + 1]:
                fb[m, k] = (bins[m + 2] - k) / (bins[m + 2] - bins[m + 1])

    frames = []
    for start in range(0, max(1, len(pe) - 400 + 1), 160):
        win = np.zeros(512, dtype=np.float32)
        seg = pe[start : start + 400]
        win[: len(seg)] = seg * hann[: len(seg)]
        spec = np.abs(np.fft.rfft(win)) ** 2
        frames.append(np.log(fb @ spec + 1e-6))
    return np.stack(frames, axis=1).astype(np.float32)  # [40, T]


def encode_transcript(text: str) -> List[int]:
    return [CHAR_TO_ID[c] for c in text.lower() if c in CHAR_TO_ID and c != "<blank>"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export ESP32-S3 streaming INT8 CTC ASR.")
    parser.add_argument("--manifest", type=Path, default=None, help="JSONL of {audio_wav, text}")
    parser.add_argument("--export_dummy", type=Path, default=None, help="Export synthetic .vmod without training")
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--n_blocks", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=Path("build/asr_int8.vmod"))
    args = parser.parse_args()

    model = StreamingConvCtcAsr(40, args.channels, args.n_blocks, 5)
    if args.export_dummy is not None:
        export_vmod_int8(model, args.export_dummy)
        return

    if args.manifest is None:
        raise SystemExit("Provide either --manifest <train.jsonl> or --export_dummy <out.vmod>.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    rows: List[Tuple[np.ndarray, List[int]]] = []
    with args.manifest.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            rows.append((wav_to_logmel40(Path(item["audio_wav"])), encode_transcript(item["text"])))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for mel, tgt in rows:
            x = torch.from_numpy(mel).unsqueeze(0).to(device)
            y = torch.tensor(tgt, dtype=torch.long, device=device)
            log_probs = model(x).permute(2, 0, 1)  # [T', B=1, C]
            in_len = torch.tensor([log_probs.size(0)], dtype=torch.long)
            tgt_len = torch.tensor([len(tgt)], dtype=torch.long)
            loss = ctc(log_probs, y, in_len, tgt_len)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch}/{args.epochs} | CTC loss = {total_loss / max(1, len(rows)):.4f}")

    export_vmod_int8(model, args.out)


if __name__ == "__main__":
    main()
