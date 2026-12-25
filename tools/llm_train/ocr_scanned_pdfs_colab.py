"""
Optional Colab GPU OCR Pipeline for the 36 Image-Only Scanned Physics PDFs
(listed in `tools/llm_train/data/scan_only_manifest.json`).

Uses PyMuPDF (`fitz`) + EasyOCR (CUDA GPU) or Tesseract to extract clean text
from scanned Physics books (Feynman Lectures I-III, Kleppner-Kolenkow, CSIR-NET
scanned assignments, etc.), wraps every generated Q&A pair with `<think>...</think>`
in Vana's spoken format, and appends directly to `data/train.jsonl` and
`data/pretrain_physics.txt`.

Usage on Google Colab GPU:
  pip -q install pymupdf easyocr
  python ocr_scanned_pdfs_colab.py --pdf_dir /content/drive/MyDrive/physics_training_data/scanned_pdfs \
      --max_pages_per_pdf 40 --out_train data/train.jsonl --out_pretrain data/pretrain_physics.txt
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List

from clean_and_enrich_vana_data import is_garbled_text

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
ROLE_DEGREE = "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree."


def clean_ocr_text(raw: str) -> str:
    t = EMOJI_RE.sub("", raw or "")
    t = re.sub(r"[^\x20-\x7E\n]", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t).strip()
    return t


def chunk_paragraphs(text: str, min_len: int = 80, max_len: int = 280) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    chunks: List[str] = []
    buf = ""
    for s in sents:
        s = s.strip()
        if len(s) < 20:
            continue
        cand = (buf + " " + s).strip() if buf else s
        if len(cand) <= max_len:
            buf = cand
        else:
            if len(buf) >= min_len:
                chunks.append(buf)
            buf = s[:max_len]
    if len(buf) >= min_len:
        chunks.append(buf)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU OCR for scanned Physics PDFs into Vana dataset.")
    parser.add_argument("--pdf_dir", type=Path, required=True)
    parser.add_argument("--max_pages_per_pdf", type=int, default=40)
    parser.add_argument("--out_train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--out_pretrain", type=Path, default=Path("data/pretrain_physics.txt"))
    args = parser.parse_args()

    if not args.pdf_dir.exists():
        print(f"OCR directory not found ({args.pdf_dir}); skipping OCR.")
        return

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No scanned PDFs in {args.pdf_dir}; skipping OCR.")
        return

    import fitz
    import numpy as np
    import torch

    reader = None
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    except ImportError:
        print("Install easyocr (`pip install easyocr pymupdf`) on Colab GPU to run OCR.")
        return

    added_qa = 0
    added_pre = 0
    dropped_noisy = 0
    with args.out_train.open("a", encoding="utf-8") as f_tr, args.out_pretrain.open("a", encoding="utf-8") as f_pre:
        for pdf_path in pdfs:
            doc = fitz.open(str(pdf_path))
            subj = pdf_path.stem.replace("_", " ")
            n_pages = min(len(doc), args.max_pages_per_pdf)
            print(f"OCR [{pdf_path.name}]: processing {n_pages}/{len(doc)} pages...", flush=True)
            for pno in range(n_pages):
                pix = doc[pno].get_pixmap(dpi=150)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    img = img[:, :, :3]
                lines = reader.readtext(img, detail=0, paragraph=True)
                txt = clean_ocr_text(" ".join(lines))
                for ch in chunk_paragraphs(txt):
                    if is_garbled_text(ch, min_len=40):
                        dropped_noisy += 1
                        continue
                    f_pre.write(ch + "\n")
                    added_pre += 1
                    row = {
                        "prompt": f"{ROLE_DEGREE}\n<|facts|>\n- {ch}\n<|q|>Vana, explain this concept from {subj} clearly.\n<|a|>",
                        "answer": (
                            "<think>\n"
                            f"1. Persona=Vana (Degree), source=ocr:{pdf_path.name} p.{pno+1}.\n"
                            "2. Deliver a clear spoken explanation strictly grounded in the OCR text.\n"
                            "</think>\n"
                            f"From {subj}, {ch}"
                        ),
                        "grounded": True,
                        "level": "degree",
                        "subject": subj,
                        "source": "vana_colab_ocr",
                    }
                    f_tr.write(json.dumps(row, ensure_ascii=True) + "\n")
                    added_qa += 1
            doc.close()

    print(f"Colab GPU OCR complete: added {added_qa:,} clean Q&A rows, {added_pre:,} pretrain paragraphs (dropped {dropped_noisy:,} noisy OCR chunks).", flush=True)


if __name__ == "__main__":
    main()
