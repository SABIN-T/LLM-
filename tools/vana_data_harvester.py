"""
Vana Data Harvester — Universal Omni-Source Physics Data Ingestion & Phi/LearnLM Curator.

Reads ANY knowledge source:
  - PDF files (text extraction via pdftotext/pymupdf/pypdf + OCR fallback for scanned PDFs)
  - Website pages & online articles (--url https://...)
  - Images / screenshots / textbook photos (--image path.png via Tesseract/EasyOCR)
  - Plain text, Markdown, HTML, JSONL, or entire directories (--path ...)

Transforms every passage into Phi / LIMA / LearnLM Physics Teacher quality:
  - Strips PDF citations, figure captions, OCR noise, and fragments
  - Fuzzy 8-gram deduplication
  - 100% Vana persona prefix + <think>...</think> parity + spoken Physics Teacher style
  - Updates train.jsonl, val.jsonl, pretrain_physics.txt, vana_self_learn.jsonl
  - Rebuilds colab_physics_data.zip (CRC verified) & optionally syncs to Google Drive (--sync-drive)

Usage:
  python tools/vana_data_harvester.py --path path/to/book.pdf --topic "Quantum Mechanics"
  python tools/vana_data_harvester.py --url "https://en.wikipedia.org/wiki/Bloch%27s_theorem" --topic "Solid State"
  python tools/vana_data_harvester.py --image notes_photo.png --topic "Optics"
  python tools/vana_data_harvester.py --path folder_of_docs/ --sync-drive
"""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import random
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "tools" / "llm_train"
DATA_DIR = TRAIN_DIR / "data"

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(TRAIN_DIR))
from clean_and_enrich_vana_data import LEVEL_PREFIXES, is_garbled_text
from curate_phi_learnlm_dataset import (
    BAD_CITATION_RE,
    BROKEN_START_RE,
    elevate_to_teacher_tone,
    fuzzy_fingerprint,
    spokenize_math,
)
from vana_curator_filters import MinHashLSHDeduplicator, full_datatrove_nemo_filter

DRIVE_ZIP_ID = "1qFd2nuYz5YNjxcDiTr7XMbiFla9UxuDR"
DRIVE_SL_ID = "1xprncpVYVN3KVqeS1aHuXbGQY258WGRv"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXTS = {".txt", ".md", ".rst", ".tex", ".csv"}
HTML_EXTS = {".html", ".htm"}


def strip_html_to_text(raw_html: str) -> str:
    """Cleanly extract readable article paragraphs from any webpage HTML."""
    s = re.sub(r"<(script|style|noscript|nav|footer|header|aside|svg|iframe)[^>]*>[\s\S]*?</\1>", "\n", raw_html, flags=re.I)
    s = re.sub(r"</?(?:p|div|section|article|h[1-6]|li|br|tr)[^>]*>", "\n\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html_lib.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def fetch_url_text(url: str) -> str:
    """Fetch a webpage/article cleanly via curl or urllib."""
    try:
        res = subprocess.run(
            ["curl.exe", "-sSL", "-k", "--max-time", "30", "-A", "Mozilla/5.0", url],
            capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=35,
        )
        if res.returncode == 0 and len(res.stdout.strip()) > 200:
            return strip_html_to_text(res.stdout)
    except Exception:
        pass
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")
    return strip_html_to_text(raw)


def ocr_image_file(img_path: Path) -> str:
    """Extract text from an image/screenshot via Tesseract or EasyOCR."""
    tess = shutil.which("tesseract")
    if tess:
        try:
            res = subprocess.run(
                [tess, str(img_path), "stdout", "--psm", "6"],
                capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=45,
            )
            if res.returncode == 0 and len(res.stdout.strip()) > 30:
                return res.stdout
        except Exception:
            pass
    try:
        import easyocr  # type: ignore
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        lines = reader.readtext(str(img_path), detail=0)
        return "\n".join(lines)
    except Exception:
        pass
    print(f"[WARN] No local OCR engine (tesseract/easyocr) found for {img_path.name}. Install tesseract or easyocr to OCR images locally.")
    return ""


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text from a PDF (pdftotext -> PyMuPDF -> pypdf -> OCR fallback if scanned)."""
    if shutil.which("pdftotext"):
        try:
            res = subprocess.run(
                ["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"],
                capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=60,
            )
            if res.returncode == 0 and len(res.stdout.strip()) > 150:
                return res.stdout
        except Exception:
            pass
    try:
        import fitz  # type: ignore
        doc = fitz.open(str(pdf_path))
        txt = "\n\n".join(doc[i].get_text("text") for i in range(min(len(doc), 300)))
        if len(txt.strip()) > 150:
            doc.close()
            return txt
        # Scanned PDF fallback: render first 15 pages and OCR
        ocr_pages = []
        for i in range(min(len(doc), 15)):
            pix = doc[i].get_pixmap(dpi=180)
            tmp_png = pdf_path.parent / f"_tmp_ocr_p{i}.png"
            pix.save(str(tmp_png))
            ocr_pages.append(ocr_image_file(tmp_png))
            tmp_png.unlink(missing_ok=True)
        doc.close()
        return "\n\n".join(p for p in ocr_pages if p.strip())
    except Exception:
        pass
    try:
        from pypdf import PdfReader  # type: ignore
        reader = PdfReader(str(pdf_path))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages[:300])
    except Exception:
        pass
    return ""


def text_to_teacher_rows(
    raw_text: str,
    source_name: str,
    topic: str = "Physics",
    level: str = "Degree",
    rng: random.Random | None = None,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Convert raw extracted text into Phi/LearnLM Physics Teacher Q&As + clean pretrain lines."""
    rng = rng or random.Random(2026)
    paras = re.split(r"\n\s*\n+", raw_text)
    qa_rows: List[Dict[str, str]] = []
    pre_lines: List[str] = []
    seen = set()
    lsh = MinHashLSHDeduplicator()

    for rp in paras:
        p = re.sub(r"\s+", " ", rp).strip()
        p = spokenize_math(p)
        if len(p) < 85 or len(p) > 750:
            continue
        if is_garbled_text(p) or BAD_CITATION_RE.search(p) or BROKEN_START_RE.match(p):
            continue
        ok_dt, _ = full_datatrove_nemo_filter(p, min_words=12)
        if not ok_dt:
            continue
        alpha_ratio = sum(c.isalpha() or c.isspace() for c in p) / max(1, len(p))
        if alpha_ratio < 0.80 or p[-1] not in ".!?":
            continue

        fp = fuzzy_fingerprint(p)
        if fp in seen or lsh.is_duplicate_and_add(p):
            continue
        seen.add(fp)
        pre_lines.append(p)

        sents = re.split(r"(?<=[.!?])\s+", p)
        core = " ".join(sents[:3]).strip()
        if len(core) < 65 or len(core) > 540:
            continue

        m_law = re.search(r"\b([A-Z][a-z']+(?:'s)?\s+(?:law|principle|theorem|equation|effect|rule|model|paradox|limit|modulus))\b", core, re.I)
        m_def = re.search(r"\b([A-Z][a-z]+(?:\s+[a-z]+){0,3})\s+(?:is defined as|is called|is known as|states that|describes|measures)\b", core)
        if m_law:
            term = m_law.group(1)
            q_list = [f"Explain {term} clearly.", f"Can you teach me what {term} really means in {topic}?"]
        elif m_def:
            term = m_def.group(1).lower()
            q_list = [f"What is {term} in {topic}?", f"How would you explain {term} simply?"]
        else:
            q_list = [f"Explain this {topic} concept clearly like a teacher."]

        spoken = elevate_to_teacher_tone(core, "", source_name, rng)
        ans = (
            "<think>1. Identify the core physics concept from the curated source. "
            "2. Explain the intuition and relation clearly like a warm physics mentor.</think>\n"
            + spoken
        )
        for q in q_list:
            prompt = f"{LEVEL_PREFIXES.get(level, LEVEL_PREFIXES['Degree'])}\n<|facts|>\n- {core}\n<|q|>{q}\n<|a|>"
            qa_rows.append({
                "prompt": prompt,
                "answer": ans,
                "rejected": "I want to stay honest with you—your uploaded notes don't cover that question yet.",
                "source": f"HARVEST_{source_name}",
            })
    return qa_rows, pre_lines


def harvest_path(p: Path, topic: str, level: str) -> Tuple[List[Dict[str, str]], List[str]]:
    all_qa: List[Dict[str, str]] = []
    all_pre: List[str] = []
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    for fp in files:
        ext = fp.suffix.lower()
        txt = ""
        if ext == ".pdf":
            txt = extract_pdf_text(fp)
        elif ext in IMAGE_EXTS:
            txt = ocr_image_file(fp)
        elif ext in HTML_EXTS:
            txt = strip_html_to_text(fp.read_text(encoding="utf-8", errors="ignore"))
        elif ext in TEXT_EXTS:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        else:
            continue
        if txt.strip():
            qa, pre = text_to_teacher_rows(txt, fp.stem[:32], topic=topic, level=level)
            all_qa.extend(qa)
            all_pre.extend(pre)
            print(f"  [HARVESTED] {fp.name}: +{len(qa)} teacher Q&As, +{len(pre)} pretrain lines")
    return all_qa, all_pre


def merge_and_package(new_qa: List[Dict[str, str]], new_pre: List[str], sync_drive: bool = False) -> None:
    if not new_qa and not new_pre:
        print("No new clean passages extracted (check source text quality).")
        return

    train_p = DATA_DIR / "train.jsonl"
    val_p = DATA_DIR / "val.jsonl"
    pre_p = DATA_DIR / "pretrain_physics.txt"
    sl_p = DATA_DIR / "vana_self_learn.jsonl"

    ex_tr = [l.strip() for l in train_p.open(encoding="utf-8") if l.strip()] if train_p.exists() else []
    ex_va = [l.strip() for l in val_p.open(encoding="utf-8") if l.strip()] if val_p.exists() else []
    ex_sl = [l.strip() for l in sl_p.open(encoding="utf-8") if l.strip()] if sl_p.exists() else []
    ex_pre = [l.strip() for l in pre_p.open(encoding="utf-8") if l.strip()] if pre_p.exists() else []

    seen_qa = set()
    for l in ex_tr + ex_va:
        try:
            o = json.loads(l)
            seen_qa.add(fuzzy_fingerprint(o.get("prompt", "").split("<|q|>")[-1] + " " + o.get("answer", "")))
        except Exception:
            pass

    rng = random.Random(2026)
    rng.shuffle(new_qa)
    add_tr = add_va = add_sl = 0
    for r in new_qa:
        fp = fuzzy_fingerprint(r["prompt"].split("<|q|>")[-1] + " " + r["answer"])
        if fp in seen_qa:
            continue
        seen_qa.add(fp)
        s = json.dumps(r, ensure_ascii=False)
        if rng.random() < 0.05:
            ex_va.append(s)
            add_va += 1
        else:
            ex_tr.append(s)
            add_tr += 1
        ex_sl.append(s)
        add_sl += 1

    seen_pre = set(fuzzy_fingerprint(l) for l in ex_pre)
    add_pre = 0
    for pl in new_pre:
        fp = fuzzy_fingerprint(pl)
        if fp not in seen_pre:
            seen_pre.add(fp)
            ex_pre.append(pl)
            add_pre += 1

    train_p.write_text("\n".join(ex_tr) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(ex_va) + "\n", encoding="utf-8")
    sl_p.write_text("\n".join(ex_sl) + "\n", encoding="utf-8")
    pre_p.write_text("\n".join(ex_pre) + "\n", encoding="utf-8")

    zip_out = DATA_DIR / "colab_physics_data.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in ["train.jsonl", "val.jsonl", "pretrain_physics.txt", "tokenizer.json"]:
            zf.write(DATA_DIR / fn, arcname=fn)
    with zipfile.ZipFile(zip_out, "r") as zf:
        assert zf.testzip() is None

    print(f"\n[HARVESTER DONE] +{add_tr} train | +{add_va} val | +{add_sl} Tier-2 self-learn | +{add_pre} pretrain")
    print(f"  Total train.jsonl: {len(ex_tr):,} | colab_physics_data.zip: {zip_out.stat().st_size / (1024*1024):.2f} MB (CRC OK)")

    if sync_drive and shutil.which("gdrive"):
        subprocess.run([shutil.which("gdrive"), "mutate", "update", DRIVE_ZIP_ID, str(zip_out)], check=False)
        subprocess.run([shutil.which("gdrive"), "mutate", "update", DRIVE_SL_ID, str(sl_p)], check=False)
        print("  Synced colab_physics_data.zip & vana_self_learn.jsonl to Google Drive!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vana Omni-Source Data Harvester (PDF / Web / Image / OCR / Text).")
    parser.add_argument("--path", type=Path, default=None, help="File or directory (.pdf, .txt, .md, .html, images)")
    parser.add_argument("--url", type=str, default=None, help="Webpage or online article URL to read and harvest")
    parser.add_argument("--image", type=Path, default=None, help="Image/screenshot path to OCR and harvest")
    parser.add_argument("--topic", type=str, default="Physics", help="Topic label (e.g. Quantum Mechanics, Optics)")
    parser.add_argument("--level", choices=["Student", "Degree", "PhD", "Professor"], default="Degree")
    parser.add_argument("--sync-drive", action="store_true", help="Auto-upload updated zip & self-learn to Google Drive")
    args = parser.parse_args()

    all_qa: List[Dict[str, str]] = []
    all_pre: List[str] = []

    if args.path:
        qa, pre = harvest_path(args.path, args.topic, args.level)
        all_qa.extend(qa)
        all_pre.extend(pre)
    if args.image:
        txt = ocr_image_file(args.image)
        if txt.strip():
            qa, pre = text_to_teacher_rows(txt, args.image.stem[:32], topic=args.topic, level=args.level)
            all_qa.extend(qa)
            all_pre.extend(pre)
            print(f"  [HARVESTED IMAGE] {args.image.name}: +{len(qa)} teacher Q&As, +{len(pre)} pretrain lines")
    if args.url:
        txt = fetch_url_text(args.url)
        if txt.strip():
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", args.url)[-28:]
            qa, pre = text_to_teacher_rows(txt, slug, topic=args.topic, level=args.level)
            all_qa.extend(qa)
            all_pre.extend(pre)
            print(f"  [HARVESTED URL] {args.url}: +{len(qa)} teacher Q&As, +{len(pre)} pretrain lines")

    merge_and_package(all_qa, all_pre, sync_drive=args.sync_drive)


if __name__ == "__main__":
    main()
