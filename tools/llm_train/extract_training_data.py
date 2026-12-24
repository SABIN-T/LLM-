"""
Multi-Backend Scientific & Textbook Data Extractor for ESP32-S3 TinyLlama Training.

Synthesizes the verified 20 Dec 2026 document extraction stack:
  - Tier 1 (Primary)   : Marker v2.x (Apache-2.0, fast layout-aware PDF -> Markdown + tables)
  - Tier 2 (Academic)  : Nougat (MIT, Swin+mBART PDF -> LaTeX Markdown + Sec. 5.4 repetition filter)
  - Tier 3 (Fast CPU)  : PyMuPDF (fitz) / pypdf structured block extraction
  - Tier 4 (Zero-dep)  : Built-in pure-Python PDF FlateDecode/Tj/TJ extractor + .md/.txt/.html/.jsonl

Outputs ready-to-train corpora matching the ESP32-S3 runtime 1-for-1:
  1. data/extracted_pretrain.txt       Clean prose paragraphs for Stage-1 pretraining & BPE tokenizer
  2. data/extracted_qa.jsonl           Grounded <|facts|>...<|q|>...<|a|> Q&A + distractors + abstention
  3. data/extracted_cited_index.json   Xerj/MCP-compatible local cited index + /api/facts/batch array
  4. data/extraction_report.json       Backend telemetry, dropped pages, safety & formula counts

Usage:
  python extract_training_data.py --input path/to/pdfs_or_file --out_dir data \
      --backend auto --max_qa 20000 --abstention_rate 0.20 --emit_xerj_index
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple
import zlib


SUPPORTED_EXTS = {".pdf", ".md", ".markdown", ".txt", ".html", ".htm", ".jsonl"}

ABSTENTION_REPLIES = [
    "I don't see that in your saved notes yet. If you share the page or fact, I will remember it right away.",
    "I checked your study notes carefully, and that detail isn't written there yet.",
    "I want to stay honest with you—your uploaded notes don't cover that question yet.",
    "That specific detail isn't in your saved material. Try uploading that section and ask again.",
]

MATH_UNICODE_MAP = {
    "\u00d7": "*",     # ×
    "\u00f7": "/",     # ÷
    "\u2212": "-",     # −
    "\u2013": "-",     # –
    "\u2014": " - ",   # —
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u00b2": "^2",    # ²
    "\u00b3": "^3",    # ³
    "\u00b9": "^1",
    "\u00b0": " deg",  # °
    "\u00b1": "+/-",   # ±
    "\u2264": "<=",    # ≤
    "\u2265": ">=",    # ≥
    "\u2260": "!=",    # ≠
    "\u2248": "~=",    # ≈
    "\u2192": "->",    # →
    "\u21d2": "=>",    # ⇒
    "\u221e": "infinity",
    "\u221a": "sqrt",  # √
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03b4": "delta",
    "\u0394": "Delta",
    "\u03b8": "theta",
    "\u03bb": "lambda",
    "\u03bc": "mu",
    "\u03c0": "pi",
    "\u03c3": "sigma",
    "\u03c9": "omega",
    "\u03a9": "ohm",
    "\u03c1": "rho",
    "\u2211": "sum",
    "\u222b": "integral",
    "\u2202": "partial",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
    # Indian CSIR-NET / Word Equation Editor Symbol & MT-Extra PUA glyphs (U+F020..U+F0FF)
    "\uf02b": "+",
    "\uf02d": "-",
    "\uf03d": "=",
    "\uf0ae": "->",
    "\uf0de": "=>",
    "\uf0ac": "<-",
    "\uf0ab": "<->",
    "\uf0b4": "*",
    "\uf0b7": "*",
    "\uf0b8": "/",
    "\uf0b1": "+/-",
    "\uf0a3": "<=",
    "\uf0b3": ">=",
    "\uf0b9": "!=",
    "\uf0bb": "~=",
    "\uf0a5": "infinity",
    "\uf0d6": "sqrt",
    "\uf0b6": "partial",
    "\uf0e5": "sum",
    "\uf0f2": "integral",
    "\uf0d1": "grad",
    "\uf0c5": "oplus",
    "\uf0c4": "otimes",
    "\uf0ce": "in",
    "\uf0cf": "notin",
    "\uf0cc": "subset",
    "\uf0b0": " deg",
    "\uf0a2": "'",
    "\uf0b2": "''",
    "\uf044": "Delta",
    "\uf046": "Phi",
    "\uf047": "Gamma",
    "\uf04c": "Lambda",
    "\uf050": "Pi",
    "\uf051": "Theta",
    "\uf053": "Sigma",
    "\uf057": "Omega",
    "\uf058": "Xi",
    "\uf059": "Psi",
    "\uf061": "alpha",
    "\uf062": "beta",
    "\uf063": "chi",
    "\uf064": "delta",
    "\uf065": "epsilon",
    "\uf066": "phi",
    "\uf067": "gamma",
    "\uf068": "eta",
    "\uf069": "iota",
    "\uf06b": "kappa",
    "\uf06c": "lambda",
    "\uf06d": "mu",
    "\uf06e": "nu",
    "\uf06f": "o",
    "\uf070": "pi",
    "\uf071": "theta",
    "\uf072": "rho",
    "\uf073": "sigma",
    "\uf074": "tau",
    "\uf075": "upsilon",
    "\uf076": "omega",
    "\uf077": "omega",
    "\uf078": "xi",
    "\uf079": "psi",
    "\uf07a": "zeta",
}

ACADEMIC_LEVEL_LABELS = {
    "student": "Student",
    "degree": "Degree",
    "phd": "PhD",
    "professor": "Professor",
}

_LEVEL_PATTERNS = {
    "student": "in simple school-student words",
    "degree": "at undergraduate degree level with formula",
    "phd": "at PhD / CSIR-NET-GATE rigor",
    "professor": "like a university professor with intuition and limits",
}

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F000-\U0001F02F"
    "\U00002300-\U000023FF"
    "]+",
    flags=re.UNICODE,
)

# Zero-PII & Under-20 child-safety patterns
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.I)
_UNSAFE_RE = re.compile(
    r"\b(pornography|explicit sex|self-harm|suicide instructions|make a bomb|pipe bomb|methamphetamine)\b",
    flags=re.I,
)
_FORMULA_RE = re.compile(
    r"(?:\$[^$\n]{2,120}\$|\b[A-Za-z]\s*=\s*[-+A-Za-z0-9_*/^(). ]{2,60})"
)


def strip_emojis_and_pii(text: str) -> Tuple[str, int]:
    """Remove emojis and redact emails, phones, and raw URLs for safe student training."""
    redactions = 0
    text = _EMOJI_RE.sub("", text)
    text, n = _EMAIL_RE.subn("[email]", text)
    redactions += n
    text, n = _PHONE_RE.subn("[phone]", text)
    redactions += n
    text, n = _URL_RE.subn("[link]", text)
    redactions += n
    return text, redactions


def normalize_math_and_text(text: str) -> str:
    """Normalize Unicode math, ligatures, line-break hyphens, and noisy whitespace."""
    # Common PDF ligatures
    for lig, rep in (("\ufb00", "ff"), ("\ufb01", "fi"), ("\ufb02", "fl"), ("\ufb03", "ffi"), ("\ufb04", "ffl")):
        text = text.replace(lig, rep)
    for k, v in MATH_UNICODE_MAP.items():
        text = text.replace(k, v)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin hyphenated words broken across lines (e.g. "algo-\nrithm" -> "algorithm")
    text = re.sub(r"([A-Za-z]{2,})-\n([a-z]{2,})", r"\1\2", text)
    # Remove non-printable ASCII except newline & tab
    text = re.sub(r"[^\x20-\x7E\n\t]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_repetition_collapsed(text: str, min_words: int = 24) -> bool:
    """
    Nougat (arXiv:2308.13418v1, Sec. 5.4) style OCR/generation collapse filter.
    Rejects pages with abnormally low unique-trigram ratio or repeated n-gram bursts.
    """
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    if len(words) < min_words:
        return False
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    if not trigrams:
        return False
    unique_ratio = len(set(trigrams)) / float(len(trigrams))
    if unique_ratio < 0.35:
        return True
    most_common_cnt = Counter(trigrams).most_common(1)[0][1]
    if most_common_cnt >= max(6, int(0.18 * len(trigrams))):
        return True
    return False


def is_safe_for_students(text: str) -> bool:
    return _UNSAFE_RE.search(text) is None


def quality_score(text: str) -> float:
    """Heuristic readability/information score in [0, 1]."""
    if not text:
        return 0.0
    words = re.findall(r"[A-Za-z]{2,}", text)
    if len(words) < 6:
        return 0.1
    alpha_ratio = sum(c.isalpha() or c.isspace() for c in text) / float(max(1, len(text)))
    uniq_ratio = len(set(w.lower() for w in words)) / float(len(words))
    has_punct = 1.0 if any(ch in text for ch in ".!?=") else 0.3
    return max(0.0, min(1.0, 0.45 * alpha_ratio + 0.35 * uniq_ratio + 0.20 * has_punct))


def strip_repeated_headers_footers(pages: List[str]) -> List[str]:
    """Remove boilerplate headers/footers repeated across >= 3 pages and standalone page numbers."""
    if len(pages) < 3:
        cleaned = []
        for p in pages:
            lines = [ln for ln in p.splitlines() if not re.fullmatch(r"\s*(?:page\s*)?\d{1,4}\s*", ln, flags=re.I)]
            cleaned.append("\n".join(lines).strip())
        return cleaned

    line_counts: Counter = Counter()
    for p in pages:
        seen = set()
        for ln in p.splitlines():
            key = re.sub(r"\d+", "#", ln.strip().lower())
            if 4 <= len(key) <= 90 and key not in seen:
                line_counts[key] += 1
                seen.add(key)
    threshold = max(3, int(len(pages) * 0.55))
    drop = {k for k, v in line_counts.items() if v >= threshold}

    out = []
    for p in pages:
        kept = []
        for ln in p.splitlines():
            s = ln.strip()
            if re.fullmatch(r"(?:page\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?", s, flags=re.I):
                continue
            key = re.sub(r"\d+", "#", s.lower())
            if key in drop:
                continue
            kept.append(ln)
        out.append("\n".join(kept).strip())
    return out


# ---------- Built-in Pure-Python PDF Text Extractor (Zero External Dependencies) ----------

def _pdf_unescape_literal(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0x5C and i + 1 < n:  # '\'
            nxt = raw[i + 1]
            esc = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
            if nxt in esc:
                out.append(esc[nxt])
                i += 2
                continue
            if ord("0") <= nxt <= ord("7"):
                oct_digits = raw[i + 1 : i + 4]
                m = re.match(rb"([0-7]{1,3})", oct_digits)
                if m:
                    out.append(int(m.group(1), 8) & 0xFF)
                    i += 1 + len(m.group(1))
                    continue
            out.append(nxt)
            i += 2
            continue
        out.append(b)
        i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="ignore")


def _pdf_extract_tj_text(stream_data: bytes) -> str:
    parts: List[str] = []
    # Match literal strings (...) followed by Tj or arrays [...] followed by TJ
    for block in re.findall(rb"BT(.*?)ET", stream_data, flags=re.S):
        line_parts: List[str] = []
        # Tokenize literal strings and hex strings inside TJ / Tj
        for m in re.finditer(rb"\((?:\\.|[^\\)])*\)\s*Tj|\[(.*?)\]\s*TJ|<([0-9A-Fa-f\s]+)>\s*Tj", block, flags=re.S):
            tok = m.group(0)
            if tok.endswith(b"TJ") and m.group(1) is not None:
                arr = m.group(1)
                for sm in re.finditer(rb"\((?:\\.|[^\\)])*\)|<([0-9A-Fa-f\s]+)>|(-?\d+(?:\.\d+)?)", arr, flags=re.S):
                    s_raw = sm.group(0)
                    if s_raw.startswith(b"("):
                        line_parts.append(_pdf_unescape_literal(s_raw[1:-1]))
                    elif s_raw.startswith(b"<") and sm.group(1) is not None:
                        hx = re.sub(rb"\s+", b"", sm.group(1))
                        if len(hx) % 2 == 1:
                            hx += b"0"
                        try:
                            raw_b = bytes.fromhex(hx.decode("ascii"))
                            line_parts.append(raw_b.decode("latin-1", errors="ignore"))
                        except ValueError:
                            pass
                    elif sm.group(2) is not None:
                        try:
                            if float(sm.group(2)) < -150.0:
                                line_parts.append(" ")
                        except ValueError:
                            pass
            elif tok.startswith(b"("):
                idx = tok.rfind(b")")
                if idx > 1:
                    line_parts.append(_pdf_unescape_literal(tok[1:idx]))
            elif m.group(2) is not None:
                hx = re.sub(rb"\s+", b"", m.group(2))
                if len(hx) % 2 == 1:
                    hx += b"0"
                try:
                    line_parts.append(bytes.fromhex(hx.decode("ascii")).decode("latin-1", errors="ignore"))
                except ValueError:
                    pass
        if line_parts:
            parts.append("".join(line_parts))
    return "\n".join(parts)


def _pdf_has_fonts(data: bytes) -> bool:
    """Return True if a PDF embeds at least one font object (digital text layer)."""
    return bool(re.search(rb"/Type\s*/Font\b|/BaseFont\b", data))


def _pdf_is_scan_only_bytes(pdf_path: Path) -> bool:
    """Quick header/content check to flag image-only scanned PDFs without wasting OCR time."""
    try:
        # Read up to 4 MB sample for huge books (fonts appear early in object tables/pages)
        with pdf_path.open("rb") as f:
            sample = f.read(4 * 1024 * 1024)
            if _pdf_has_fonts(sample):
                return False
            if pdf_path.stat().st_size > 4 * 1024 * 1024:
                f.seek(max(0, pdf_path.stat().st_size - 2 * 1024 * 1024))
                tail = f.read()
                if _pdf_has_fonts(tail):
                    return False
        return True
    except OSError:
        return True


def _clean_split_caps_headers(text: str) -> str:
    """Join split CSIR-NET uppercase word breaks like 'NUCL\\nEAR' or 'PHYSI\\nCS'."""
    return re.sub(r"\b([A-Z]{2,})\n([A-Z]{1,4})\b", r"\1\2", text)


def extract_pdf_builtin(pdf_path: Path) -> List[str]:
    """Pure-Python fallback PDF extractor decoding FlateDecode streams and BT..ET operators.
    Returns [] cleanly for image-only scanned PDFs so binary object headers are NEVER emitted."""
    data = pdf_path.read_bytes()
    if not _pdf_has_fonts(data):
        return []
    pages: List[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, flags=re.S):
        raw = m.group(1)
        decoded = raw
        try:
            decoded = zlib.decompress(raw)
        except zlib.error:
            try:
                decoded = zlib.decompress(raw, -zlib.MAX_WBITS)
            except zlib.error:
                decoded = raw
        if b"BT" in decoded and (b"Tj" in decoded or b"TJ" in decoded):
            txt = _pdf_extract_tj_text(decoded)
            alpha = sum(c.isalpha() for c in txt)
            if len(txt.strip()) >= 20 and alpha >= 10:
                pages.append(_clean_split_caps_headers(txt))
    return pages


def _extract_pdf_pdftotext(pdf_path: Path) -> List[str]:
    """Fast native Poppler/MiKTeX pdftotext extractor with UTF-8 output and page splitting."""
    if _pdf_is_scan_only_bytes(pdf_path):
        return []
    # Run WITH form-feed page breaks so [p.N] citations stay exact
    proc = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"],
        capture_output=True,
        timeout=90,
    )
    if proc.returncode != 0 and not proc.stdout:
        return []
    text = proc.stdout.decode("utf-8", errors="ignore")
    if not text:
        return []
    alpha_count = sum(c.isalpha() for c in text[:20000])
    if alpha_count < 120:
        return []
    raw_pages = text.split("\x0c")
    pages = [_clean_split_caps_headers(p.strip()) for p in raw_pages if len(p.strip()) >= 20]
    return pages


# ---------- Multi-Backend Router: Marker v2 -> Nougat -> PyMuPDF -> pdftotext -> pypdf -> Built-in ----------

def available_backends() -> Dict[str, bool]:
    return {
        "marker": bool(shutil.which("marker_single") or importlib.util.find_spec("marker")),
        "nougat": bool(shutil.which("nougat") or importlib.util.find_spec("nougat")),
        "pymupdf": bool(importlib.util.find_spec("fitz")),
        "pdftotext": bool(shutil.which("pdftotext")),
        "pypdf": bool(importlib.util.find_spec("pypdf")),
        "bs4": bool(importlib.util.find_spec("bs4")),
        "builtin": True,
    }


def _extract_pdf_marker(pdf_path: Path) -> List[str]:
    if shutil.which("marker_single"):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            subprocess.run(
                ["marker_single", str(pdf_path), "--output_dir", str(out_dir)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            mds = sorted(out_dir.rglob("*.md"))
            if mds:
                md_text = mds[0].read_text(encoding="utf-8", errors="ignore")
                return [p.strip() for p in re.split(r"\n-{3,}\n", md_text) if p.strip()]
    from marker.converters.pdf import PdfConverter  # type: ignore
    from marker.models import create_model_dict  # type: ignore
    conv = PdfConverter(artifact_dict=create_model_dict())
    rendered = conv(str(pdf_path))
    text = getattr(rendered, "markdown", str(rendered))
    return [p.strip() for p in re.split(r"\n-{3,}\n", text) if p.strip()]


def _extract_pdf_nougat(pdf_path: Path) -> List[str]:
    if shutil.which("nougat"):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            subprocess.run(
                ["nougat", str(pdf_path), "-o", str(out_dir), "--no-skipping"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            mmds = sorted(out_dir.rglob("*.mmd"))
            if mmds:
                mmd_text = mmds[0].read_text(encoding="utf-8", errors="ignore")
                return [p.strip() for p in re.split(r"\n\s*\[MISSING_PAGE_[^\]]+\]\s*\n|\f", mmd_text) if p.strip()]
    raise RuntimeError("nougat CLI not available")


def _extract_pdf_pymupdf(pdf_path: Path) -> List[str]:
    import fitz  # type: ignore
    doc = fitz.open(str(pdf_path))
    pages = []
    for page in doc:
        pages.append(page.get_text("text", sort=True))
    doc.close()
    return pages


def _extract_pdf_pypdf(pdf_path: Path) -> List[str]:
    from pypdf import PdfReader  # type: ignore
    reader = PdfReader(str(pdf_path))
    return [(p.extract_text() or "") for p in reader.pages]


def extract_document_pages(path: Path, backend: str = "auto") -> Tuple[List[str], str]:
    """Extract raw page strings from PDF, Markdown, TXT, HTML, or JSONL."""
    ext = path.suffix.lower()
    if ext in {".md", ".markdown", ".txt"}:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        pages = [p.strip() for p in re.split(r"\f|\n---\n", txt) if p.strip()]
        return (pages or [txt]), "text_md"

    if ext in {".html", ".htm"}:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        if importlib.util.find_spec("bs4"):
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            return [soup.get_text(separator="\n")], "html_bs4"
        txt = re.sub(r"<[^>]+>", " ", raw)
        return [txt], "html_regex"

    if ext == ".jsonl":
        lines = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    val = obj.get("text") or obj.get("content") or obj.get("answer") or ""
                    if val:
                        lines.append(str(val))
                except json.JSONDecodeError:
                    continue
        return (["\n\n".join(lines)] if lines else []), "jsonl"

    # PDF multi-backend routing
    avail = available_backends()
    order: List[str]
    if backend == "auto":
        order = [b for b in ("marker", "nougat", "pymupdf", "pdftotext", "pypdf", "builtin") if avail.get(b)]
    elif backend == "marker":
        order = ["marker", "pymupdf", "pdftotext", "pypdf", "builtin"]
    elif backend == "nougat":
        order = ["nougat", "marker", "pymupdf", "pdftotext", "pypdf", "builtin"]
    elif backend == "pdftotext":
        order = ["pdftotext", "pymupdf", "pypdf", "builtin"]
    elif backend == "pymupdf":
        order = ["pymupdf", "pdftotext", "pypdf", "builtin"]
    else:
        order = ["builtin"]

    if _pdf_is_scan_only_bytes(path) and backend in ("auto", "pdftotext", "builtin", "pymupdf"):
        if not avail.get("marker") and not avail.get("nougat"):
            return [], "scan_only"

    for name in order:
        if not avail.get(name):
            continue
        try:
            if name == "marker":
                pages = _extract_pdf_marker(path)
            elif name == "nougat":
                pages = _extract_pdf_nougat(path)
            elif name == "pymupdf":
                pages = _extract_pdf_pymupdf(path)
            elif name == "pdftotext":
                pages = _extract_pdf_pdftotext(path)
            elif name == "pypdf":
                pages = _extract_pdf_pypdf(path)
            else:
                pages = extract_pdf_builtin(path)
            if pages and any(len(p.strip()) >= 15 for p in pages):
                return pages, name
        except Exception:
            continue
    return [], "scan_only" if _pdf_is_scan_only_bytes(path) else "failed"


# ---------- Chunking, Deduplication & Automatic Grounded Q&A Construction ----------

def chunk_pages(
    pages: List[str],
    source_file: str,
    backend_used: str,
    min_chars: int = 45,
    max_chars: int = 380,
    subject: str = "",
    level: str = "",
    source_folder: str = "",
) -> Tuple[List[dict], dict]:
    pages = strip_repeated_headers_footers(pages)
    chunks: List[dict] = []
    seen_hashes = set()
    stats = {
        "pages_total": len(pages),
        "pages_dropped_rep": 0,
        "pages_dropped_unsafe": 0,
        "pii_redactions": 0,
        "formulas_found": 0,
        "duplicates_dropped": 0,
    }

    current_section = Path(source_file).stem.replace("_", " ").title()
    for p_idx, raw_page in enumerate(pages, start=1):
        clean_p, n_pii = strip_emojis_and_pii(raw_page)
        stats["pii_redactions"] += n_pii
        clean_p = normalize_math_and_text(clean_p)
        if not clean_p:
            continue
        if not is_safe_for_students(clean_p):
            stats["pages_dropped_unsafe"] += 1
            continue
        if is_repetition_collapsed(clean_p):
            stats["pages_dropped_rep"] += 1
            continue

        paragraphs = [blk.strip() for blk in re.split(r"\n\s*\n", clean_p) if blk.strip()]
        for para in paragraphs:
            # Update current section heading from Markdown headers
            heading_m = re.match(r"^#{1,4}\s+(.+)$", para)
            if heading_m:
                current_section = heading_m.group(1).strip()[:80]
                continue
            # Also split overly long blocks cleanly on sentence boundaries
            if len(para) > max_chars:
                sentences = re.split(r"(?<=[.!?])\s+", para.replace("\n", " "))
                buf = ""
                sub_blocks = []
                for s in sentences:
                    s = s.strip()
                    if not s:
                        continue
                    if len(buf) + len(s) + 1 <= max_chars:
                        buf = (buf + " " + s).strip()
                    else:
                        if len(buf) >= min_chars:
                            sub_blocks.append(buf)
                        buf = s
                if len(buf) >= min_chars:
                    sub_blocks.append(buf)
            else:
                sub_blocks = [re.sub(r"\s+", " ", para)] if len(para) >= min_chars else []

            for blk in sub_blocks:
                q_sc = quality_score(blk)
                if q_sc < 0.42:
                    continue
                norm_key = re.sub(r"[^a-z0-9]+", "", blk.lower())
                if len(norm_key) < 25:
                    continue
                h = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    stats["duplicates_dropped"] += 1
                    continue
                seen_hashes.add(h)
                formulas = _FORMULA_RE.findall(blk)
                stats["formulas_found"] += len(formulas)
                chunks.append(
                    {
                        "doc_id": f"{Path(source_file).stem}_{h[:8]}",
                        "source_file": source_file,
                        "source_folder": source_folder,
                        "subject": subject or current_section,
                        "level": level or "degree",
                        "backend": backend_used,
                        "page": p_idx,
                        "section": current_section,
                        "citation": f"{source_file} [p.{p_idx}]",
                        "sha256": h,
                        "text": blk,
                        "formulas": formulas[:6],
                        "quality_score": round(q_sc, 3),
                    }
                )
    return chunks, stats


def _format_prompt(facts: List[str], question: str) -> str:
    lines = ["<|facts|>"]
    for f in facts:
        lines.append(f"- {f}")
    lines.append(f"<|q|>{question}")
    lines.append("<|a|>")
    return "\n".join(lines)


def _derive_qa_from_chunk(chunk: dict, level_tags: bool = False) -> List[Tuple[str, str, str]]:
    """Build natural grounded (question, answer, level) triples from definitions,
    theorems, formulas, CSIR-NET/GATE/JEST/TIFR MCQs, tables, and prose."""
    text = chunk["text"]
    section = chunk.get("subject") or chunk["section"]
    lvl = chunk.get("level", "degree").lower()
    if lvl not in ACADEMIC_LEVEL_LABELS:
        lvl = "degree"
    lvl_tag = f"[Level: {ACADEMIC_LEVEL_LABELS[lvl]}] " if level_tags else ""
    pairs: List[Tuple[str, str, str]] = []

    # 1. Definition / Law / Theorem sentences
    for m in re.finditer(
        r"\b([A-Z][A-Za-z0-9\-']+(?:\s+[A-Za-z0-9\-']+){0,4}?)\s+(is defined as|is|are|refers to|means|states that|represents|satisfies)\s+([^.?!]{18,190}[.?!])",
        text,
    ):
        term = m.group(1).strip()
        verb = m.group(2).strip()
        desc = m.group(3).strip().rstrip(".")
        if term.lower() in {"this", "that", "there", "these", "those", "it", "they", "which", "what", "here", "where", "when", "from", "with", "for"}:
            continue
        pairs.append((f"{lvl_tag}What is {term}?", f"{term} {verb} {desc}.", lvl))
        if lvl in ("student", "degree"):
            pairs.append((f"{lvl_tag}Explain {term} {_LEVEL_PATTERNS[lvl]}.", f"According to your {section} notes, {term} {verb} {desc}.", lvl))
        else:
            pairs.append((f"{lvl_tag}State {term} {_LEVEL_PATTERNS[lvl]}.", f"From {section}: {term} {verb} {desc}.", lvl))

    # 2. Formula / equation extraction
    for form in chunk["formulas"][:2]:
        clean_f = form.strip().strip("$")
        if len(clean_f) >= 5 and "=" in clean_f:
            lhs = clean_f.split("=")[0].strip()
            if 1 <= len(lhs) <= 24:
                pairs.append(
                    (f"{lvl_tag}What is the formula for {lhs} in {section}?", f"From your saved notes, the relation is {clean_f}.", lvl)
                )

    # 3. CSIR-NET / GATE / JEST / TIFR / JAM exam question detection
    if re.search(r"\([aA]\).*\([bB]\)", text) and len(text) >= 60:
        q_stem = re.split(r"\([aA]\)", text, maxsplit=1)[0].strip()
        q_stem = re.sub(r"^\d+[\.\)]\s*", "", q_stem)
        if 20 <= len(q_stem) <= 220:
            pairs.append(
                (f"{lvl_tag}Review this {section} exam question: {q_stem}", text, lvl)
            )

    # 4. Markdown table row Q&A
    if "|" in text and "---" not in text:
        cols = [c.strip() for c in text.split("|") if c.strip()]
        if len(cols) >= 2 and len(cols[0]) <= 40:
            pairs.append(
                (f"{lvl_tag}What does the table say about {cols[0]}?", f"Your notes list {cols[0]} as {', '.join(cols[1:])}.", lvl)
            )

    # 5. General grounded summary Q&A fallback for clean prose chunks
    if not pairs and len(text) >= 65:
        first_sent = re.split(r"(?<=[.!?])\s+", text)[0].strip()
        if 30 <= len(first_sent) <= 240:
            pairs.append((f"{lvl_tag}What do my notes say about {section}?", first_sent, lvl))

    return pairs[:4]


def build_training_qa(
    chunks: List[dict],
    max_qa: int = 20000,
    abstention_rate: float = 0.20,
    seed: int = 42,
    level_tags: bool = False,
) -> List[dict]:
    if not chunks:
        return []
    rng = random.Random(seed)
    base_items: List[Tuple[dict, str, str, str]] = []
    for ch in chunks:
        for q, a, lvl in _derive_qa_from_chunk(ch, level_tags=level_tags):
            base_items.append((ch, q, a, lvl))
    if not base_items:
        return []

    rng.shuffle(base_items)
    examples: List[dict] = []
    pool_texts = [c["text"] for c in chunks]
    idx = 0
    while len(examples) < max_qa and idx < max(len(base_items), min(max_qa, len(base_items) * 2)):
        ch, q, a, lvl = base_items[idx % len(base_items)]
        idx += 1
        is_abs = (rng.random() < abstention_rate) and len(pool_texts) >= 2
        if is_abs:
            others = [t for t in pool_texts if t != ch["text"]]
            k_dist = min(len(others), rng.randint(1, 3))
            facts = rng.sample(others, k=k_dist)
            examples.append(
                {
                    "prompt": _format_prompt(facts, q),
                    "answer": rng.choice(ABSTENTION_REPLIES),
                    "grounded": False,
                    "level": lvl,
                    "subject": ch.get("subject", ch["section"]),
                    "source": ch["citation"],
                }
            )
        else:
            others = [t for t in pool_texts if t != ch["text"]]
            n_dist = min(len(others), rng.randint(0, 2))
            facts = [ch["text"]] + (rng.sample(others, k=n_dist) if n_dist else [])
            rng.shuffle(facts)
            examples.append(
                {
                    "prompt": _format_prompt(facts, q),
                    "answer": a,
                    "grounded": True,
                    "level": lvl,
                    "subject": ch.get("subject", ch["section"]),
                    "source": ch["citation"],
                }
            )
    return examples


def collect_input_files(target: Path) -> List[Path]:
    if target.is_file():
        return [target] if target.suffix.lower() in SUPPORTED_EXTS else []
    if target.is_dir():
        return sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    return []


def _extract_one_worker(task: Tuple[str, str, str, str, str]) -> Tuple[str, str, List[dict], dict]:
    fp_str, backend, subject, level, source_folder = task
    fp = Path(fp_str)
    pages, used = extract_document_pages(fp, backend=backend)
    if not pages:
        return fp.name, used, [], {"pages_total": 0, "pages_dropped_rep": 0, "pages_dropped_unsafe": 0, "pii_redactions": 0, "formulas_found": 0, "duplicates_dropped": 0}
    chunks, st = chunk_pages(pages, fp.name, used, subject=subject, level=level, source_folder=source_folder)
    return fp.name, used, chunks, st


def run_extraction(
    input_path: Path,
    out_dir: Path,
    backend: str = "auto",
    max_qa: int = 20000,
    abstention_rate: float = 0.20,
    emit_xerj_index: bool = True,
    seed: int = 42,
    workers: int = 1,
    level_tags: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = collect_input_files(input_path)
    all_chunks: List[dict] = []
    agg = {
        "input": str(input_path),
        "requested_backend": backend,
        "available_backends": available_backends(),
        "files_processed": 0,
        "files_scan_only": 0,
        "backends_used": {},
        "pages_total": 0,
        "pages_dropped_rep": 0,
        "pages_dropped_unsafe": 0,
        "pii_redactions": 0,
        "formulas_found": 0,
        "duplicates_dropped": 0,
        "chunks_kept": 0,
        "qa_generated": 0,
    }

    tasks = [(str(fp), backend, "", "", "") for fp in files]
    results = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 4)) as ex:
            futs = [ex.submit(_extract_one_worker, t) for t in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())
    else:
        for t in tasks:
            results.append(_extract_one_worker(t))

    for _, used, chunks, st in results:
        if used == "scan_only":
            agg["files_scan_only"] += 1
            continue
        if not chunks:
            continue
        all_chunks.extend(chunks)
        agg["files_processed"] += 1
        agg["backends_used"][used] = agg["backends_used"].get(used, 0) + 1
        for k in ("pages_total", "pages_dropped_rep", "pages_dropped_unsafe", "pii_redactions", "formulas_found", "duplicates_dropped"):
            agg[k] += st[k]

    agg["chunks_kept"] = len(all_chunks)
    qa_rows = build_training_qa(
        all_chunks, max_qa=max_qa, abstention_rate=abstention_rate, seed=seed, level_tags=level_tags
    )
    agg["qa_generated"] = len(qa_rows)

    pretrain_path = out_dir / "extracted_pretrain.txt"
    with pretrain_path.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(ch["text"] + "\n")

    qa_path = out_dir / "extracted_qa.jsonl"
    with qa_path.open("w", encoding="utf-8") as f:
        for row in qa_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if emit_xerj_index:
        idx_path = out_dir / "extracted_cited_index.json"
        payload = {
            "schema": "xerj_cited_chunks_v1",
            "source_count": agg["files_processed"],
            "chunk_count": len(all_chunks),
            "chunks": all_chunks,
            "esp32_facts_batch": [
                {"id": ch["doc_id"], "text": f"{ch['text']} ({ch['citation']})"} for ch in all_chunks
            ],
        }
        idx_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = out_dir / "extraction_report.json"
    report_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-backend scientific/textbook PDF extractor (Marker v2 / Nougat / PyMuPDF / pdftotext / built-in)."
    )
    parser.add_argument("--input", type=Path, required=True, help="PDF/MD/TXT/HTML/JSONL file or folder")
    parser.add_argument("--out_dir", type=Path, default=Path("data"))
    parser.add_argument("--backend", choices=["auto", "marker", "nougat", "pymupdf", "pdftotext", "builtin"], default="auto")
    parser.add_argument("--max_qa", type=int, default=20000)
    parser.add_argument("--abstention_rate", type=float, default=0.20)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--level_tags", action="store_true", default=False)
    parser.add_argument("--emit_xerj_index", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_extraction(
        input_path=args.input,
        out_dir=args.out_dir,
        backend=args.backend,
        max_qa=args.max_qa,
        abstention_rate=args.abstention_rate,
        emit_xerj_index=args.emit_xerj_index,
        seed=args.seed,
        workers=args.workers,
        level_tags=args.level_tags,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
