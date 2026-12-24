"""
All-5-Folder Physics Corpus Builder (0 LLM tokens for bulk digital PDF extraction).

Downloads curated Physics PDFs across:
  1. CSIR-NET Assignments (all 10 PDFs, PhD/exam level)
  2. Physics Books and Others (School -> Degree -> PhD -> Professor canonical library)
  3. Career Endeavour material (representative multi-subject PDFs)
  4. Topic Wise Assignment (NET, GATE, JEST, TIFR)
  5. Atomic-Molecular

Extracts every digital PDF in parallel via `pdftotext` + PUA math decoder +
Nougat repetition-collapse filter + Zero-PII & Under-20 safety scrubbing.
Flags scan-only PDFs cleanly in `data/scan_only_manifest.json` for optional
Colab T4 GPU OCR with Marker v2 / Nougat.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_training_data import (
    ABSTENTION_REPLIES,
    ACADEMIC_LEVEL_LABELS,
    _format_prompt,
    build_training_qa,
    chunk_pages,
    extract_document_pages,
    strip_emojis_and_pii,
)

# Curated catalog: (drive_id, local_name, folder, subject, level)
CURATED_DRIVE_CATALOG: List[Tuple[str, str, str, str, str]] = [
    # --- Folder 1: CSIR-NET Assignments (all 10) ---
    ("1WUZiYMaTSQVIgM6jH2vI_MF1p4NOVkx_", "CSIR_Atomic_Molecular.pdf", "CSIR_NET_Assignments", "Atomic & Molecular Physics", "phd"),
    ("1chLHyNw3z-kSlPW29wr4sh0tGQ7P0ISg", "CSIR_Classical_Mechanics.pdf", "CSIR_NET_Assignments", "Classical Mechanics", "phd"),
    ("1WSI64orl7P68BdVyO9fevN-0shgC6UMx", "CSIR_Electronics.pdf", "CSIR_NET_Assignments", "Electronics", "phd"),
    ("1FMPGwc9RDMqrKZPA6OkPa_kQwbhY0ASJ", "CSIR_EMT.pdf", "CSIR_NET_Assignments", "Electromagnetic Theory", "phd"),
    ("1G2KUlwQCwWeQ79o2_vdy2iOtsfmxgAAM", "CSIR_Mathematical_Physics.pdf", "CSIR_NET_Assignments", "Mathematical Physics", "phd"),
    ("1FDduSERbY9TORHdXcSsWo0vbbNgjYj8d", "CSIR_NET_PartA_2013_2024.pdf", "CSIR_NET_Assignments", "General Aptitude & Exam", "phd"),
    ("1VQEvT3UfV6UIB7W2O16kLtgHlj50MJdg", "CSIR_Nuclear_Particle.pdf", "CSIR_NET_Assignments", "Nuclear & Particle Physics", "phd"),
    ("1a4lBmtgvH6FVpScnwe2Go5A_UghLA2rv", "CSIR_Quantum_Mechanics.pdf", "CSIR_NET_Assignments", "Quantum Mechanics", "phd"),
    ("1eVathiuOW9uGJBUKbZafswL71M31YYVr", "CSIR_Solid_State.pdf", "CSIR_NET_Assignments", "Solid State Physics", "phd"),
    ("1fibiJfzFjbcNsiCFQ7uodmsRp9CJfGMI", "CSIR_Thermo_Stats.pdf", "CSIR_NET_Assignments", "Thermodynamics & Statistical Mechanics", "phd"),

    # --- Folder 2: Physics Books - School (student) ---
    ("1pKh7yL9gVInGJEXYI5AKwANJHjjwiRCk", "NCERT_Class11_Pt1.pdf", "Physics_Books_Others", "Classical Mechanics", "student"),
    ("1Uj2HG_awvBlNrTRrucB_gY492K9UhuKw", "NCERT_Class11_Pt2.pdf", "Physics_Books_Others", "Thermodynamics & Statistical Mechanics", "student"),
    ("1s8-vlBstmEtoa6JiIN6dr0YcM4deAQAe", "NCERT_Class12_Pt1.pdf", "Physics_Books_Others", "Electromagnetic Theory", "student"),
    ("1edwp3Gj9gZzDvm2ErKoj2urZQweiyXxW", "NCERT_Class12_Pt2.pdf", "Physics_Books_Others", "Optics & Modern Physics", "student"),
    ("1yjRI-Lb06Ql798dIxpWPCHxHhE8HHTtu", "HC_Verma_Solutions.pdf", "Physics_Books_Others", "Classical Mechanics", "student"),
    ("1xu1J5RYiiaWn6e2RWE7q9A2MOxyBS8Gs", "Hawking_Theory_of_Everything.pdf", "Physics_Books_Others", "Astrophysics & Relativity", "student"),

    # --- Folder 2: Physics Books - Undergraduate (degree) ---
    ("1IGtP5un-ydysfrR7BrFOuW2sx8wLGZEA", "Feynman_Lectures_I.pdf", "Physics_Books_Others", "Classical Mechanics", "degree"),
    ("1DKXSSZnpVUFtJc6atX3X85rE55lmQLE4", "Feynman_Lectures_II.pdf", "Physics_Books_Others", "Electromagnetic Theory", "degree"),
    ("1H54lNC8uTEWQ4nEG_P3XnyYNpqfs8TUi", "Feynman_Lectures_III.pdf", "Physics_Books_Others", "Quantum Mechanics", "degree"),
    ("1h1dM8-wPL-SPrFbgk68fSSIr7toZJGtB", "Kleppner_Kolenkow_Mechanics.pdf", "Physics_Books_Others", "Classical Mechanics", "degree"),
    ("1Ys2nnFy3Guod1RVGUAffDjC_ntvyQhLC", "Purcell_Morin_EM.pdf", "Physics_Books_Others", "Electromagnetic Theory", "degree"),
    ("1new7Afc8s_zjTpPzBDkuEAKb41g-bhVv", "Griffiths_Electrodynamics.pdf", "Physics_Books_Others", "Electromagnetic Theory", "degree"),
    ("1I3CH1cGMfrHpmPuomtZGMA4Fhz8U2tG1", "Griffiths_EM_Solutions.pdf", "Physics_Books_Others", "Electromagnetic Theory", "degree"),
    ("11RsJyVO1GFxB5UmbljXfbZ7c__EjSgP3", "Griffiths_QM.pdf", "Physics_Books_Others", "Quantum Mechanics", "degree"),
    ("1CFxskQqKKA7YAuBFBZi-BqKT3FpbFvq-", "Griffiths_QM_Solutions.pdf", "Physics_Books_Others", "Quantum Mechanics", "degree"),
    ("1_OFP1G4Yk_6cZk3Vyy8jHMh0kz6HaiAi", "Zettili_QM.pdf", "Physics_Books_Others", "Quantum Mechanics", "degree"),
    ("1pfrA0vyREFzFtIdW-Mfxp6hM3cJ4dK2_", "Aruldhas_QM.pdf", "Physics_Books_Others", "Quantum Mechanics", "degree"),
    ("16EnXwltyRkEd9JXv7LWxPpRWJKRzPO_t", "Aruldhas_500_QM_Problems.pdf", "Physics_Books_Others", "Quantum Mechanics", "degree"),
    ("1MutNgurb00mzYlQQ2fR0gxKnnX29glo9", "Kittel_Thermal_Physics.pdf", "Physics_Books_Others", "Thermodynamics & Statistical Mechanics", "degree"),
    ("1BFRt0_KJWqEbf9s8N4t2X1-FQekgSSe5", "Arfken_Weber_Math_Methods.pdf", "Physics_Books_Others", "Mathematical Physics", "degree"),
    ("1t9GIQ8Lttxt9i_SW8IgqwZK_BNSGPgEV", "Math_Handbook_Formulas.pdf", "Physics_Books_Others", "Mathematical Physics", "degree"),
    ("1tch936UJPBfRR5jqjDsU4Txtugs1MtyS", "Nirali_Atomic_Molecular.pdf", "Physics_Books_Others", "Atomic & Molecular Physics", "degree"),
    ("1bCPx_OI96B5OJUAQ4QfdU2i1vWVDB1vM", "Barrow_Molecular_Spectroscopy.pdf", "Physics_Books_Others", "Atomic & Molecular Physics", "degree"),
    ("12ArZ3nnmz7kYRxPFxrEHnIYYde-MIWQR", "Griffiths_Nuclear_Particle.pdf", "Physics_Books_Others", "Nuclear & Particle Physics", "degree"),
    ("1FvL3N86TnWJrkmIkkx76uti2KLkIlWNx", "Griffiths_Nuclear_Solutions.pdf", "Physics_Books_Others", "Nuclear & Particle Physics", "degree"),
    ("1aIzZv702O3EWL27Hzs0EpG3xu1aqIICK", "Einstein_Relativity.pdf", "Physics_Books_Others", "Astrophysics & Relativity", "degree"),
    ("1Zepvoq2hyLQc42weHzyq5XKxERyBc_ul", "General_Relativity_Intro.pdf", "Physics_Books_Others", "Astrophysics & Relativity", "professor"),
    ("1uzhFcesucAPJH8aUUNtjFkwqWn1bdCm5", "Upadhyay_Classical_Mechanics.pdf", "Physics_Books_Others", "Classical Mechanics", "degree"),
    ("16CdelcHLdt5UO-FlajOLnhiJR0YfSiXJ", "Tokheim_Digital_Principles.pdf", "Physics_Books_Others", "Electronics", "degree"),

    # --- Folder 2: Physics Books - Graduate / Research (phd & professor) ---
    ("1lHDl-NaRmumUQ80QyKZMFk2CGOHFBfVd", "Goldstein_Classical_Mechanics.pdf", "Physics_Books_Others", "Classical Mechanics", "professor"),
    ("1isZIsO8RN3vyG_o47o5pYZxcGPbhX5DW", "Goldstein_Solutions.pdf", "Physics_Books_Others", "Classical Mechanics", "phd"),
    ("1was97FEXkcmcsp8OmhKdaKpabPUU7NBM", "Bjorken_Drell_Relativistic_QM.pdf", "Physics_Books_Others", "Quantum Mechanics", "professor"),
    ("10jHQEWvwGbHHdIRoxtI32zRJfdy0-Zv5", "Schweber_Relativistic_QFT.pdf", "Physics_Books_Others", "Quantum Mechanics", "professor"),
    ("1bgB0IJffzbP-xQq6ssXQLP4swiTVmXVa", "Pathria_Statistical_Mechanics.pdf", "Physics_Books_Others", "Thermodynamics & Statistical Mechanics", "professor"),
    ("1dTqCy3qHDJzH8D7uNdrQNbtxniL3LURq", "Altland_Simons_CMFT.pdf", "Physics_Books_Others", "Solid State Physics", "professor"),
    ("1lru0eclXjTBovdn4weKxCWzu8c3qUdLG", "Kittel_Solid_State_Solutions.pdf", "Physics_Books_Others", "Solid State Physics", "phd"),
    ("1tm6fVc-PCnTekESl6LEOs7a0BkqG9d7s", "Das_Ferbel_Nuclear_Particle.pdf", "Physics_Books_Others", "Nuclear & Particle Physics", "phd"),
    ("1eKMYl76XoKctnzawa0fp2FtEqfXelhSS", "Padmanabhan_Astrophysics_Vol2.pdf", "Physics_Books_Others", "Astrophysics & Relativity", "professor"),
    ("1KWOGLtVXsewLDUVcYpSy_I294V92zaW8", "1000_Solved_Modern_Physics.pdf", "Physics_Books_Others", "Quantum Mechanics", "degree"),
    ("1-WRJMQfWEHUpBy0ef8n5DvihvMasassj", "Irodov_General_Physics.pdf", "Physics_Books_Others", "Classical Mechanics", "degree"),
    ("1IObpvo54vvbh-hoi4WY5M2F8n4SdSaOZ", "Kothari_Research_Methodology.pdf", "Physics_Books_Others", "Research Methodology", "professor"),
    ("17g-tT3B4v-d9Xc4hGWiyKgVVojlaC5mR", "CSIR_GATE_TIFR_Reference_Books.pdf", "Physics_Books_Others", "General Aptitude & Exam", "phd"),

    # --- Folder 2: TIFR & JAM Solved Papers ---
    ("16ggXqF6vfhcDO2cqOnqwbSLT95ieMp6X", "TIFR_2011_Solved.pdf", "Physics_Books_Others", "General Aptitude & Exam", "phd"),
    ("16ANgnY2_Syev9QUIAOJArs9uOT1l-sx5", "TIFR_2012_Solved.pdf", "Physics_Books_Others", "General Aptitude & Exam", "phd"),
    ("1-VismZC2LHHcC7oqmtC9i3oA-ZBJtTN", "TIFR_2013_Solved.pdf", "Physics_Books_Others", "General Aptitude & Exam", "phd"),
    ("1K_gZuF3vJEqLkH_2v6yWVo-hRsd_Emk-", "TIFR_2017_Solved.pdf", "Physics_Books_Others", "General Aptitude & Exam", "phd"),
    ("1aOh_R1MI2c0xICQybQE--JhhSv1H_Ajd", "TIFR_2018_Paper.pdf", "Physics_Books_Others", "General Aptitude & Exam", "phd"),
    ("1zrJi97hj86fXCnb7-C5vmt8IE3m6QcP9", "JAM_2013_Questions.pdf", "Physics_Books_Others", "General Aptitude & Exam", "degree"),
    ("1zMuZm4T1vY2mIavMfTkr869fybwtY6cU", "JAM_2015_Questions.pdf", "Physics_Books_Others", "General Aptitude & Exam", "degree"),
    ("1KVO5yQ5uBtj_2Z6ZAp2UmunijuShvFVC", "JAM_2018_Questions.pdf", "Physics_Books_Others", "General Aptitude & Exam", "degree"),

    # --- Folders 3, 4 & 5: Atomic_Molecular, Topic_Wise_Assignments, Career_Endeavour ---
    ("1Yz_WWFN3Y3ksMVxkjLfFK3jsTKrP7-z1", "TW_Atomic_Physics.pdf", "Atomic_Molecular", "Atomic & Molecular Physics", "phd"),
    ("17_4keT9cKoHUmHjyg3GNtGFvHLB34a4f", "TW_Molecular_Physics.pdf", "Atomic_Molecular", "Atomic & Molecular Physics", "phd"),
    ("1nuTzznJYGrU5uOMX-k2u_2b3w0fLCd9F", "TW_GATE_PartA_2014_2024.pdf", "Topic_Wise_Assignments", "General Aptitude & Exam", "phd"),
    ("1lzYtzauwq0b7xvR6iO8-S7mbcrPSqBZv", "CE_Atomic_Molecular.pdf", "Career_Endeavour", "Atomic & Molecular Physics", "phd"),
    ("1-LIpMwULbI1gL_QvvjWCxv-h-3hwqis6", "CE_Electronics.pdf", "Career_Endeavour", "Electronics", "phd"),
    ("14Vb4klBEivTMKc-PTuq7ej8xgmzK6-SA", "CE_JNU_2001_2012.pdf", "Career_Endeavour", "General Aptitude & Exam", "degree"),
    ("1bmRHpJZNvY7jD04ioKoJd9CPYPa-zgsN", "CE_Solid_State.pdf", "Career_Endeavour", "Solid State Physics", "phd"),
    ("1cXW_S_gyK57se4v1gdQ1LbpdXg1uUHUl", "CE_Nuclear_Particle.pdf", "Career_Endeavour", "Nuclear & Particle Physics", "phd"),
    ("1OV5-pLYqJBEHY_Y0Q0Nqgr_dhMZV-EYA", "CE_Nuclear_Notes.pdf", "Career_Endeavour", "Nuclear & Particle Physics", "phd"),
    ("1UmTZfEn0Fk9JcNyTmQoGlenD-doUGovU", "CE_QM_Assignment.pdf", "Career_Endeavour", "Quantum Mechanics", "phd"),
    ("1873bFgYnMDgu7304xvf9Ay-2BfDbnA7W", "CE_Kinetic_Thermo.pdf", "Career_Endeavour", "Thermodynamics & Statistical Mechanics", "phd"),
]

# Reuse already-downloaded probe files if present
PROBE_REUSE = {
    "Kothari_Research_Methodology.pdf": "kothari.pdf",
    "CE_Nuclear_Notes.pdf": "nuclear_ce.pdf",
    "CE_Nuclear_Particle.pdf": "ce_nuclear_book.pdf",
    "CE_QM_Assignment.pdf": "ce_qm_assign.pdf",
    "TW_Atomic_Physics.pdf": "tw_atomic.pdf",
    "CSIR_Nuclear_Particle.pdf": "csir_nuclear.pdf",
    "Hawking_Theory_of_Everything.pdf": "theory_everything.pdf",
}

DIGEST_BUCKETS = {
    "classical_relativity": {"Classical Mechanics", "Astrophysics & Relativity"},
    "quantum_atomic_mol": {"Quantum Mechanics", "Atomic & Molecular Physics"},
    "emt_electronics": {"Electromagnetic Theory", "Electronics", "Optics & Modern Physics"},
    "thermo_stat_solid": {"Thermodynamics & Statistical Mechanics", "Solid State Physics"},
    "math_nuclear_astro": {"Mathematical Physics", "Nuclear & Particle Physics", "Research Methodology"},
    "exam_problems": {"General Aptitude & Exam"},
}


def download_catalog(pdf_dir: Path, probe_dir: Path, delay_s: float = 0.8) -> List[dict]:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    gdrive_bin = shutil.which("gdrive") or "gdrive"
    print(f"Using gdrive CLI: {gdrive_bin}", flush=True)
    failures: List[dict] = []
    downloaded = 0
    reused = 0
    for idx, (fid, local_name, folder, subject, level) in enumerate(CURATED_DRIVE_CATALOG, 1):
        dst = pdf_dir / local_name
        if dst.exists() and dst.stat().st_size > 2048:
            reused += 1
            continue
        probe_name = PROBE_REUSE.get(local_name)
        if probe_name and (probe_dir / probe_name).exists() and (probe_dir / probe_name).stat().st_size > 2048:
            shutil.copy2(probe_dir / probe_name, dst)
            reused += 1
            print(f"[{idx:02d}/{len(CURATED_DRIVE_CATALOG)}] REUSE {local_name}", flush=True)
            continue

        ok = False
        last_err = ""
        for attempt in range(1, 4):
            try:
                proc = subprocess.run(
                    [gdrive_bin, "readonly", "download", fid, "--out", str(dst)],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 1024:
                    ok = True
                    downloaded += 1
                    print(f"[{idx:02d}/{len(CURATED_DRIVE_CATALOG)}] OK {local_name} ({dst.stat().st_size / (1024*1024):.1f} MB)", flush=True)
                    break
                last_err = (proc.stderr or proc.stdout or "").strip()[:180]
            except Exception as exc:
                last_err = str(exc)[:180]
            if dst.exists() and dst.stat().st_size <= 1024:
                dst.unlink(missing_ok=True)
            wait_s = 3 * (2 ** (attempt - 1))
            time.sleep(wait_s)
        if not ok:
            print(f"[{idx:02d}/{len(CURATED_DRIVE_CATALOG)}] SKIP {local_name}: {last_err}", flush=True)
            failures.append({"id": fid, "name": local_name, "folder": folder, "subject": subject, "level": level, "error": last_err})
        time.sleep(delay_s)

    print(f"Download summary: newly_downloaded={downloaded}, reused={reused}, failed={len(failures)}", flush=True)
    return failures


def _extract_worker(entry: Tuple[str, str, str, str, str, str]) -> dict:
    fp_str, fid, local_name, folder, subject, level = entry
    fp = Path(fp_str)
    size_mb = round(fp.stat().st_size / (1024 * 1024), 2) if fp.exists() else 0.0
    if not fp.exists() or fp.stat().st_size < 1024:
        return {"name": local_name, "id": fid, "folder": folder, "subject": subject, "level": level, "size_mb": size_mb, "backend": "missing", "chunks": [], "stats": {}}
    pages, used = extract_document_pages(fp, backend="auto")
    if not pages or used in ("scan_only", "failed"):
        return {"name": local_name, "id": fid, "folder": folder, "subject": subject, "level": level, "size_mb": size_mb, "backend": used, "chunks": [], "stats": {}}
    chunks, st = chunk_pages(
        pages, local_name, used, min_chars=50, max_chars=380,
        subject=subject, level=level, source_folder=folder,
    )
    return {"name": local_name, "id": fid, "folder": folder, "subject": subject, "level": level, "size_mb": size_mb, "backend": used, "chunks": chunks, "stats": st}


def extract_all_pdfs(pdf_dir: Path, scratch_out: Path, data_out: Path, workers: int = 10, failures: List[dict] | None = None) -> dict:
    scratch_out.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)
    entries = [
        (str(pdf_dir / local_name), fid, local_name, folder, subject, level)
        for (fid, local_name, folder, subject, level) in CURATED_DRIVE_CATALOG
    ]
    results = []
    with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(_extract_worker, e) for e in entries]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  EXTRACTED {res['name']:36s} | {res['backend']:10s} | {len(res['chunks']):5d} chunks | {res['size_mb']:5.1f} MB")

    all_chunks: List[dict] = []
    scan_only: List[dict] = []
    digital_books: List[dict] = []
    seen_sha = set()
    dup_cross = 0

    for r in results:
        if r["backend"] in ("scan_only", "failed", "missing") or not r["chunks"]:
            scan_only.append({
                "name": r["name"], "drive_id": r["id"], "folder": r["folder"],
                "subject": r["subject"], "level": r["level"], "size_mb": r["size_mb"], "status": r["backend"],
            })
            continue
        kept_here = 0
        for ch in r["chunks"]:
            if ch["sha256"] in seen_sha:
                dup_cross += 1
                continue
            seen_sha.add(ch["sha256"])
            all_chunks.append(ch)
            kept_here += 1
        digital_books.append({
            "name": r["name"], "drive_id": r["id"], "folder": r["folder"],
            "subject": r["subject"], "level": r["level"], "size_mb": r["size_mb"],
            "backend": r["backend"], "chunks": kept_here,
            "formulas": r["stats"].get("formulas_found", 0),
            "pages": r["stats"].get("pages_total", 0),
        })

    # Write intermediate chunks JSONL
    chunks_path = scratch_out / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    # Build 6 compact domain digests (~6-8 KB each) for low-token parallel Flash agents
    digest_dir = scratch_out / "domain_digests"
    digest_dir.mkdir(parents=True, exist_ok=True)
    for bname, subjects in DIGEST_BUCKETS.items():
        cand = [c for c in all_chunks if c["subject"] in subjects]
        # Prefer high-quality formula/definition chunks spread across levels
        cand.sort(key=lambda x: (len(x.get("formulas", [])) > 0, x.get("quality_score", 0.0)), reverse=True)
        chosen: List[dict] = []
        used_chars = 0
        for ch in cand:
            if used_chars > 6500:
                break
            line = f"[{ch['level'].upper()} | {ch['subject']} | {ch['citation']}] {ch['text'][:240]}"
            chosen.append(line)
            used_chars += len(line) + 1
        if not chosen:
            chosen = [f"Bucket {bname} ({', '.join(sorted(subjects))}): source PDFs were image-only scans; provide core canonical physics facts and CSIR-NET/GATE/JEST/TIFR exam rigor."]
        (digest_dir / f"{bname}.txt").write_text("\n".join(chosen), encoding="utf-8")

    # Save scan-only manifest for optional Colab T4 GPU Marker/Nougat OCR
    scan_payload = {
        "description": "Scan-only / failed PDFs from the 5 Drive folders ready for optional Colab T4 GPU OCR with marker-pdf or nougat-ocr.",
        "scan_only_count": len(scan_only),
        "download_failures_count": len(failures or []),
        "files": scan_only,
        "download_failures": failures or [],
    }
    (data_out / "scan_only_manifest.json").write_text(json.dumps(scan_payload, indent=2), encoding="utf-8")

    subj_counts = Counter(c["subject"] for c in all_chunks)
    lvl_counts = Counter(c["level"] for c in all_chunks)
    summary = {
        "digital_books_extracted": len(digital_books),
        "scan_only_or_missing": len(scan_only),
        "total_unique_chunks": len(all_chunks),
        "cross_book_duplicates_dropped": dup_cross,
        "by_subject": dict(subj_counts),
        "by_level": dict(lvl_counts),
        "digital_books": sorted(digital_books, key=lambda x: x["chunks"], reverse=True),
    }
    (scratch_out / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nEXTRACTION COMPLETE: {len(digital_books)} digital books -> {len(all_chunks):,} unique chunks | {len(scan_only)} scan-only/missing")
    return summary


def merge_final_corpus(scratch_out: Path, data_out: Path, gold_json_path: Path | None, target_qa: int = 75000, abstention_rate: float = 0.20, seed: int = 42) -> dict:
    chunks_path = scratch_out / "chunks.jsonl"
    all_chunks: List[dict] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                all_chunks.append(json.loads(ln))

    rng = random.Random(seed)
    # 1. Build clean Physics pretraining prose (balanced across subjects, capped cleanly ~24 MB)
    by_subj = defaultdict(list)
    for ch in all_chunks:
        by_subj[ch["subject"]].append(ch)
    pretrain_lines: List[str] = []
    total_bytes = 0
    max_pretrain_bytes = 24 * 1024 * 1024
    # Round-robin across subjects so no single huge textbook dominates BPE tokenizer
    for s in by_subj:
        rng.shuffle(by_subj[s])
    idx = 0
    while total_bytes < max_pretrain_bytes:
        added_any = False
        for s in sorted(by_subj.keys()):
            lst = by_subj[s]
            if idx < len(lst):
                txt = lst[idx]["text"].strip()
                if len(txt) >= 50:
                    pretrain_lines.append(txt)
                    total_bytes += len(txt) + 1
                    added_any = True
        if not added_any:
            break
        idx += 1

    # 2. Build balanced real-textbook Q&A with [Level: Student|Degree|PhD|Professor] tags
    per_subj_budget = max(2000, target_qa // max(1, len(by_subj)))
    extracted_qa: List[dict] = []
    for s, lst in sorted(by_subj.items()):
        sample_chunks = lst if len(lst) <= 4500 else rng.sample(lst, k=4500)
        qas = build_training_qa(sample_chunks, max_qa=per_subj_budget, abstention_rate=abstention_rate, seed=seed + len(s), level_tags=True)
        extracted_qa.extend(qas)

    # 3. Merge AI-distilled 4-tier gold Q&A quartets (Student / Degree / PhD / Professor)
    gold_qa_train: List[dict] = []
    gold_qa_val: List[dict] = []
    gold_facts: List[dict] = []
    if gold_json_path and gold_json_path.exists():
        gold_payload = json.loads(gold_json_path.read_text(encoding="utf-8"))
        for item in gold_payload.get("facts", []):
            txt, _ = strip_emojis_and_pii(str(item.get("text", "")))
            if txt.strip():
                gold_facts.append({"id": str(item.get("id", "phys")), "subject": str(item.get("subject", "Physics")), "text": txt.strip()[:420]})
        raw_gold_qa = []
        for row in gold_payload.get("qa", []):
            p, _ = strip_emojis_and_pii(str(row.get("prompt", "")))
            a, _ = strip_emojis_and_pii(str(row.get("answer", "")))
            if "<|facts|>" in p and "<|q|>" in p and "<|a|>" in p and len(a.strip()) >= 15:
                raw_gold_qa.append({
                    "prompt": p.strip(),
                    "answer": a.strip(),
                    "grounded": bool(row.get("grounded", True)),
                    "level": str(row.get("level", "degree")).lower(),
                    "subject": str(row.get("subject", "Physics")),
                    "source": "AI_4Tier_Synthesis",
                })
        rng.shuffle(raw_gold_qa)
        n_gv = max(1, int(len(raw_gold_qa) * 0.08))
        gold_qa_val = raw_gold_qa[:n_gv]
        # Upweight 4-tier pedagogical gold pairs 3x in train so personas are sharply learned
        gold_qa_train = raw_gold_qa[n_gv:] * 3

    # Also add gold facts into pretrain prose so BPE & Stage-1 know every core equation
    for gf in gold_facts:
        pretrain_lines.append(gf["text"])

    pretrain_path = data_out / "pretrain_physics.txt"
    pretrain_path.write_text("\n".join(pretrain_lines) + "\n", encoding="utf-8")

    # 4. Stratified Train / Val split + strict Zero-Demo filter
    demo_ban = ("bluetiger42", "cooper", "dentist appointment", "golden retriever")
    def is_clean(row: dict) -> bool:
        blob = (row["prompt"] + " " + row["answer"]).lower()
        return not any(b in blob for b in demo_ban)

    extracted_qa = [r for r in extracted_qa if is_clean(r)]
    rng.shuffle(extracted_qa)
    n_val = min(3500, max(500, int(len(extracted_qa) * 0.05)))
    val_rows = extracted_qa[:n_val] + [r for r in gold_qa_val if is_clean(r)]
    train_rows = extracted_qa[n_val:] + [r for r in gold_qa_train if is_clean(r)]
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_path = data_out / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    val_path = data_out / "val.jsonl"
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Curate ESP32-S3 HDC Physics Foundation Pack (top 600 facts across all 9 domains)
    esp32_facts: List[dict] = list(gold_facts)
    seen_ft = {re.sub(r"[^a-z0-9]+", "", x["text"].lower())[:48] for x in esp32_facts}
    # Add top formula-bearing chunks balanced across all subjects
    target_total = 600
    per_s_cap = max(25, (target_total - len(esp32_facts)) // max(1, len(by_subj)))
    for s in sorted(by_subj.keys()):
        cands = sorted(by_subj[s], key=lambda c: (len(c.get("formulas", [])) > 0, c.get("quality_score", 0.0)), reverse=True)
        added = 0
        for ch in cands:
            if added >= per_s_cap or len(esp32_facts) >= target_total:
                break
            k = re.sub(r"[^a-z0-9]+", "", ch["text"].lower())[:48]
            if k in seen_ft or len(ch["text"]) > 400:
                continue
            seen_ft.add(k)
            esp32_facts.append({"id": ch["doc_id"], "subject": s, "text": f"{ch['text']} ({ch['citation']})"})
            added += 1

    (data_out / "physics_facts_esp32.json").write_text(
        json.dumps({"schema": "esp32_physics_facts_v1", "count": len(esp32_facts), "facts": esp32_facts}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 6. Xerj/MCP-compatible cited index (top 4,000 high-quality chunks to keep file compact & fast)
    xerj_chunks = sorted(all_chunks, key=lambda c: (len(c.get("formulas", [])) > 0, c.get("quality_score", 0.0)), reverse=True)[:4000]
    (data_out / "extracted_cited_index.json").write_text(
        json.dumps({"schema": "xerj_cited_chunks_v1", "chunk_count": len(xerj_chunks), "chunks": xerj_chunks}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    manifest = {
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "gold_4tier_train_rows": len(gold_qa_train),
        "gold_4tier_val_rows": len(gold_qa_val),
        "pretrain_lines": len(pretrain_lines),
        "pretrain_mb": round(pretrain_path.stat().st_size / (1024 * 1024), 2),
        "esp32_facts_count": len(esp32_facts),
        "xerj_chunks_count": len(xerj_chunks),
        "abstention_rate_actual": round(sum(1 for r in train_rows if not r.get("grounded", True)) / max(1, len(train_rows)), 3),
        "levels": dict(Counter(r.get("level", "unknown") for r in train_rows)),
        "subjects": dict(Counter(r.get("subject", "unknown") for r in train_rows)),
        "demo_data_purged": True,
    }
    (data_out / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and build all-5-folder Physics AI training corpus.")
    parser.add_argument("--pdf_dir", type=Path, required=True)
    parser.add_argument("--probe_dir", type=Path, default=Path("."))
    parser.add_argument("--scratch_out", type=Path, required=True)
    parser.add_argument("--data_out", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--skip_download", action="store_true")
    parser.add_argument("--merge_gold", type=Path, default=None)
    parser.add_argument("--target_qa", type=int, default=75000)
    args = parser.parse_args()

    if args.merge_gold is not None:
        merge_final_corpus(args.scratch_out, args.data_out, args.merge_gold, target_qa=args.target_qa)
        return

    failures = [] if args.skip_download else download_catalog(args.pdf_dir, args.probe_dir)
    extract_all_pdfs(args.pdf_dir, args.scratch_out, args.data_out, workers=args.workers, failures=failures)


if __name__ == "__main__":
    main()
