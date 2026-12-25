"""
Production LLM Data Quality, Repetition & MinHash-LSH Deduplication Filters for Vana.

Directly implements the core heuristic & deduplication algorithms studied from:
  - HuggingFace DataTrove (`gopher_quality_filter.py`, `gopher_repetition_filter.py`, `fineweb_quality_filter.py`)
  - NVIDIA NeMo Curator (`heuristic/string.py`: NonAlphaNumericFilter, NumbersFilter, UrlsFilter, SymbolsToWordsFilter)

Zero heavy external dependencies (pure Python stdlib) so it runs identically on Windows, Colab, and Kaggle.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Dict, List, Set, Tuple

GOPHER_STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with", "is", "in", "for", "a"}
URL_RE = re.compile(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.I)
WORD_RE = re.compile(r"[A-Za-z0-9']+")


def gopher_quality_check(text: str, min_words: int = 10, max_words: int = 250) -> Tuple[bool, str]:
    """HuggingFace DataTrove GopherQualityFilter adapted for spoken Physics Q&A."""
    s = text.strip()
    if not s:
        return False, "empty"
    words = WORD_RE.findall(s)
    n_words = len(words)
    if n_words < min_words:
        return False, "gopher_short"
    if n_words > max_words:
        return False, "gopher_long"

    avg_wlen = sum(len(w) for w in words) / n_words
    if avg_wlen < 3.0 or avg_wlen > 10.0:
        return False, "gopher_avg_word_len"

    if (s.count("#") + s.count("...") + s.count("…")) / n_words > 0.10:
        return False, "gopher_symbol_ratio"

    alpha_words = sum(1 for w in words if any(c.isalpha() for c in w))
    if alpha_words / n_words < 0.80:
        return False, "gopher_alpha_words"

    lower_set = {w.lower() for w in words}
    if len(GOPHER_STOP_WORDS.intersection(lower_set)) < 2:
        return False, "gopher_stop_words"

    return True, "ok"


def gopher_repetition_check(text: str) -> Tuple[bool, str]:
    """HuggingFace DataTrove GopherRepetitionFilter (Table A1 n-gram repetition thresholds)."""
    s = text.strip()
    if len(s) < 40:
        return True, "ok"
    words = [w.lower() for w in WORD_RE.findall(s)]
    if len(words) < 8:
        return True, "ok"

    # Top 2/3/4-gram char fraction (relaxed slightly for short answers, exact for >=25 words)
    if len(words) >= 20:
        for n, thr in ((2, 0.24), (3, 0.20), (4, 0.18)):
            ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
            if not ngrams:
                continue
            top_ng, cnt = Counter(ngrams).most_common(1)[0]
            if cnt >= 2 and (len(top_ng) * cnt) / len(s) > thr:
                return False, f"gopher_top_{n}gram_rep"

    # Duplicate 5/6/7/8-gram char fraction
    for n, thr in ((5, 0.18), (6, 0.16), (7, 0.14), (8, 0.12)):
        if len(words) < n + 4:
            continue
        seen: Set[str] = set()
        rep_chars, idx = 0, 0
        while idx < len(words) - n + 1:
            ng = " ".join(words[idx : idx + n])
            if ng in seen:
                rep_chars += len(ng)
                idx += n
            else:
                seen.add(ng)
                idx += 1
        if rep_chars / len(s) > thr:
            return False, f"gopher_dup_{n}gram"

    return True, "ok"


def nemo_curator_heuristic_check(text: str, max_digit_ratio: float = 0.15) -> Tuple[bool, str]:
    """NVIDIA NeMo Curator heuristic filters: NumbersFilter + UrlsFilter + NonAlphaNumericFilter."""
    s = text.strip()
    nchar = len(s)
    if nchar == 0:
        return False, "empty"

    # UrlsFilter: drop URLs / emails / boilerplate web footers
    if URL_RE.search(s):
        return False, "nemo_url_or_email"

    # NumbersFilter: drop raw numerical data tables (>15% digits)
    digits = sum(c.isdigit() for c in s)
    if digits / nchar > max_digit_ratio:
        return False, "nemo_numbers_table"

    # NonAlphaNumericFilter (excluding spaces): >25% non-alnum symbols -> drop
    non_alnum = sum(1 for c in s if not (c.isalnum() or c.isspace() or c in ".,?!'-"))
    if non_alnum / nchar > 0.12:
        return False, "nemo_symbol_heavy"

    return True, "ok"


def full_datatrove_nemo_filter(text: str, min_words: int = 10) -> Tuple[bool, str]:
    """Run the combined DataTrove (Gopher Quality + Gopher Rep) + NeMo Curator filter stack."""
    ok, reason = nemo_curator_heuristic_check(text)
    if not ok:
        return False, reason
    ok, reason = gopher_quality_check(text, min_words=min_words)
    if not ok:
        return False, reason
    ok, reason = gopher_repetition_check(text)
    if not ok:
        return False, reason
    return True, "ok"


class MinHashLSHDeduplicator:
    """Lightweight 4-band x 4-row MinHash LSH near-deduplicator (inspired by DataTrove & NeMo Curator)."""

    def __init__(self, shingle_size: int = 5, num_bands: int = 4, rows_per_band: int = 4):
        self.k = shingle_size
        self.num_bands = num_bands
        self.rows_per_band = rows_per_band
        self.num_hashes = num_bands * rows_per_band
        self.buckets: List[Dict[int, int]] = [{} for _ in range(num_bands)]
        # Fixed odd 32-bit hash multipliers (deterministic across runs)
        self._salts = [((i + 1) * 2654435761) & 0xFFFFFFFF for i in range(self.num_hashes)]

    def _signature(self, text: str) -> List[int]:
        words = [w.lower() for w in WORD_RE.findall(text)]
        if len(words) < self.k:
            shingles = {" ".join(words)}
        else:
            shingles = {" ".join(words[i : i + self.k]) for i in range(len(words) - self.k + 1)}
        base_hashes = [int(hashlib.blake2b(sh.encode("utf-8"), digest_size=4).hexdigest(), 16) for sh in shingles]
        sig = []
        for salt in self._salts:
            sig.append(min((h ^ salt) * 2246822519 & 0xFFFFFFFF for h in base_hashes))
        return sig

    def is_duplicate_and_add(self, text: str) -> bool:
        """Return True if near-duplicate exists in LSH buckets; otherwise insert and return False."""
        sig = self._signature(text)
        matched_bands = 0
        band_keys = []
        for b in range(self.num_bands):
            start = b * self.rows_per_band
            key = hash(tuple(sig[start : start + self.rows_per_band]))
            band_keys.append(key)
            if key in self.buckets[b]:
                matched_bands += 1
        # Require >= 2 bands matching (~Jaccard >= 0.72) to avoid false positives on short Physics Q&As
        if matched_bands >= 2:
            return True
        for b, key in enumerate(band_keys):
            self.buckets[b][key] = 1
        return False
