"""Key-span matching (exact + tolerant) and WER/CER computation."""
from __future__ import annotations

import re
from typing import Sequence
import numpy as np

from .normalize import (
    collapse_digits,
    digits_only,
    norm,
    normalize_whisper_to_devanagari,
    nosp,
)

_DEV = re.compile(r"[\u0900-\u097F]")
_NOFUZZY_WORDS = [
    "नहीं", "नही", "मत", "हजार", "लाख", "करोड", "पचास", "पच्चीस", "पैंतालीस",
    "चालीस", "बारह", "तेरह", "पंद्रह", "उन्नीस", "नब्बे", "बीस", "सोमवार",
    "मंगलवार", "जनवरी", "नवंबर", "बजे", "बजकर",
]
_NOFUZZY = re.compile("|".join(re.escape(nosp(norm(w))) for w in _NOFUZZY_WORDS))


def _fuzzy_in(a: str, tn: str, thr: int) -> bool:
    """Approximate substring match for names and brands (6+ chars, never negations/numbers)."""
    if len(a) < 6 or not tn or _NOFUZZY.search(a):
        return False
    from rapidfuzz import fuzz
    return fuzz.partial_ratio(a, tn) >= thr


def key_hit(group: str, transcript: str, fuzzy: int | None = None) -> bool:
    """Check if any spelling variant in group ('alt1|alt2|...') appears in transcript."""
    dg_raw = digits_only(transcript)
    tn_raw = nosp(norm(transcript))

    trans_dev = normalize_whisper_to_devanagari(transcript)
    tn_dev = nosp(norm(trans_dev))
    dg_dev = digits_only(trans_dev)

    for alt in group.split("|"):
        a = alt.strip()
        if not a:
            continue
        digits_a = re.sub(r"\D", "", a)
        if digits_a and (digits_a in dg_raw or digits_a in dg_dev):
            return True
        if re.fullmatch(r"[0-9 ,]+", a) and digits_a in dg_raw:
            return True
        na = nosp(norm(a))
        if na in tn_raw or na in tn_dev:
            return True
        na_dev = nosp(norm(normalize_whisper_to_devanagari(a)))
        if na_dev and (na_dev in tn_raw or na_dev in tn_dev):
            return True
        if fuzzy and _DEV.search(a) and (_fuzzy_in(na, tn_raw, fuzzy) or _fuzzy_in(na, tn_dev, fuzzy)):
            return True
    return False


def entity_score(keys: list[str], transcript: str, fuzzy: int | None = None) -> tuple[int, int, list[bool]]:
    """Score key-span coverage in transcript. Returns (hits_found, total_keys, hits_boolean_list)."""
    hits = [key_hit(g, transcript, fuzzy) for g in keys]
    return sum(hits), len(hits), hits


def wer_cer(ref_text: str, hyp_text: str) -> tuple[float, float]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER) with collapsed digits."""
    import jiwer

    r = collapse_digits(norm(ref_text))
    h = collapse_digits(norm(hyp_text))
    if not r:
        return float("nan"), float("nan")
    wer = jiwer.wer(r, h if h else " ")
    cer = jiwer.cer(nosp(r), nosp(h) if h else " ")
    return float(wer), float(cer)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 5000, seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Mean difference of paired arrays (a - b) with 95% bootstrap confidence interval."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def check_clip(text: str, keys: list[str], hyp: str, fuzzy: int = 75) -> dict:
    """Score an ASR transcript (hyp) against reference text and expected key spans."""
    hyp_dev = normalize_whisper_to_devanagari(hyp)
    hits_n, total, hits = entity_score(keys or [], hyp_dev, fuzzy=fuzzy or None)
    wer, cer = wer_cer(text, hyp_dev)
    return {
        "keys_total": total,
        "keys_found": hits_n,
        "all_keys": hits_n == total,
        "hits": hits,
        "missed": [g.split("|")[0] for g, ok in zip(keys or [], hits) if not ok],
        "cer": cer,
        "wer": wer,
        "hyp": hyp,
        "hyp_normalized": hyp_dev,
    }
