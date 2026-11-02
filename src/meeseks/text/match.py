"""Key-span matching (exact and tolerant), WER/CER, and clip checking."""
from __future__ import annotations

import re
import numpy as np

from .normalize import collapse_digits, digits_only, norm, nosp

_DEV = re.compile(r"[\u0900-\u097F]")

_NOFUZZY_WORDS = [
    "नहीं", "नही", "मत", "हजार", "लाख", "करोड", "पचास", "पच्चीस", "पैंतालीस", "चालीस",
    "बारह", "तेरह", "पंद्रह", "उन्नीस", "नब्बे", "बीस", "सोमवार", "मंगलवार", "जनवरी",
    "नवंबर", "बजे", "बजकर",
]
_NOFUZZY = re.compile("|".join(re.escape(nosp(norm(w))) for w in _NOFUZZY_WORDS))


def _fuzzy_in(a: str, tn: str, thr: int) -> bool:
    """Approximate substring match for names and brands only: 6+ characters, and never for negations or numbers."""
    if len(a) < 6 or not tn or _NOFUZZY.search(a):
        return False
    from rapidfuzz import fuzz
    return fuzz.partial_ratio(a, tn) >= thr


def key_hit(group: str, transcript: str, fuzzy: int | None = None) -> bool:
    """Check if any alternate in group ('alt1|alt2|...') is present in the transcript.

    fuzzy=None: exact match after normalisation.
    fuzzy=75: Devanagari keys (names/brands only) may differ by small spelling variations.
    """
    tn = nosp(norm(transcript))
    dg = digits_only(transcript)
    for alt in group.split("|"):
        a = alt.strip()
        if not a:
            continue
        if re.fullmatch(r"[0-9 ,]+", a) and re.sub(r"\D", "", a) in dg:
            return True
        na = nosp(norm(a))
        if na in tn:
            return True
        if fuzzy and _DEV.search(a) and _fuzzy_in(na, tn, fuzzy):
            return True
    return False


def entity_score(keys: list[str], transcript: str, fuzzy: int | None = None) -> tuple[int, int, list[bool]]:
    """Compute entity accuracy across a list of key span groups."""
    hits = [key_hit(g, transcript, fuzzy) for g in keys]
    return sum(hits), len(hits), hits


def wer_cer(ref_text: str, hyp_text: str) -> tuple[float, float]:
    """Compute Word Error Rate and Character Error Rate using jiwer."""
    import jiwer

    r = collapse_digits(norm(ref_text))
    h = collapse_digits(norm(hyp_text))
    if not r:
        return float("nan"), float("nan")

    wer = jiwer.wer(r, h if h else " ")
    cer = jiwer.cer(nosp(r), nosp(h) if h else " ")
    return float(wer), float(cer)


def paired_bootstrap(a, b, n: int = 5000, seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Calculate mean of paired differences (a - b) with 95% bootstrap confidence interval."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def check_clip(text: str, keys: list[str] | None, hyp: str, fuzzy: int = 75) -> dict:
    """Score one ASR transcript (hyp) against reference text and expected key entities."""
    hits_n, total, hits = entity_score(keys or [], hyp, fuzzy=fuzzy or None)
    wer, cer = wer_cer(text, hyp)
    return {
        "keys_total": total,
        "keys_found": hits_n,
        "all_keys": hits_n == total,
        "hits": hits,
        "missed": [g.split("|")[0] for g, ok in zip(keys or [], hits) if not ok],
        "cer": cer,
        "wer": wer,
        "hyp": hyp,
    }
