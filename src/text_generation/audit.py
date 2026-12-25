"""Checks every generated sentence must pass, and the hash used to spot duplicates."""
from __future__ import annotations

import hashlib
import re
import unicodedata

_META_NARRATION = re.compile(r"स्पीकर|यूज़र|यूजर|पेशेंट|ग्राहक|(?:^|\s)वक्ता(?:\s|[।?!]|$)|कहा\s+कि\s+|बताया\s+कि\s+")
_LATIN_SCRIPT = re.compile(r"[a-zA-Z]")
_DIGITS = re.compile(r"[0-9०-९]")
_TERMINAL_PUNCT = re.compile(r"[।?!]$")

# Word-count bounds per tier (inclusive), at ~2.2 spoken words per second:
# standard is ~10-30s of audio, long is ~30-60s.
_TIER_BOUNDS: dict[str, tuple[int, int]] = {
    "standard": (28, 68),
    "long": (60, 130),
}


def audit_text(text: str, tier: str = "standard") -> tuple[bool, str]:
    """Return (passed, reason): Devanagari only, no digits, first person, and the right length."""
    t = text.strip()
    if _META_NARRATION.search(t):
        return False, "Failed: Contains third-person meta-narration"
    if _LATIN_SCRIPT.search(t):
        return False, "Failed: Contains Latin script"
    if _DIGITS.search(t):
        return False, "Failed: Contains Arabic or Devanagari digits"
    if not _TERMINAL_PUNCT.search(t):
        return False, "Failed: Missing terminal punctuation (। or ? or !)"
    lo, hi = _TIER_BOUNDS.get(tier, _TIER_BOUNDS["standard"])
    wc = len(t.split())
    if wc < lo:
        return False, f"Failed: Too short ({wc} words < {lo} min for tier '{tier}')"
    if wc > hi:
        return False, f"Failed: Too long ({wc} words > {hi} max for tier '{tier}')"
    return True, "PASSED"


def get_text_hash(text: str) -> str:
    """Hash only the Devanagari letters, so spacing and punctuation do not hide a duplicate."""
    norm = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\u0964\u0965\s\W_]+", "", norm)
    devanagari_only = re.sub(r"[^\u0900-\u097F]", "", cleaned)
    return hashlib.sha256(devanagari_only.encode("utf-8")).hexdigest()
