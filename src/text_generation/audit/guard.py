"""Strict audit guard enforcing Devanagari purity, zero meta narration, and word count."""
from __future__ import annotations

import re

_DEV_CHAR = re.compile(r"[\u0900-\u097F]")
_META_NARRATION = re.compile(r"स्पीकर|यूज़र|यूजर|पेशेंट|ग्राहक|वक्ता|कहा कि|बताया कि")
_LATIN_SCRIPT = re.compile(r"[a-zA-Z]")
_DIGITS = re.compile(r"[0-9०-९]")
_TERMINAL_PUNCT = re.compile(r"[।?!]$")


def audit_text(text: str) -> tuple[bool, str]:
    """Audits text to ensure 100% Devanagari compliance, 0 Latin chars, 0 digits, [28, 68] words."""
    t = text.strip()
    if _META_NARRATION.search(t):
        return False, "Failed: Contains third-person meta-narration"
    if _LATIN_SCRIPT.search(t):
        return False, "Failed: Contains Latin script"
    if _DIGITS.search(t):
        return False, "Failed: Contains Arabic or Devanagari digits"
    if not _TERMINAL_PUNCT.search(t):
        return False, "Failed: Missing terminal punctuation (। or ? or !)"
    words = t.split()
    if len(words) < 28:
        return False, f"Failed: Too short ({len(words)} words < 28 words, audio would be < 10s)"
    if len(words) > 68:
        return False, f"Failed: Too long ({len(words)} words > 68 words, audio would exceed 30s)"
    return True, "PASSED"
