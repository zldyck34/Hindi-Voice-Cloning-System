"""Problem statement text validation rules."""
from __future__ import annotations

import re

SENTENCE_FINAL = ("।", "?", "!", ".", "॥")
_DIGIT = re.compile(r"[0-9०-९]")
_LATIN = re.compile(r"[A-Za-z]")


def text_issues(text: str | None) -> list[str]:
    """Check text compliance against Sarvam PS text rules.

    Rules:
    1. Must not be empty.
    2. Must end with sentence-final punctuation (।, ?, !, ., ॥).
    3. Must not contain digits (numbers must be written as spoken words).
    4. Must not contain Latin letters (English words written in Devanagari).
    """
    if not text or not str(text).strip():
        return ["empty hi_text"]

    t = str(text).strip()
    issues = []

    if not t.endswith(SENTENCE_FINAL):
        issues.append("hi_text must end with sentence-final punctuation")

    if _DIGIT.search(t):
        issues.append("hi_text contains digits; the PS wants numbers written as spoken words")

    if _LATIN.search(t):
        issues.append("hi_text contains Latin letters; the PS wants English words written in Devanagari")

    return issues
