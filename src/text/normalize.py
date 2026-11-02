"""Spelling normalisation and spoken-digit handling."""
from __future__ import annotations

import re
import unicodedata

_DEV_DIG = str.maketrans("०१२३४५६७८९", "0123456789")
_MAPS = [
    ("\u093c", ""),  # nukta
    ("\u200d", ""),  # zero-width joiner
    ("\u200c", ""),  # zero-width non-joiner
    ("ँ", "ं"),
    ("ी", "ि"),
    ("ू", "ु"),
    ("ॉ", "ो"),
    ("ऑ", "ओ"),
    ("ई", "इ"),
    ("ऊ", "उ"),
    ("ौ", "ो"),
    ("औ", "ओ"),
    ("ण", "न"),
]
_TOKEN_FIX = {"लाक": "लाख", "बारा": "बारह", "तेरा": "तेरह"}
_PUNCT = re.compile(r"[।॥,.?!;:'\"“”‘’()\[\]{}\-–—/\\|…&@#%*+=_~`<>]")


def norm(t: str) -> str:
    """Lower-case, strip nukta/ZW chars, unify vowel/nasal spellings, drop punctuation."""
    t = unicodedata.normalize("NFC", str(t)).lower().translate(_DEV_DIG)
    for a, b in _MAPS:
        t = t.replace(a, b)
    t = re.sub(r"[ङञणनम]्(?=[क-ह])", "ं", t)
    t = _PUNCT.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return " ".join(_TOKEN_FIX.get(w, w) for w in t.split())


def nosp(t: str) -> str:
    """Strip all whitespace."""
    return re.sub(r"\s+", "", t)


_DIGW_RAW = {
    "शून्य": "0", "ज़ीरो": "0", "जीरो": "0", "zero": "0",
    "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पाँच": "5", "पांच": "5", "छह": "6", "छः": "6", "छे": "6",
    "सात": "7", "आठ": "8", "नौ": "9",
}
DIGW = {norm(k): v for k, v in _DIGW_RAW.items()}


def digits_only(t: str) -> str:
    """All digits in reading order, turning spoken digit words into numeric digits."""
    out = []
    for tok in norm(t).split():
        if tok in DIGW:
            out.append(DIGW[tok])
        else:
            out.append(re.sub(r"\D", "", tok))
    return "".join(out)


def collapse_digits(nt: str) -> str:
    """Merge runs of digit words / digit tokens so 'नौ आठ सात' == '987'."""
    out: list[str] = []
    buf = ""
    for tok in nt.split():
        tok_norm = norm(tok)
        if tok_norm in DIGW:
            buf += DIGW[tok_norm]
        elif tok.isdigit():
            buf += tok
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(tok)
    if buf:
        out.append(buf)
    return " ".join(out)


def chunk_digit_words(text: str, chunk_size: int = 5) -> str:
    """Insert a pause comma after every chunk_size spoken digits to improve TTS prosody."""
    if chunk_size <= 0:
        return text
    tokens = text.split()
    out = []
    digit_streak = 0
    for i, tok in enumerate(tokens):
        is_digit_word = norm(tok) in DIGW
        out.append(tok)
        if is_digit_word:
            digit_streak += 1
            if digit_streak == chunk_size and i < len(tokens) - 1:
                if norm(tokens[i + 1]) in DIGW:
                    if not out[-1].endswith(","):
                        out[-1] = out[-1] + ","
                    digit_streak = 0
        else:
            digit_streak = 0
    return " ".join(out)
