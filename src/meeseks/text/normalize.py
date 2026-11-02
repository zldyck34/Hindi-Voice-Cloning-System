"""Text normalisation and digit transliteration for Hindi speech evaluation."""
from __future__ import annotations

import re
import unicodedata

_DEV_DIG = str.maketrans("०१२३४५६७८९", "0123456789")
_MAPS = [
    ("\u093c", ""),   # nukta
    ("\u200d", ""),   # zero-width joiner
    ("\u200c", ""),   # zero-width non-joiner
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

# Known spelling variations observed in Whisper ASR Hindi output
_TOKEN_FIX = {
    "लाक": "लाख",
    "बारा": "बारह",
    "तेरा": "तेरह",
}

_PUNCT = re.compile(r"[।॥,.?!;:'\"“”‘’()\[\]{}\-–—/\\|…&@#%*+=_~`<>]")


def norm(t: str | None) -> str:
    """Lower-case, strip nukta/ZW chars, unify vowels/nasals, drop punctuation."""
    if t is None:
        return ""
    text = unicodedata.normalize("NFC", str(t)).lower().translate(_DEV_DIG)
    for a, b in _MAPS:
        text = text.replace(a, b)
    text = re.sub(r"[ङञणनम]्(?=[क-ह])", "ं", text)      # न्द / म्ब  ->  ंद / ंब
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(_TOKEN_FIX.get(w, w) for w in text.split())


def nosp(t: str | None) -> str:
    """Remove all whitespace characters from text."""
    return re.sub(r"\s+", "", str(t or ""))


_DIGW_RAW = {
    "शून्य": "0", "ज़ीरो": "0", "जीरो": "0", "zero": "0",
    "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पाँच": "5", "पांच": "5", "छह": "6", "छः": "6", "छे": "6",
    "सात": "7", "आठ": "8", "नौ": "9",
}

DIGW = {norm(k): v for k, v in _DIGW_RAW.items()}


def digits_only(t: str | None) -> str:
    """Extract all digits in reading order, turning spoken digit words into numerals."""
    out = []
    for tok in norm(t).split():
        if tok in DIGW:
            out.append(DIGW[tok])
        else:
            out.append(re.sub(r"\D", "", tok))
    return "".join(out)


def collapse_digits(nt: str | None) -> str:
    """Merge runs of digit words and digit tokens so 'नौ आठ सात' == '987'."""
    out, buf = [], ""
    for tok in norm(nt).split():
        if tok in DIGW:
            buf += DIGW[tok]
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
