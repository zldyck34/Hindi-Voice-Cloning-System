"""Text processing, normalization, matching, and text-generation providers for Hindi S2ST."""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, runtime_checkable

import numpy as np

# ---------------------------------------------------------------------------
# Problem Statement Text Rules
# ---------------------------------------------------------------------------

SENTENCE_FINAL = ("।", "?", "!", ".", "॥")
_DIGIT = re.compile(r"[0-9०-९]")
_LATIN = re.compile(r"[A-Za-z]")


def text_issues(text: str | None) -> list[str]:
    """Check text compliance against Sarvam PS text rules:
    1. Must not be empty.
    2. Must end with sentence-final punctuation (।, ?, !, ., ॥).
    3. Must not contain digits (numbers written as spoken words).
    4. Must not contain Latin letters (English words in Devanagari).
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


# ---------------------------------------------------------------------------
# Devanagari & Hindi Normalization
# ---------------------------------------------------------------------------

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
    text = re.sub(r"[ङञणनम]्(?=[क-ह])", "ं", text)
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


# ---------------------------------------------------------------------------
# Key-Span Matching, WER & CER
# ---------------------------------------------------------------------------

_DEV = re.compile(r"[\u0900-\u097F]")
_NOFUZZY_WORDS = [
    "नहीं", "नही", "मत", "हजार", "लाख", "करोड", "पचास", "पच्चीस", "पैंतालीस", "चालीस",
    "बारह", "तेरह", "पंद्रह", "उन्नीस", "नब्बे", "बीस", "सोमवार", "मंगलवार", "जनवरी",
    "नवंबर", "बजे", "बजकर",
]
_NOFUZZY = re.compile("|".join(re.escape(nosp(norm(w))) for w in _NOFUZZY_WORDS))


def _fuzzy_in(a: str, tn: str, thr: int) -> bool:
    if len(a) < 6 or not tn or _NOFUZZY.search(a):
        return False
    from rapidfuzz import fuzz
    return fuzz.partial_ratio(a, tn) >= thr


def key_hit(group: str, transcript: str, fuzzy: int | None = None) -> bool:
    """Check if any alternate in group ('alt1|alt2|...') is present in transcript."""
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
    """Compute Word Error Rate and Character Error Rate."""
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
    """Score one ASR transcript (hyp) against reference text and expected keys."""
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


# ---------------------------------------------------------------------------
# TTS Text Preparation (Prosody & Digit Spacing)
# ---------------------------------------------------------------------------

_DIGIT_WORDS = {"शून्य", "ज़ीरो", "जीरो", "एक", "दो", "तीन", "चार", "पाँच", "पांच", "छह", "छः", "छे", "सात", "आठ", "नौ"}


def chunk_digit_words(text: str, chunk_size: int = 3) -> str:
    """Group consecutive spoken digit words into spaced clusters separated by commas."""
    words = text.split()
    out = []
    run = []

    def flush_run():
        nonlocal run
        if not run:
            return
        chunks = []
        for i in range(0, len(run), chunk_size):
            chunks.append(" ".join(run[i : i + chunk_size]))
        out.append(", ".join(chunks))
        run = []

    for w in words:
        clean_w = re.sub(r"[।,?!]", "", w)
        if clean_w in _DIGIT_WORDS:
            run.append(w)
        else:
            flush_run()
            out.append(w)

    flush_run()
    res = " ".join(out)
    res = re.sub(r",\s*([।?!])", r"\1", res)
    return re.sub(r"\s+", " ", res).strip()


def prepare_for_tts(text: str, chunk_digits: bool = False, digit_chunk_size: int = 3) -> str:
    """Prepare text right before passing to TTS model."""
    if not text:
        return ""
    t = text.strip()
    if chunk_digits:
        t = chunk_digit_words(t, chunk_size=digit_chunk_size)
    return t


# ---------------------------------------------------------------------------
# Text Generation Protocol & Providers (Open Slot)
# ---------------------------------------------------------------------------

@dataclass
class Sentence:
    """Standardized sentence unit."""
    id: str
    text: str
    keys: list[str]
    category: str
    corpus: str
    raw: dict | None = None


@runtime_checkable
class TextGenerator(Protocol):
    """Protocol for pluggable text generation providers."""

    def generate(
        self,
        n: int,
        seed: int = 0,
        categories: list[str] | None = None,
    ) -> Iterator[Sentence]:
        ...


_REGISTRY: dict[str, Callable[..., TextGenerator]] = {}


def register_provider(name: str):
    """Decorator to register a text generator provider."""
    def decorator(cls_or_fn):
        _REGISTRY[name] = cls_or_fn
        return cls_or_fn
    return decorator


def get_provider(name: str, **kwargs) -> TextGenerator:
    """Instantiate a registered text generator provider by name."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown text generator provider '{name}'. Available: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[name](**kwargs)


def list_providers() -> list[str]:
    """Return names of all registered text generator providers."""
    return sorted(_REGISTRY.keys())


@register_provider("file")
class FileTextGenerator:
    """Reads pre-generated sentences from a JSONL, CSV, or TXT file."""

    def __init__(self, file_path: str | Path, corpus_name: str = "file-source"):
        self.file_path = Path(file_path)
        self.corpus_name = corpus_name
        if not self.file_path.exists():
            raise FileNotFoundError(f"Sentences file not found: {self.file_path}")

    def generate(
        self,
        n: int,
        seed: int = 0,
        categories: list[str] | None = None,
    ) -> Iterator[Sentence]:
        items: list[Sentence] = []
        suffix = self.file_path.suffix.lower()

        if suffix == ".jsonl":
            with open(self.file_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    items.append(
                        Sentence(
                            id=str(d.get("id", f"s_{idx+1}")),
                            text=d.get("text", d.get("hi_text", "")),
                            keys=d.get("keys", []),
                            category=d.get("category", "general"),
                            corpus=d.get("corpus", self.corpus_name),
                            raw=d,
                        )
                    )
        elif suffix == ".csv":
            with open(self.file_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    keys = [k.strip() for k in row.get("keys", "").split(";") if k.strip()]
                    items.append(
                        Sentence(
                            id=str(row.get("id", f"s_{idx+1}")),
                            text=row.get("text", row.get("hi_text", "")),
                            keys=keys,
                            category=row.get("category", "general"),
                            corpus=row.get("corpus", self.corpus_name),
                            raw=row,
                        )
                    )
        else:
            with open(self.file_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    t = line.strip()
                    if t:
                        items.append(
                            Sentence(
                                id=f"s_{idx+1}",
                                text=t,
                                keys=[],
                                category="plain",
                                corpus=self.corpus_name,
                            )
                        )

        if categories:
            cat_set = set(categories)
            items = [item for item in items if item.category in cat_set]

        rng = np.random.default_rng(seed)
        if len(items) > n:
            chosen_indices = rng.choice(len(items), size=n, replace=False)
            for idx in chosen_indices:
                yield items[idx]
        else:
            for item in items[:n]:
                yield item


@register_provider("stub")
class StubTextGenerator:
    """Deterministic generator for testing and smoke verification across all 12 PS categories."""

    _TEMPLATES = [
        ("orgs", "भारतीय स्टेट बैंक ने ग्राहकों के लिए नई योजना शुरू की है।", ["भारतीय स्टेट बैंक"]),
        ("places", "हम अगले महीने जयपुर और उदयपुर घूमने की योजना बना रहे हैं।", ["जयपुर", "उदयपुर"]),
        ("amounts", "उन्होंने परियोजना के लिए पचास लाख रुपये स्वीकृत किए हैं।", ["पचास लाख रुपये"]),
        ("digits", "आपका वन टाइम पासवर्ड नौ आठ सात छह है कृपया साझा न करें।", ["नौ आठ सात छह"]),
        ("dates", "बैठक पंद्रह अगस्त को दोपहर दो बजे आयोजित की जाएगी।", ["पंद्रह अगस्त", "दो बजे"]),
        ("products", "नया स्मार्ट फोन सुपर एमोलेड डिस्प्ले के साथ आता है।", ["स्मार्ट फोन", "डिस्प्ले"]),
        ("names", "डॉक्टर रमेश शर्मा ने इस अनुसंधान पत्र का विमोचन किया।", ["रमेश शर्मा"]),
        ("negations", "यह दवाई बिना डॉक्टर की सलाह के बिल्कुल नहीं लेनी चाहिए।", ["नहीं"]),
        ("conditions", "अगर बारिश होगी तो हम बाहर नहीं जाएंगे।", ["अगर", "नहीं"]),
        ("corrections", "मुझे चाय नहीं बल्कि गर्म कॉफी चाहिए थी।", ["नहीं", "कॉफी"]),
        ("codemixed", "ऑनलाइन शॉपिंग पोर्टल पर भारी डिस्काउंट मिल रहा है।", ["ऑनलाइन शॉपिंग", "डिस्काउंट"]),
        ("multientity", "सुनील ने मुंबई में पच्चीस लाख का फ्लैट बुक कराया।", ["सुनील", "मुंबई", "पच्चीस लाख"]),
    ]

    def __init__(self, corpus_name: str = "stub-generator"):
        self.corpus_name = corpus_name

    def generate(
        self,
        n: int,
        seed: int = 0,
        categories: list[str] | None = None,
    ) -> Iterator[Sentence]:
        pool = self._TEMPLATES
        if categories:
            cat_set = set(categories)
            pool = [t for t in pool if t[0] in cat_set]
            if not pool:
                pool = self._TEMPLATES

        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(pool), size=n)

        for i, idx in enumerate(indices):
            cat, text, keys = pool[idx]
            yield Sentence(
                id=f"stub_{seed}_{i+1:04d}",
                text=text,
                keys=list(keys),
                category=cat,
                corpus=self.corpus_name,
            )
