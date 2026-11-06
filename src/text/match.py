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


ORGANIZATION_ACRONYMS: dict[str, list[str]] = {
    # Education & Institutions
    "नेशनल टेस्टिंग एजेंसी": ["nta", "एनटीए", "national testing agency"],
    "विश्वविद्यालय अनुदान आयोग": ["ugc", "यूजीसी"],
    "केंद्रीय माध्यमिक शिक्षा बोर्ड": ["cbse", "सीबीएसई"],
    "भारतीय प्रौद्योगिकी संस्थान": ["iit", "आईआईटी"],
    "इग्नू": ["ignou", "इन्दिरा गांधी राष्ट्रीय मुक्त विश्वविद्यालय"],
    # Government & Public Services
    "रेजिडेंट वेलफेयर एसोसिएशन": ["rwa", "आरडब्ल्यूए"],
    "कर्मचारी भविष्य निधि संगठन": ["epfo", "ईपीएफओ", "पीएफ", "pf"],
    "भारतीय विशिष्ट पहचान प्राधिकरण": ["uidai", "आधार", "aadhaar"],
    "भारतीय मौसम विज्ञान विभाग": ["imd", "मौसम विभाग"],
    "कर्मचारी राज्य बीमा निगम": ["esic", "ईएसआईसी"],
    "राष्ट्रीय राजमार्ग प्राधिकरण": ["nhai", "एनएचएआई"],
    "दिल्ली विकास प्राधिकरण": ["dda", "डीडीए"],
    "प्रेस सूचना ब्यूरो": ["pib", "पीआईबी"],
    "प्रथम सूचना रिपोर्ट": ["fir", "एफआईआर"],
    # Banking & Financial
    "स्टेट बैंक ऑफ़ इंडिया": ["sbi", "एसबीआई"],
    "पंजाब नेशनल बैंक": ["pnb", "पीएनबी"],
    "एचडीएफसी बैंक": ["hdfc", "एचडीएफसी"],
    "आईसीआईसीआई बैंक": ["icici", "आईसीआईसीआई"],
    "बैंक ऑफ़ बड़ौदा": ["bob", "बीओबी"],
    "कोटक महिंद्रा बैंक": ["kotak", "कोटक"],
    "एक्सिस बैंक": ["axis", "एक्सिस"],
    "केनरा बैंक": ["canara", "केनरा"],
    "नेशनल पेमेंट्स कॉर्पोरेशन ऑफ़ इंडिया": ["npci", "एनपीसीआई"],
    "रिज़र्व बैंक ऑफ़ इंडिया": ["rbi", "आरबीआई"],
    "पेटीएम पेमेंट्स बैंक": ["paytm", "पेटीएम"],
    "फोनपे": ["phonepe", "phone pe"],
    "गूगल पे": ["google pay", "gpay", "जीपे"],
    "भारतपे": ["bharatpe", "bharat pe"],
    "मुथूट फाइनेंस": ["muthoot", "मुथूट"],
    "बजाज फिनसर्व": ["bajaj finserv", "बजाज"],
    # Healthcare
    "अखिल भारतीय आयुर्विज्ञान संस्थान": ["aiims", "एम्स"],
    "अपोलो हॉस्पिटल्स": ["apollo", "अपोलो"],
    "फोर्टिस हेल्थकेयर": ["fortis", "फोर्टिस"],
    "मेदांता द मेडिसिटी": ["medanta", "मेदांता"],
    "मैक्स सुपर स्पेशलिटी": ["max", "मैक्स"],
    "नेशनल हेल्थ अथॉरिटी": ["nha", "एनएचए", "आयुष्मान भारत"],
    # Travel & Telecom
    "भारत संचार निगम लिमिटेड": ["bsnl", "बीएसएनएल"],
    "रिलायंस जियो": ["jio", "जियो"],
    "भारती एयरटेल": ["airtel", "एयरटेल"],
    "वोडाफोन आइडिया": ["vi", "वीआई", "vodafone"],
    "टाटा कंसल्टेंसी सर्विसेज": ["tcs", "टीसीएस"],
    "दिल्ली मेट्रो रेल कॉर्पोरेशन": ["dmrc", "डीएमआरसी"],
    "आईआरसीटीसी": ["irctc"],
    "इंडिगो एयरलाइंस": ["indigo", "इंडिगो"],
    "स्पाइसजेट": ["spicejet"],
    "ओला कैब्स": ["ola", "ओला"],
    "उबर इंडिया": ["uber", "उबर"],
    "इंद्रप्रस्थ गैस लिमिटेड": ["igl", "आईजीएल"],
    "टाटा वनएमजी": ["1mg", "tata 1mg", "वनएमजी"],
    # Sports & Legal
    "भारतीय क्रिकेट कंट्रोल बोर्ड": ["bcci", "बीसीसीआई"],
    "इंडियन प्रीमियर लीग": ["ipl", "आईपीएल"],
    "सुप्रीम कोर्ट ऑफ़ इंडिया": ["supreme court", "सुप्रीम कोर्ट"],
    "दिल्ली हाईकोर्ट": ["high court", "हाईकोर्ट"],
}

NUMBER_VARIANTS: dict[str, list[str]] = {
    "डेढ़ लाख": ["1.5 लाख", "1.5 lakh", "एक लाख पचास हज़ार", "एक दशमलव पाँच लाख"],
    "ढाई लाख": ["2.5 लाख", "2.5 lakh", "दो लाख पचास हज़ार", "दो दशमलव पाँच लाख"],
    "सवा लाख": ["1.25 लाख", "एक लाख पच्चीस हज़ार"],
    "पौने दो लाख": ["1.75 लाख", "एक लाख पचहत्तर हज़ार"],
    "पौने तीन लाख": ["2.75 लाख", "दो लाख पचहत्तर हज़ार"],
    "साढ़े तीन लाख": ["3.5 लाख", "तीन लाख पचास हज़ार"],
    "साढ़े चार लाख": ["4.5 लाख", "चार लाख पचास हज़ार"],
    "डेढ़ करोड़": ["1.5 करोड़", "एक करोड़ पचास लाख"],
    "ढाई करोड़": ["2.5 करोड़", "दो करोड़ पचास लाख"],
    "डेढ़ हज़ार": ["1500", "एक हज़ार पाँच सौ"],
    "ढाई हज़ार": ["2500", "दो हज़ार पाँच सौ"],
}


def key_hit(group: str, transcript: str, fuzzy: int | None = None) -> bool:
    """Check if any spelling variant in group ('alt1|alt2|...') appears in transcript.
    Automatically expands known Indian organization names into their common acronyms,
    extracts parenthetical names (e.g. '(आईआईटी)'), and resolves spoken number variants.
    """
    dg_raw = digits_only(transcript)
    tn_raw = nosp(norm(transcript))

    trans_comp = normalize_whisper_to_devanagari(transcript, mode="compound")
    tn_comp = nosp(norm(trans_comp))
    dg_comp = digits_only(trans_comp)

    trans_dig = normalize_whisper_to_devanagari(transcript, mode="digits")
    tn_dig = nosp(norm(trans_dig))
    dg_dig = digits_only(trans_dig)

    # Collect all explicit alternatives and their automatic expansions
    variants = []
    for raw_alt in group.split("|"):
        alt_clean = raw_alt.strip()
        if not alt_clean:
            continue
        variants.append(alt_clean)

        # 1. Base name without parenthetical annotations
        base_clean = re.sub(r"\(.*?\)", "", alt_clean).strip()
        if base_clean and base_clean != alt_clean:
            variants.append(base_clean)

        # 2. Extract acronyms/names inside parentheses e.g. '(एम्स)' -> 'एम्स'
        for ins in re.findall(r"\((.*?)\)", alt_clean):
            if ins.strip():
                variants.append(ins.strip())

        # 3. Automatic acronyms & aliases for institutions
        for k in (alt_clean, base_clean):
            if k in ORGANIZATION_ACRONYMS:
                variants.extend(ORGANIZATION_ACRONYMS[k])

        # 4. Spoken number & fractional variants
        for num_k, num_vars in NUMBER_VARIANTS.items():
            if num_k in alt_clean or num_k in base_clean:
                variants.extend(num_vars)

    all_tns = (tn_raw, tn_comp, tn_dig)
    all_dgs = (dg_raw, dg_comp, dg_dig)

    for a in variants:
        digits_a = digits_only(a)
        is_code = re.search(r"लाख|करोड़|करोड|हज़ार|हजार|सौ|रुपये", a) is None and len(digits_a) >= 3
        if is_code and any(digits_a in dg for dg in all_dgs):
            return True
        raw_digits = re.sub(r"\D", "", a)
        if raw_digits and any(raw_digits in dg for dg in all_dgs):
            return True
        if re.fullmatch(r"[0-9 ,]+", a) and raw_digits in dg_raw:
            return True
        na = nosp(norm(a))
        if any(na in tn for tn in all_tns):
            return True
        na_comp = nosp(norm(normalize_whisper_to_devanagari(a, mode="compound")))
        if na_comp and any(na_comp in tn for tn in all_tns):
            return True
        na_dig = nosp(norm(normalize_whisper_to_devanagari(a, mode="digits")))
        if na_dig and any(na_dig in tn for tn in all_tns):
            return True
        if fuzzy and _DEV.search(a) and any(_fuzzy_in(na, tn, fuzzy) for tn in all_tns):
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
    """Score an ASR transcript (hyp) against reference text and expected key spans.
    
    Evaluates both compound Hindi numeral forms (e.g. 25000 -> पच्चीस हज़ार) and
    digit-by-digit forms (e.g. 9876543210 -> नौ आठ सात...) to prevent false rejections.
    """
    # 1. Compound numeral normalization (for cardinal amounts, counts, years)
    hyp_compound = normalize_whisper_to_devanagari(hyp, mode="compound")
    hits_n1, total1, hits1 = entity_score(keys or [], hyp_compound, fuzzy=fuzzy or None)
    wer1, cer1 = wer_cer(text, hyp_compound)

    # 2. Digit-by-digit normalization (for phone numbers, PINs, OTPs, codes)
    hyp_digits = normalize_whisper_to_devanagari(hyp, mode="digits")
    hits_n2, total2, hits2 = entity_score(keys or [], hyp_digits, fuzzy=fuzzy or None)
    wer2, cer2 = wer_cer(text, hyp_digits)

    # Select best match: prioritize complete key hits, then lower CER
    score1 = (hits_n1, -cer1 if not np.isnan(cer1) else -999.0)
    score2 = (hits_n2, -cer2 if not np.isnan(cer2) else -999.0)

    if score1 >= score2:
        best_hyp = hyp_compound
        hits_n, total, hits = hits_n1, total1, hits1
        wer, cer = wer1, cer1
    else:
        best_hyp = hyp_digits
        hits_n, total, hits = hits_n2, total2, hits2
        wer, cer = wer2, cer2

    return {
        "keys_total": total,
        "keys_found": hits_n,
        "all_keys": hits_n == total,
        "hits": hits,
        "missed": [g.split("|")[0] for g, ok in zip(keys or [], hits) if not ok],
        "cer": cer,
        "wer": wer,
        "hyp": hyp,
        "hyp_normalized": best_hyp,
    }
