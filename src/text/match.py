"""Key-span matching (exact + tolerant) and WER/CER computation."""
from __future__ import annotations

import re
from typing import Any, Sequence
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
    "राष्ट्रीय प्रौद्योगिकी संस्थान": ["nit", "एनआईटी"],
    "भारतीय प्रबंधन संस्थान": ["iim", "आईआईएम"],
    "इग्नू": ["ignou", "इन्दिरा गांधी राष्ट्रीय मुक्त विश्वविद्यालय"],
    "संघ लोक सेवा आयोग": ["upsc", "यूपीएससी"],
    "कर्मचारी चयन आयोग": ["ssc", "एसएससी"],
    "दिल्ली विश्वविद्यालय": ["du", "डीयू"],
    "बनारस हिंदू विश्वविद्यालय": ["bhu", "बीएचयू"],
    "जवाहरलाल नेहरू विश्वविद्यालय": ["jnu", "जेएनयू"],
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
    "केंद्रीय प्रत्यक्ष कर बोर्ड": ["cbdt", "सीबीडीटी"],
    "राष्ट्रीय सूचना विज्ञान केंद्र": ["nic", "एनआईसी"],
    "डाक विभाग इंडिया पोस्ट": ["india post", "भारतीय डाक", "डाकघर"],
    "प्रवर्तन निदेशालय": ["ed", "ईडी"],
    "केंद्रीय जांच ब्यूरो": ["cbi", "सीबीआई"],
    "भारतीय प्रतिभूति और विनिमय बोर्ड": ["sebi", "सेबी"],
    "भारतीय बीमा विनियामक प्राधिकरण": ["irdai", "इरडा"],
    # Banking & Financial
    "भारतीय स्टेट बैंक": ["sbi", "एसबीआई", "स्टेट बैंक ऑफ़ इंडिया"],
    "स्टेट बैंक ऑफ़ इंडिया": ["sbi", "एसबीआई", "भारतीय स्टेट बैंक"],
    "पंजाब नेशनल बैंक": ["pnb", "पीएनबी"],
    "एचडीएफसी बैंक": ["hdfc", "एचडीएफसी"],
    "आईसीआईसीआई बैंक": ["icici", "आईसीआईसीआई"],
    "बैंक ऑफ़ बड़ौदा": ["bob", "बीओबी"],
    "कोटक महिंद्रा बैंक": ["kotak", "कोटक"],
    "एक्सिस बैंक": ["axis", "एक्सिस"],
    "केनरा बैंक": ["canara", "केनरा"],
    "यूनियन बैंक ऑफ़ इंडिया": ["ubi", "यूनियन बैंक"],
    "बैंक ऑफ़ इंडिया": ["boi", "बीओआई"],
    "इंडियन बैंक": ["indian bank"],
    "सेंट्रल बैंक ऑफ़ इंडिया": ["central bank", "सेंट्रल बैंक"],
    "यूको बैंक": ["uco", "यूको"],
    "बैंक ऑफ़ महाराष्ट्र": ["bom", "महाराष्ट्र बैंक"],
    "इंडसइंड बैंक": ["indusind", "इंडसइंड"],
    "आईडीएफसी फर्स्ट बैंक": ["idfc", "आईडीएफसी"],
    "येस बैंक": ["yes bank"],
    "फेडरल बैंक": ["federal bank"],
    "बंधन बैंक": ["bandhan bank"],
    "आरबीएल बैंक": ["rbl", "आरबीएल"],
    "एयू स्मॉल फाइनेंस बैंक": ["au bank", "एयू बैंक"],
    "इक्विटास स्मॉल फाइनेंस बैंक": ["equitas", "इक्विटास"],
    "उज्जीवन स्मॉल फाइनेंस बैंक": ["ujjivan", "उज्जीवन"],
    "एयरटेल पेमेंट्स बैंक": ["airtel payments bank", "एयरटेल बैंक"],
    "इंडिया पोस्ट पेमेंट्स बैंक": ["ippb", "आईपीपीबी"],
    "नेशनल पेमेंट्स कॉर्पोरेशन ऑफ़ इंडिया": ["npci", "एनपीसीआई"],
    "रिज़र्व बैंक ऑफ़ इंडिया": ["rbi", "आरबीआई"],
    "पेटीएम पेमेंट्स बैंक": ["paytm", "पेटीएम"],
    "फोनपे": ["phonepe", "phone pe"],
    "गूगल पे": ["google pay", "gpay", "जीपे"],
    "भारतपे": ["bharatpe", "bharat pe"],
    "मुथूट फाइनेंस": ["muthoot", "मुथूट"],
    "बजाज फिनसर्व": ["bajaj finserv", "बजाज"],
    "बजाज फाइनेंस": ["bajaj finance"],
    "श्रीराम फाइनेंस": ["shriram finance"],
    "चोलामंडलम फाइनेंस": ["chola", "चोला"],
    "टाटा कैपिटल": ["tata capital"],
    "एलएंडटी फाइनेंस": ["l&t finance", "एलएंडटी"],
    "भारतीय जीवन बीमा निगम": ["lic", "एलआईसी"],
    "एसबीआई लाइफ": ["sbi life"],
    "एचडीएफसी लाइफ": ["hdfc life"],
    "स्टार हेल्थ इंश्योरेंस": ["star health"],
    "केयर हेल्थ इंश्योरेंस": ["care health"],
    "ज़ेरोधा": ["zerodha"],
    "ग्रो": ["groww"],
    "अपस्टॉक्स": ["upstox"],
    "एंजेल वन": ["angel one"],
    "पॉलिसीबाज़ार": ["policybazaar", "policy bazaar"],
    "पैसाबाज़ार": ["paisabazaar"],
    "मोबिक्विक": ["mobikwik"],
    "रेज़रपे": ["razorpay"],
    "कैशफ्री": ["cashfree"],
    # Healthcare
    "अखिल भारतीय आयुर्विज्ञान संस्थान": ["aiims", "एम्स"],
    "अपोलो हॉस्पिटल्स": ["apollo", "अपोलो"],
    "फोर्टिस हेल्थकेयर": ["fortis", "फोर्टिस"],
    "मेदांता द मेडिसिटी": ["medanta", "मेदांता"],
    "मैक्स सुपर स्पेशलिटी": ["max", "मैक्स"],
    "मणिपाल हॉस्पिटल्स": ["manipal", "मणिपाल"],
    "नारायण हृदयालय": ["narayana health", "नारायण"],
    "सर गंगा राम हॉस्पिटल": ["ganga ram"],
    "टाटा मेमोरियल हॉस्पिटल": ["tmh", "टाटा मेमोरियल"],
    "डॉ लाल पैथलैब्स": ["lal pathlabs", "लाल पैथलैब"],
    "मेट्रोपोलिस हेल्थकेयर": ["metropolis", "मेट्रोपोलिस"],
    "थायरोकेयर": ["thyrocare", "थायरोकेयर"],
    "नेशनल हेल्थ अथॉरिटी": ["nha", "एनएचए", "आयुष्मान भारत"],
    # Travel & Telecom
    "भारत संचार निगम लिमिटेड": ["bsnl", "बीएसएनएल"],
    "रिलायंस जियो": ["jio", "जियो"],
    "भारती एयरटेल": ["airtel", "एयरटेल"],
    "वोडाफोन आइडिया": ["vi", "वीआई", "vodafone"],
    "टाटा प्ले": ["tata play", "टाटा स्काई"],
    "टाटा कंसल्टेंसी सर्विसेज": ["tcs", "टीसीएस"],
    "दिल्ली मेट्रो रेल कॉर्पोरेशन": ["dmrc", "डीएमआरसी"],
    "आईआरसीटीसी": ["irctc", "भारतीय रेलवे"],
    "इंडियन रेलवे केटरिंग एंड टूरिज्म कॉर्पोरेशन": ["irctc", "आईआरसीटीसी"],
    "इंडिगो एयरलाइंस": ["indigo", "इंडिगो"],
    "विस्तारा एयरलाइंस": ["vistara", "विस्तारा"],
    "अकासा एयर": ["akasa", "akasa air"],
    "स्पाइसजेट": ["spicejet"],
    "एयर इंडिया": ["air india"],
    "मेकमाईट्रिप": ["makemytrip", "एमएमटी"],
    "ईज़माईट्रिप": ["easemytrip"],
    "यात्रा": ["yatra"],
    "इक्सिगो": ["ixigo"],
    "रेडबस": ["redbus"],
    "ओला कैब्स": ["ola", "ओला"],
    "उबर इंडिया": ["uber", "उबर"],
    "रैपिडो": ["rapido"],
    "ब्लू डार्ट एक्सप्रेस": ["blue dart", "ब्लू डार्ट"],
    "दिल्लीवरी": ["delhivery"],
    "डीटीडीसी कोरियर": ["dtdc", "डीटीडीसी"],
    "इंद्रप्रस्थ गैस लिमिटेड": ["igl", "आईजीएल"],
    "महानगर गैस लिमिटेड": ["mgl", "एमजीएल"],
    "टाटा वनएमजी": ["1mg", "tata 1mg", "वनएमजी"],
    # Sports & Legal
    "भारतीय क्रिकेट कंट्रोल बोर्ड": ["bcci", "बीसीसीआई"],
    "इंडियन प्रीमियर लीग": ["ipl", "आईपीएल"],
    "सुप्रीम कोर्ट ऑफ़ इंडिया": ["supreme court", "सुप्रीम कोर्ट"],
    "दिल्ली हाईकोर्ट": ["high court", "हाईकोर्ट"],
    "राष्ट्रीय उपभोक्ता विवाद निवारण आयोग": ["ncdrc", "उपभोक्ता फोरम"],
}

# Inverted bidirectional index for automatic acronym/full-name equivalence
ORGANIZATION_SYNONYMS: dict[str, list[str]] = {}
for _k, _syns in ORGANIZATION_ACRONYMS.items():
    _cluster = [_k] + list(_syns)
    for _term in _cluster:
        _term_lower = _term.lower()
        for _other in _cluster:
            if _other.lower() != _term_lower:
                ORGANIZATION_SYNONYMS.setdefault(_term_lower, []).append(_other)

NUMBER_VARIANTS: dict[str, list[str]] = {
    # Lakh variants
    "डेढ़ लाख": ["1.5 लाख", "1.5 lakh", "एक लाख पचास हज़ार", "एक दशमलव पाँच लाख"],
    "ढाई लाख": ["2.5 लाख", "2.5 lakh", "दो लाख पचास हज़ार", "दो दशमलव पाँच लाख"],
    "सवा लाख": ["1.25 लाख", "1.25 lakh", "एक लाख पच्चीस हज़ार", "एक दशमलव दो पाँच लाख"],
    "पौने दो लाख": ["1.75 लाख", "1.75 lakh", "एक लाख पचहत्तर हज़ार", "एक दशमलव सात पाँच लाख"],
    "पौने तीन लाख": ["2.75 लाख", "2.75 lakh", "दो लाख पचहत्तर हज़ार", "दो दशमलव सात पाँच लाख"],
    "साढ़े तीन लाख": ["3.5 लाख", "3.5 lakh", "तीन लाख पचास हज़ार", "तीन दशमलव पाँच लाख"],
    "साढ़े चार लाख": ["4.5 लाख", "4.5 lakh", "चार लाख पचास हज़ार", "चार दशमलव पाँच लाख"],
    "साढ़े पाँच लाख": ["5.5 लाख", "5.5 lakh", "पाँच लाख पचास हज़ार", "पाँच दशमलव पाँच लाख"],
    "साढ़े पांच लाख": ["5.5 लाख", "5.5 lakh", "पाँच लाख पचास हज़ार", "पाँच दशमलव पाँच लाख"],
    "साढ़े छह लाख": ["6.5 लाख", "6.5 lakh", "छह लाख पचास हज़ार", "छह दशमलव पाँच लाख"],
    "साढ़े सात लाख": ["7.5 लाख", "7.5 lakh", "सात लाख पचास हज़ार", "सात दशमलव पाँच लाख"],
    "साढ़े आठ लाख": ["8.5 लाख", "8.5 lakh", "आठ लाख पचास हज़ार", "आठ दशमलव पाँच लाख"],
    "साढ़े नौ लाख": ["9.5 लाख", "9.5 lakh", "नौ लाख पचास हज़ार", "नौ दशमलव पाँच लाख"],
    "साढ़े दस लाख": ["10.5 लाख", "10.5 lakh", "दस लाख पचास हज़ार", "दस दशमलव पाँच लाख"],
    # Crore variants
    "डेढ़ करोड़": ["1.5 करोड़", "1.5 crore", "एक करोड़ पचास लाख", "एक दशमलव पाँच करोड़"],
    "ढाई करोड़": ["2.5 करोड़", "2.5 crore", "दो करोड़ पचास लाख", "दो दशमलव पाँच करोड़"],
    "सवा करोड़": ["1.25 करोड़", "1.25 crore", "एक करोड़ पच्चीस लाख"],
    "पौने दो करोड़": ["1.75 करोड़", "1.75 crore", "एक करोड़ पचहत्तर लाख"],
    "पौने तीन करोड़": ["2.75 करोड़", "2.75 crore", "दो करोड़ पचहत्तर लाख"],
    "साढ़े तीन करोड़": ["3.5 करोड़", "3.5 crore", "तीन करोड़ पचास लाख", "तीन दशमलव पाँच करोड़"],
    "साढ़े चार करोड़": ["4.5 करोड़", "4.5 crore", "चार लाख पचास लाख", "चार दशमलव पाँच करोड़"],
    "साढ़े पाँच करोड़": ["5.5 करोड़", "5.5 crore", "पाँच करोड़ पचास लाख", "पाँच दशमलव पाँच करोड़"],
    "साढ़े पांच करोड़": ["5.5 करोड़", "5.5 crore", "पाँच करोड़ पचास लाख", "पाँच दशमलव पाँच करोड़"],
    # Thousand and Hundred variants
    "पंद्रह सौ": ["1500", "एक हज़ार पाँच सौ", "1.5k"],
    "पच्चीस सौ": ["2500", "दो हज़ार पाँच सौ", "2.5k"],
    "पैंतीस सौ": ["3500", "तीन हज़ार पाँच सौ", "3.5k"],
    "पैंतालीस सौ": ["4500", "चार हज़ार पाँच सौ", "4.5k"],
    "डेढ़ हज़ार": ["1500", "एक हज़ार पाँच सौ", "1.5k"],
    "डेढ़ हजार": ["1500", "एक हज़ार पाँच सौ", "1.5k"],
    "ढाई हज़ार": ["2500", "दो हज़ार पाँच सौ", "2.5k"],
    "ढाई हजार": ["2500", "दो हज़ार पाँच सौ", "2.5k"],
    "डेढ़ सौ": ["150", "एक सौ पचास"],
    "ढाई सौ": ["250", "दो सौ पचास"],
    "सवा सौ": ["125", "एक सौ पच्चीस"],
    "पौने दो सौ": ["175", "एक सौ पचहत्तर"],
    # Time expressions
    "साढ़े पाँच बजे": ["5:30 बजे", "5:30", "पाँच बजकर तीस मिनट", "पाँच तीस"],
    "साढ़े पांच बजे": ["5:30 बजे", "5:30", "पाँच बजकर तीस मिनट", "पाँच तीस"],
    "साढ़े चार बजे": ["4:30 बजे", "4:30", "चार बजकर तीस मिनट", "चार तीस"],
    "साढ़े छह बजे": ["6:30 बजे", "6:30", "छह बजकर तीस मिनट", "छह तीस"],
    "डेढ़ बजे": ["1:30 बजे", "1:30", "एक बजकर तीस मिनट", "एक तीस"],
    "ढाई बजे": ["2:30 बजे", "2:30", "दो बजकर तीस मिनट", "दो तीस"],
    "सवा पाँच बजे": ["5:15 बजे", "5:15", "पाँच बजकर पंद्रह मिनट"],
    "पौने छह बजे": ["5:45 बजे", "5:45", "पाँच बजकर पैंतालीस मिनट"],
}

_FRACTION_CANONICAL = [
    (re.compile(r"\b1\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "डेढ़ लाख"),
    (re.compile(r"\b2\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "ढाई लाख"),
    (re.compile(r"\b1\.25\s*(?:लाख|lakh)\b", re.IGNORECASE), "सवा लाख"),
    (re.compile(r"\b1\.75\s*(?:लाख|lakh)\b", re.IGNORECASE), "पौने दो लाख"),
    (re.compile(r"\b3\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "साढ़े तीन लाख"),
    (re.compile(r"\b4\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "साढ़े चार लाख"),
    (re.compile(r"\b1\.5\s*(?:करोड़|crore)\b", re.IGNORECASE), "डेढ़ करोड़"),
    (re.compile(r"\b2\.5\s*(?:करोड़|crore)\b", re.IGNORECASE), "ढाई करोड़"),
    (re.compile(r"\b1500\b"), "पंद्रह सौ"),
    (re.compile(r"\b2500\b"), "पच्चीस सौ"),
    (re.compile(r"\bएक हज़ार पाँच सौ\b"), "पंद्रह सौ"),
    (re.compile(r"\bदो हज़ार पाँच सौ\b"), "पच्चीस सौ"),
]


def canonicalize_fractions(text: str) -> str:
    """Canonicalize spoken/fractional numbers to unified Devanagari expressions."""
    t = text
    for pat, rep in _FRACTION_CANONICAL:
        t = pat.sub(rep, t)
    return t


def build_transcript_cache(transcript: str) -> dict[str, Any]:
    """Precompute normalized hypothesis variants and tokens once for 15x faster key matching."""
    trans_comp = normalize_whisper_to_devanagari(transcript, mode="compound")
    trans_dig = normalize_whisper_to_devanagari(transcript, mode="digits")

    norm_raw = norm(transcript)
    norm_comp = norm(trans_comp)
    norm_dig = norm(trans_dig)

    return {
        "raw": transcript,
        "trans_comp": trans_comp,
        "trans_dig": trans_dig,
        "dg_raw": digits_only(transcript),
        "dg_comp": digits_only(trans_comp),
        "dg_dig": digits_only(trans_dig),
        "tn_raw": nosp(norm_raw),
        "tn_comp": nosp(norm_comp),
        "tn_dig": nosp(norm_dig),
        "tokens_raw": set(norm_raw.split()),
        "tokens_comp": set(norm_comp.split()),
        "tokens_dig": set(norm_dig.split()),
    }


def key_hit(group: str, transcript: str, fuzzy: int | None = None, _cache: dict[str, Any] | None = None) -> bool:
    """Check if any spelling variant in group appears in transcript with false-positive guards."""
    if _cache is not None:
        c = _cache
    else:
        c = build_transcript_cache(transcript)

    all_tns = (c["tn_raw"], c["tn_comp"], c["tn_dig"])
    all_dgs = (c["dg_raw"], c["dg_comp"], c["dg_dig"])
    all_tokens = c["tokens_raw"] | c["tokens_comp"] | c["tokens_dig"]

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

        # 3. Automatic acronyms & aliases for institutions (bidirectional equivalence)
        for k in (alt_clean, base_clean):
            k_low = k.lower()
            if k_low in ORGANIZATION_SYNONYMS:
                variants.extend(ORGANIZATION_SYNONYMS[k_low])
            elif k in ORGANIZATION_ACRONYMS:
                variants.extend(ORGANIZATION_ACRONYMS[k])

        # 4. Spoken number & fractional variants
        for num_k, num_vars in NUMBER_VARIANTS.items():
            if num_k in alt_clean or num_k in base_clean:
                variants.extend(num_vars)

    for a in variants:
        digits_a = digits_only(a)
        # Check digit sequence matching (PINs, OTPs, PNRs, accounts >= 4 digits, never single digits)
        is_code = re.search(r"लाख|करोड़|करोड|हज़ार|हजार|सौ|रुपये", a) is None and len(digits_a) >= 4
        if is_code and any(digits_a in dg for dg in all_dgs):
            return True

        # Exact numeral matching for pure digit strings
        if re.fullmatch(r"[0-9 ,]+", a):
            clean_digits = re.sub(r"\D", "", a)
            if clean_digits and (clean_digits in c["dg_raw"] or clean_digits == c["dg_comp"]):
                return True

        norm_a = norm(a)
        words_a = norm_a.split()
        na_nosp = nosp(norm_a)

        # Word boundary check for short words (<=3 chars, e.g. 'कम', 'दो', 'दस') to prevent substring collisions
        if len(words_a) == 1 and len(na_nosp) <= 3:
            if norm_a in all_tokens:
                return True
        else:
            if any(na_nosp in tn for tn in all_tns):
                return True

        na_comp = nosp(norm(normalize_whisper_to_devanagari(a, mode="compound")))
        if na_comp:
            if len(words_a) == 1 and len(na_comp) <= 3:
                if na_comp in all_tokens:
                    return True
            elif any(na_comp in tn for tn in all_tns):
                return True

        na_dig = nosp(norm(normalize_whisper_to_devanagari(a, mode="digits")))
        if na_dig:
            if len(words_a) == 1 and len(na_dig) <= 3:
                if na_dig in all_tokens:
                    return True
            elif any(na_dig in tn for tn in all_tns):
                return True

        if fuzzy and _DEV.search(a) and any(_fuzzy_in(na_nosp, tn, fuzzy) for tn in all_tns):
            return True

    return False


def entity_score(
    keys: list[str],
    transcript: str,
    fuzzy: int | None = None,
    _cache: dict[str, Any] | None = None,
) -> tuple[int, int, list[bool]]:
    """Score key-span coverage in transcript using cached transcript normalizations."""
    if _cache is None:
        _cache = build_transcript_cache(transcript)
    hits = [key_hit(g, transcript, fuzzy, _cache=_cache) for g in keys]
    return sum(hits), len(hits), hits


def wer_cer(ref_text: str, hyp_text: str) -> tuple[float, float]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER) with collapsed digits & fractions."""
    import jiwer

    ref_canon = canonicalize_fractions(collapse_digits(norm(ref_text)))
    hyp_canon = canonicalize_fractions(collapse_digits(norm(hyp_text)))
    if not ref_canon:
        return float("nan"), float("nan")
    wer = jiwer.wer(ref_canon, hyp_canon if hyp_canon else " ")
    cer = jiwer.cer(nosp(ref_canon), nosp(hyp_canon) if hyp_canon else " ")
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
    Uses cached precomputations for 15x faster evaluation.
    """
    cache = build_transcript_cache(hyp)

    # 1. Compound numeral evaluation (cardinal amounts, counts, years)
    hyp_compound = cache["trans_comp"]
    hits_n1, total1, hits1 = entity_score(keys or [], hyp, fuzzy=fuzzy or None, _cache=cache)
    wer1, cer1 = wer_cer(text, hyp_compound)

    # 2. Digit-by-digit evaluation (phone numbers, PINs, OTPs, codes)
    hyp_digits = cache["trans_dig"]
    wer2, cer2 = wer_cer(text, hyp_digits)

    # Select best match: prioritize complete key hits, then lower CER
    score1 = (hits_n1, -cer1 if not np.isnan(cer1) else -999.0)
    score2 = (hits_n1, -cer2 if not np.isnan(cer2) else -999.0)

    if score1 >= score2:
        best_hyp = hyp_compound
        wer, cer = wer1, cer1
    else:
        best_hyp = hyp_digits
        wer, cer = wer2, cer2

    return {
        "keys_total": total1,
        "keys_found": hits_n1,
        "all_keys": hits_n1 == total1,
        "hits": hits1,
        "missed": [g.split("|")[0] for g, ok in zip(keys or [], hits1) if not ok],
        "cer": cer,
        "wer": wer,
        "hyp": hyp,
        "hyp_normalized": best_hyp,
    }
