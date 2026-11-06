"""Spelling normalisation, spoken-digit handling, and Whisper Devanagari normalization."""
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
_TOKEN_FIX = {
    "लाक": "लाख",
    "बारा": "बारह",
    "रुपए": "रुपये",
    "रूपए": "रुपये",
    "रूपये": "रुपये",
    "करोड": "करोड़",
    "हजार": "हज़ार",
    "नही": "नहीं",
    # Mappings post-_MAPS (norm applies _MAPS before _TOKEN_FIX)
    "नहि": "नहिं",
    "कहि": "कहिं",
    "यहि": "यहिं",
    "वहि": "वहिं",
    "गयि": "गइ",
    "हुयि": "हुइ",
    "नयि": "नइ",
    "गये": "गए",
    "हुये": "हुए",
    "आये": "आए",
    "किये": "किए",
    "लिये": "लिए",
    "दिये": "दिए",
    "चाहिये": "चाहिए",
    "क्युंकि": "क्योकि",
    "क्युं": "क्यो",
}
_PUNCT = re.compile(r"[।॥,.?!;:'\"“”‘’()\[\]{}\-–—/\\|…&@#%*+=_~`<>₹]")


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


UNITS_0_TO_99: dict[int, str] = {
    0: "शून्य", 1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पाँच",
    6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस",
    11: "ग्यारह", 12: "बारह", 13: "तेरह", 14: "चौदह", 15: "पंद्रह",
    16: "सोलह", 17: "सत्रह", 18: "अठारह", 19: "उन्नीस", 20: "बीस",
    21: "इक्कीस", 22: "बाईस", 23: "तेईस", 24: "चौबीस", 25: "पच्चीस",
    26: "छब्बीस", 27: "सत्ताईस", 28: "अट्ठाईस", 29: "उनतीस", 30: "तीस",
    31: "इकतीस", 32: "बत्तीस", 33: "तैंतीस", 34: "चौंतीस", 35: "पैंतीस",
    36: "छत्तीस", 37: "सैंतीस", 38: "अड़तीस", 39: "उनतालीस", 40: "चालीस",
    41: "इकतालीस", 42: "बयालीस", 43: "तैंतालीस", 44: "चवालीस", 45: "पैंतालीस",
    46: "छियालीस", 47: "सैंतालीस", 48: "अड़तालीस", 49: "उनचास", 50: "पचास",
    51: "इक्यावन", 52: "बावन", 53: "तिरपन", 54: "चौवन", 55: "पचपन",
    56: "छप्पन", 57: "सत्तावन", 58: "अट्ठावन", 59: "उनसठ", 60: "साठ",
    61: "इकसठ", 62: "बासठ", 63: "तिरसठ", 64: "चौंसठ", 65: "पैंसठ",
    66: "छियासठ", 67: "सरसठ", 68: "अड़सठ", 69: "उनहत्तर", 70: "सत्तर",
    71: "इकहत्तर", 72: "बहत्तर", 73: "तिहत्तर", 74: "चौहत्तर", 75: "पचहत्तर",
    76: "छिहत्तर", 77: "सतहत्तर", 78: "अठहत्तर", 79: "उनासी", 80: "अस्सी",
    81: "इक्यासी", 82: "बयासी", 83: "तिरासी", 84: "चौरासी", 85: "पचासी",
    86: "छियासी", 87: "सतासी", 88: "अट्ठासी", 89: "नवासी", 90: "नब्बे",
    91: "इक्यानवे", 92: "बानवे", 93: "तिरानवे", 94: "चौरानवे", 95: "पंचानवे",
    96: "छियानवे", 97: "सत्तानवे", 98: "अट्ठानवे", 99: "निन्यानवे"
}


def number_to_hindi(n: int) -> str:
    """Convert a positive integer into standard spoken Devanagari Hindi words."""
    if n < 0:
        return "माइनस " + number_to_hindi(abs(n))
    if n in UNITS_0_TO_99:
        return UNITS_0_TO_99[n]

    parts: list[str] = []
    crore = n // 10000000
    n %= 10000000
    if crore > 0:
        parts.append(number_to_hindi(crore) + " करोड़")

    lakh = n // 100000
    n %= 100000
    if lakh > 0:
        parts.append(number_to_hindi(lakh) + " लाख")

    thousand = n // 1000
    n %= 1000
    if thousand > 0:
        parts.append(number_to_hindi(thousand) + " हज़ार")

    hundred = n // 100
    n %= 100
    if hundred > 0:
        parts.append(number_to_hindi(hundred) + " सौ")

    if n > 0:
        parts.append(UNITS_0_TO_99[n])

    return " ".join(parts)


ALIAS_MAP: dict[str, str] = {
    # Numbers, Currency & Units
    "lakh": "लाख",
    "lakhs": "लाख",
    "crore": "करोड़",
    "crores": "करोड़",
    "thousand": "हज़ार",
    "thousands": "हज़ार",
    "hundred": "सौ",
    "hundreds": "सौ",
    "percent": "प्रतिशत",
    "percentage": "प्रतिशत",
    "rupee": "रुपये",
    "rupees": "रुपये",
    "rs": "रुपये",
    "inr": "रुपये",
    "zero": "शून्य",
    # Banking & Finance
    "hdfc": "एचडीएफसी",
    "sbi": "एसबीआई",
    "icici": "आईसीआईसीआई",
    "pnb": "पीएनबी",
    "bob": "बीओबी",
    "rbi": "आरबीआई",
    "lic": "एलआईसी",
    "npci": "एनपीसीआई",
    "sebi": "सेबी",
    "kotak": "कोटक",
    "axis": "एक्सिस",
    "canara": "केनरा",
    "paytm": "पेटीएम",
    "phonepe": "फोनपे",
    "bharatpe": "भारतपे",
    "cred": "क्रेड",
    "muthoot": "मुथूट",
    "bajaj": "बजाज",
    "bank": "बैंक",
    "otp": "ओटीपी",
    "pin": "पिन",
    "pincode": "पिन कोड",
    "ifsc": "आईएफएससी",
    "cvv": "सीवीवी",
    "uan": "यूएएन",
    "crn": "सीआरएन",
    "upi": "यूपीआई",
    "gst": "जीएसटी",
    "atm": "एटीएम",
    "rtgs": "आरटीजीएस",
    "neft": "एनईएफटी",
    "emi": "ईएमआई",
    "sip": "एसआईपी",
    # Tech & Telecom
    "jio": "जियो",
    "airtel": "एयरटेल",
    "bsnl": "बीएसएनएल",
    "vi": "वीआई",
    "vodafone": "वोडाफोन",
    "tcs": "टीसीएस",
    "infosys": "इंफोसिस",
    "google": "गूगल",
    "amazon": "अमेज़न",
    "flipkart": "फ्लिपकार्ट",
    "swiggy": "स्विगी",
    "zomato": "ज़ोमैटो",
    "zepto": "ज़ेप्टो",
    "blinkit": "ब्लिंकइट",
    "meesho": "मीशो",
    "myntra": "मिंत्रा",
    "nykaa": "नायका",
    "bigbasket": "बिगबास्केट",
    "sim": "सिम",
    "esim": "ई-सिम",
    "wifi": "वाई-फाई",
    "sms": "एसएमएस",
    "id": "आईडी",
    # Travel & Transport
    "pnr": "पीएनआर",
    "train": "ट्रेन",
    "flight": "फ्लाइट",
    "indigo": "इंडिगो",
    "spicejet": "स्पाइसजेट",
    "ola": "ओला",
    "uber": "उबर",
    "redbus": "रेडबस",
    "irctc": "आईआरसीटीसी",
    "dmrc": "डीएमआरसी",
    "fastag": "फास्टैग",
    # Healthcare
    "aiims": "एम्स",
    "apollo": "अपोलो",
    "fortis": "फोर्टिस",
    "medanta": "मेदांता",
    "max": "मैक्स",
    "opd": "ओपीडी",
    "icu": "आईसीयू",
    "mri": "एमआरआई",
    # Government, Education & Institutions
    "nta": "नेशनल टेस्टिंग एजेंसी",
    "rwa": "रेजिडेंट वेलफेयर एसोसिएशन",
    "epfo": "कर्मचारी भविष्य निधि संगठन",
    "pf": "पीएफ",
    "uidai": "भारतीय विशिष्ट पहचान प्राधिकरण",
    "aadhaar": "आधार",
    "aadhar": "आधार",
    "pan": "पैन",
    "kyc": "केवाईसी",
    "ekyc": "ई-केवाईसी",
    "ugc": "विश्वविद्यालय अनुदान आयोग",
    "cbse": "केंद्रीय माध्यमिक शिक्षा बोर्ड",
    "iit": "आईआईटी",
    "nit": "एनआईटी",
    "iim": "आईआईएम",
    "ignou": "इग्नू",
    "isro": "इसरो",
    "bcci": "बीसीसीआई",
    "ipl": "आईपीएल",
    "imd": "भारतीय मौसम विज्ञान विभाग",
    "fir": "एफआईआर",
    "esic": "ईएसआईसी",
    "nhai": "एनएचएआई",
    "dda": "डीडीए",
    "pib": "पीआईबी",
    "igl": "आईजीएल",
    "tata": "टाटा",
    # Conversational & Office Loanwords
    "meeting": "मीटिंग",
    "project": "प्रोजेक्ट",
    "deadline": "डेडलाइन",
    "office": "ऑफिस",
    "hospital": "हॉस्पिटल",
    "doctor": "डॉक्टर",
    "police": "पुलिस",
    "court": "कोर्ट",
    "case": "केस",
    "ticket": "टिकट",
    "booking": "बुकिंग",
    "station": "स्टेशन",
    "platform": "प्लेटफॉर्म",
    "card": "कार्ड",
    "debit": "डेबिट",
    "credit": "क्रेडिट",
    "account": "अकाउंट",
    "branch": "ब्रांच",
    "manager": "मैनेजर",
    "customer": "कस्टमर",
    "support": "सपोर्ट",
    "helpline": "हेल्पलाइन",
    "service": "सर्विस",
    "call": "कॉल",
    "message": "मैसेज",
    "email": "ईमेल",
    "mail": "मेल",
    "post": "पोस्ट",
    "speed": "स्पीड",
    "network": "नेटवर्क",
    "data": "डेटा",
    "recharge": "रिचार्ज",
    "plan": "प्लान",
    "pack": "पैक",
    "online": "ऑनलाइन",
    "offline": "ऑफलाइन",
    "website": "वेबसाइट",
    "portal": "पोर्टल",
    "app": "ऐप",
    "link": "लिंक",
    "download": "डाउनलोड",
    "upload": "अपलोड",
    "password": "पासवर्ड",
    "login": "लॉगिन",
    "status": "स्टेटस",
    "update": "अपडेट",
    "check": "चेक",
    "bill": "बिल",
    "meter": "मीटर",
    "gas": "गैस",
    "cylinder": "सिलेंडर",
    "agency": "एजेंसी",
    "tax": "टैक्स",
    "challan": "चालान",
    "license": "लाइसेंस",
    "passport": "पासपोर्ट",
    "insurance": "इंश्योरेंस",
    "policy": "पॉलिसी",
    "claim": "क्लेम",
    "agent": "एजेंट",
    "school": "स्कूल",
    "college": "कॉलेज",
    "university": "यूनिवर्सिटी",
    "exam": "एग्जाम",
    "result": "रिजल्ट",
    "admit": "एडमिट",
    "number": "नंबर",
    "covid": "कोविड",
    "corona": "कोरोना",
    "vaccine": "वैक्सीन",
    "dose": "डोज़",
    "certificate": "सर्टिफिकेट",
    "cheque": "चेक",
    "passbook": "पासबुक",
    "balance": "बैलेंस",
    "statement": "स्टेटमेंट",
    "payment": "पेमेंट",
    "transfer": "ट्रांसफर",
    "whatsapp": "व्हाट्सएप",
    "youtube": "यूट्यूब",
    # Additional high-frequency loanwords
    "mobile": "मोबाइल",
    "code": "कोड",
    "care": "केयर",
    "loan": "लोन",
    "deposit": "डिपॉजिट",
    "appointment": "अपॉइंटमेंट",
    "patient": "पेशेंट",
    "nurse": "नर्स",
    "test": "टेस्ट",
    "report": "रिपोर्ट",
    "driver": "ड्राइवर",
    "order": "ऑर्डर",
    "cancel": "कैंसिल",
    "refund": "रिफंड",
    "ok": "ठीक",
    "please": "कृपया",
    "sir": "सर",
    "lakh": "लाख",
    "crore": "करोड़",
    "blood": "ब्लड",
    "fee": "फीस",
    "fees": "फीस",
    "charge": "चार्ज",
    "charges": "चार्ज",
}


def normalize_whisper_to_devanagari(text: str, mode: str = "compound") -> str:
    """Normalize Whisper hypothesis by converting Arabic/Devanagari numerals to spoken

    Devanagari Hindi words, currency markers to रुपये, percentages to प्रतिशत,
    plain digit sequences (PINs, OTPs, PNRs, accounts) to digit-by-digit words,
    and common Latin acronyms to phonetic Devanagari.
    Prevents false CER inflation caused by script/numeral mismatches.

    mode:
      - 'compound': converts cardinal amounts (up to 9 digits, e.g. 25000 -> पच्चीस हज़ार),
        and >=10 digits to digit-by-digit (phone numbers).
      - 'digits': converts all numbers digit-by-digit (e.g. 25000 -> दो पाँच शून्य शून्य शून्य).
    """
    if not text:
        return ""

    # Translate Devanagari numerals to ASCII digits first
    t = text.translate(_DEV_DIG)

    # Clean standalone or trailing currency slashes (e.g. 500/- or रुपये/-)
    t = re.sub(r"/\s*-", "", t)

    # 1. Normalize currency symbols/prefixes/suffixes (₹15,000, Rs. 15,000, 15,000/-, INR 15000, 500 rupees)
    t = re.sub(r"(?:₹|\b(?:rs\.?|inr|rupees?)\b)\s*(\d+(?:,\d+)*(?:\.\d+)?)", r"\1 रुपये", t, flags=re.IGNORECASE)
    t = re.sub(r"(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:₹|\b(?:rs\.?|inr|rupees?)\b)", r"\1 रुपये", t, flags=re.IGNORECASE)

    # 2. Normalize percentage symbol (% -> प्रतिशत)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 प्रतिशत", t)

    # 3. Currency amounts explicitly qualified with रुपये (e.g. "50000 रुपये" -> "पचास हज़ार रुपये")
    def _repl_amount(m: re.Match) -> str:
        raw = m.group(1).replace(",", "")
        try:
            if "." in raw:
                parts = raw.split(".")
                int_part = int(parts[0]) if parts[0] else 0
                dec_words = " ".join(UNITS_0_TO_99[int(d)] for d in parts[1])
                if mode == "digits":
                    int_words = " ".join(UNITS_0_TO_99[int(d)] for d in str(int_part))
                    return f"{int_words} दशमलव {dec_words} रुपये".strip()
                return f"{number_to_hindi(int_part)} दशमलव {dec_words} रुपये".strip()
            if mode == "digits":
                return " ".join(UNITS_0_TO_99[int(d)] for d in raw) + " रुपये"
            return number_to_hindi(int(raw)) + " रुपये"
        except Exception:
            return m.group()

    t = re.sub(r"(\d+(?:,\d+)*(?:\.\d+)?)\s*रुपये", _repl_amount, t)

    # 4. Numerals with commas AND decimals (e.g. 1,50,000.50) -> must run before plain comma integers!
    def _repl_comma_decimals(m: re.Match) -> str:
        parts = m.group().split(".")
        int_raw = parts[0].replace(",", "")
        try:
            int_part = int(int_raw) if int_raw else 0
            dec_words = " ".join(UNITS_0_TO_99[int(d)] for d in parts[1])
            if mode == "digits":
                int_words = " ".join(UNITS_0_TO_99[int(d)] for d in str(int_part))
                return f"{int_words} दशमलव {dec_words}".strip()
            return f"{number_to_hindi(int_part)} दशमलव {dec_words}".strip()
        except Exception:
            return m.group()

    t = re.sub(r"\b\d{1,3}(?:,\d+)+\.\d+\b", _repl_comma_decimals, t)

    # 5. Numerals with commas (Indian/Western grouping, e.g. 1,50,000 or 66,000)
    def _repl_commas(m: re.Match) -> str:
        raw = m.group().replace(",", "")
        try:
            if mode == "digits":
                return " ".join(UNITS_0_TO_99[int(d)] for d in raw)
            return number_to_hindi(int(raw))
        except Exception:
            return m.group()

    t = re.sub(r"\b\d{1,3}(?:,\d+)+\b", _repl_commas, t)

    # 6. Plain decimal numerals (e.g. 7.5 or 2.5) -> सात दशमलव पाँच
    def _repl_decimals(m: re.Match) -> str:
        parts = m.group().split(".")
        try:
            int_part = int(parts[0]) if parts[0] else 0
            dec_words = " ".join(UNITS_0_TO_99[int(d)] for d in parts[1])
            if mode == "digits":
                int_words = " ".join(UNITS_0_TO_99[int(d)] for d in str(int_part))
                return f"{int_words} दशमलव {dec_words}".strip()
            return f"{number_to_hindi(int_part)} दशमलव {dec_words}".strip()
        except Exception:
            return m.group()

    t = re.sub(r"\b\d+\.\d+\b", _repl_decimals, t)

    # 7. Standalone numerals (cardinal vs digit-by-digit)
    def _repl_digits(m: re.Match) -> str:
        raw = m.group()
        try:
            if mode == "digits":
                return " ".join(UNITS_0_TO_99[int(d)] for d in raw)
            # In compound mode: 10+ digits are phone numbers / account codes -> digit-by-digit
            if len(raw) >= 10:
                return " ".join(UNITS_0_TO_99[int(d)] for d in raw)
            # 1 to 9 digits: cardinal Hindi compound words (e.g. 25000 -> पच्चीस हज़ार)
            return number_to_hindi(int(raw))
        except Exception:
            return m.group()

    t = re.sub(r"\b\d+\b", _repl_digits, t)

    # 8. Convert common English brand/bank/common acronyms and loanwords to Devanagari
    tokens = t.split()
    converted: list[str] = []
    for tok in tokens:
        clean_tok = re.sub(r"[^\w]", "", tok).lower()
        if clean_tok in ALIAS_MAP:
            # Preserve trailing punctuation if any
            trail = tok[len(clean_tok):] if tok.lower().startswith(clean_tok) else ""
            converted.append(ALIAS_MAP[clean_tok] + trail)
        else:
            converted.append(tok)

    return " ".join(converted)
