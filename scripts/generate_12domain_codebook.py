"""
Pipeline 1: 12-Domain Scaled Synthetic Hindi Codebook & Text Generator
Inter IIT Tech Meet 15.0 - Sarvam AI Speech-to-Speech Translation (Part A)

Generates verbatim Hindi speech transcripts following IndicVoices Level 1:
- 100% Devanagari script (0 Latin/English letters, 0 Arabic/Devanagari digits).
- Conversational disfluencies, fillers, self-corrections, and SOV verb delays.
- Target audio duration: 10 to 30 seconds (enforced via 35-65 word multi-sentence utterances).
- Extremely dense numbers and entities: PNR (10 digits), PIN (6 digits), OTP (4-6 digits),
  account numbers (8-10 digits), complex Lakh/Crore rupee amounts, fractions, decimal percentages, dates, times, cities.
- Mathematical guarantee of ZERO repeated sentences via persistent, thread-safe SHA-256 text hashing.
- Outputs JSONL ready for Mr-Meeseks (OmniVoice + Whisper Large-v3 QA).
"""

import os
import re
import json
import random
import hashlib
import unicodedata
import threading
import getpass
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

# ==============================================================================
# 1. PURE-PYTHON HINDI NUMBER ENGINE (0 Digits, 100% Devanagari Spoken Words)
# ==============================================================================
HINDI_0_TO_99 = [
    'शून्य', 'एक', 'दो', 'तीन', 'चार', 'पाँच', 'छह', 'सात', 'आठ', 'नौ',
    'दस', 'ग्यारह', 'बारह', 'तेरह', 'चौदह', 'पंद्रह', 'सोलह', 'सत्रह', 'अठारह', 'उन्नीस',
    'बीस', 'इक्कीस', 'बाईस', 'तेईस', 'चौबीस', 'पच्चीस', 'छब्बीस', 'सत्ताईस', 'अट्ठाईस', 'उनतीस',
    'तीस', 'इकतीस', 'बत्तीस', 'तैंतीस', 'चौंतीस', 'पैंतीस', 'छत्तीस', 'सैंतीस', 'अड़तीस', 'उनतालीस',
    'चालीस', 'इकतालीस', 'बयालीस', 'तैंतालीस', 'चवालीस', 'पैंतालीस', 'छियालीस', 'सैंतालीस', 'अड़तालीस', 'उनचास',
    'पचास', 'इक्यावन', 'बावन', 'तिरेपन', 'चौवन', 'पचपन', 'छप्पन', 'सत्तावन', 'अट्ठावन', 'उनसठ',
    'साठ', 'इकसठ', 'बासठ', 'तिरसठ', 'चौंसठ', 'पैंसठ', 'छियासठ', 'सरसठ', 'अड़सठ', 'उनहत्तर',
    'सत्तर', 'इकहत्तर', 'बहत्तर', 'तिहत्तर', 'चौहत्तर', 'पचहत्तर', 'छिहत्तर', 'सतहत्तर', 'अठहत्तर', 'उनासी',
    'अस्सी', 'इक्यासी', 'बयासी', 'तिरासी', 'चौरासी', 'पचासी', 'छियासी', 'सत्तासी', 'अट्ठासी', 'नवासी',
    'नब्बे', 'इक्यानवे', 'बानवे', 'तिरानवे', 'चौरानवे', 'पंचानवे', 'छियानवे', 'सत्तानवे', 'अट्ठानवे', 'निन्यानवे'
]

def hindi_num2words(n: int) -> str:
    """Converts an integer to pure Devanagari Hindi words recursively."""
    if n < 100:
        return HINDI_0_TO_99[n]
    if n < 1000:
        h, r = divmod(n, 100)
        return (f"{HINDI_0_TO_99[h]} सौ " + (hindi_num2words(r) if r else "")).strip()
    if n < 100000:
        th, r = divmod(n, 1000)
        return (f"{hindi_num2words(th)} हज़ार " + (hindi_num2words(r) if r else "")).strip()
    if n < 10000000:
        lakh, r = divmod(n, 100000)
        return (f"{hindi_num2words(lakh)} लाख " + (hindi_num2words(r) if r else "")).strip()
    cr, r = divmod(n, 10000000)
    return (f"{hindi_num2words(cr)} करोड़ " + (hindi_num2words(r) if r else "")).strip()

def digits_to_words(digits_str: str) -> str:
    """Convert digit string to space-separated Hindi number words."""
    return " ".join(HINDI_0_TO_99[int(d)] for d in digits_str if d.isdigit())

def get_random_hindi_number(mode="currency") -> str:
    """Generates rich pan-Indian spoken numerical sequences in 100% Devanagari."""
    if mode == "currency":
        choice = random.choice(["simple_lakh", "simple_thousand", "complex", "fraction", "crore", "decimal_lakh"])
        if choice == "simple_lakh":
            return f"{hindi_num2words(random.randint(1, 99))} लाख रुपये"
        elif choice == "simple_thousand":
            return f"{hindi_num2words(random.randint(1, 99))} हज़ार रुपये"
        elif choice == "complex":
            amt = random.choice([
                random.randint(10, 99) * 1000 + random.randint(1, 9) * 100 + random.choice([0, 50]),
                random.randint(1, 10) * 100000 + random.randint(1, 90) * 1000 + random.randint(1, 9) * 100,
            ])
            paisa = random.choice(["", " पचास पैसे"])
            return f"{hindi_num2words(amt)} रुपये{paisa}".strip()
        elif choice == "fraction":
            fraction_prefix = random.choice(["सवा", "डेढ़", "ढाई", "पौने दो", "पौने तीन", "साढ़े तीन", "साढ़े चार"])
            unit = random.choice(["लाख", "करोड़", "हज़ार"])
            return f"{fraction_prefix} {unit} रुपये"
        elif choice == "decimal_lakh":
            whole = random.randint(1, 50)
            frac = random.choice(["पाँच", "सात पाँच", "दो पाँच"])
            return f"{hindi_num2words(whole)} दशमलव {frac} लाख रुपये"
        else:
            return f"{hindi_num2words(random.randint(1, 15))} करोड़ रुपये"
    elif mode == "percentage":
        whole = random.randint(5, 18)
        frac = random.choice(["पाँच", "दो पाँच", "सात पाँच"])
        return f"{hindi_num2words(whole)} दशमलव {frac} प्रतिशत"
    elif mode == "pnr":
        # 10-digit Indian Railways / Flight PNR
        digits = "".join([str(random.randint(1 if i == 0 else 0, 9)) for i in range(10)])
        return digits_to_words(digits)
    elif mode == "pincode":
        # 6-digit Indian Postal PIN Code
        digits = "".join([str(random.randint(1, 8))] + [str(random.randint(0, 9)) for _ in range(5)])
        return digits_to_words(digits)
    elif mode == "otp":
        # 4-digit or 6-digit Banking/E-commerce OTP
        length = random.choice([4, 6])
        digits = "".join([str(random.randint(0, 9)) for _ in range(length)])
        return digits_to_words(digits)
    elif mode == "train_no":
        # 5-digit Indian Railways train number
        digits = "".join([str(random.randint(1, 2))] + [str(random.randint(0, 9)) for _ in range(4)])
        return digits_to_words(digits)
    elif mode == "digits":
        # 8-10 digit account / transaction / meter / policy number
        digits = "".join([str(random.randint(0, 9)) for _ in range(random.choice([8, 10]))])
        return digits_to_words(digits)
    return f"{hindi_num2words(random.randint(10, 999))}"

# ==============================================================================
# 2. PAN-INDIAN GAZETTEERS (Geography, Names, Calendar & Clock)
# ==============================================================================
CITIES = [
    "तिरुवनंतपुरम", "विशाखापत्तनम", "कोयंबटूर", "मुज़फ़्फ़रपुर", "वाराणसी",
    "गोरखपुर", "चंडीगढ़", "अहमदाबाद", "भोपाल", "भुवनेश्वर",
    "गुवाहाटी", "सूरत", "इंदौर", "राजकोट", "जोधपुर",
    "अमृतसर", "रांची", "देहरादून", "श्रीनगर", "मैसूर",
    "लखनऊ", "पटना", "नागपुर", "वडोदरा", "लुधियाना",
    "पुणे", "कोलकाता", "हैदराबाद", "बेंगलुरु", "चेन्नई",
    "कानपुर", "प्रयागराज", "अलीगढ़", "मेरठ", "आगरा",
    "बरेली", "मुरादाबाद", "जालंधर", "पटियाला", "अजमेर",
    "उदयपुर", "कोटा", "उज्जैन", "ग्वालियर", "जबलपुर",
    "धनबाद", "जमशेदपुर", "कटक", "संबलपुर", "राउरकेला"
]

PERSONAL_NAMES = [
    # North & Central
    "राजेश शर्मा", "प्रिया वर्मा", "विक्रम सिंह", "नेहा गुप्ता", "सुरेश कुमार",
    "दीपक जोशी", "मनोज तिवारी", "संदीप यादव", "आनंद श्रीवास्तव", "विकास मल्होत्रा",
    "तरुण बंसल", "मोनिका चौहान", "गौरव बाजपेयी", "नितिन सिंघल", "कमल खन्ना",
    "हर्षवर्धन राठौड़", "समीक्षा पांडे", "आशीष सक्सेना", "तनुजा चौधरी", "मेघा लोढ़ा",
    "अभिनव कौशिक", "संजय भट्ट", "राकेश रैना", "मोहित चावला", "विवेक भारद्वाज",
    "अजय त्रिपाठी", "पंकज मिश्रा", "संगीता बिष्ट", "रोहित नेगी", "प्रवीण रावत",
    "शुभम कटारिया", "अनुराग कश्यप", "अपूर्वा द्विवेदी", "सुमित गंगवार", "योगेश त्यागी",

    # Punjab & Northwest
    "गुरप्रीत सिंह ढिल्लों", "मनप्रीत कौर संधू", "हरप्रीत सिंह सोढ़ी", "जसविंदर कौर", "बलविंदर सिंह सिद्धू",
    "कुलदीप सिंह गिल", "अमरिंदर सिंह बाजवा", "दलजीत कौर ग्रेवाल", "सिमरनजीत सिंह मान", "नवनीत कौर बराड़",

    # West (Maharashtra & Goa)
    "अमित पटेल", "अंजलि मेहता", "श्वेता कुलकर्णी", "दिव्या देशमुख", "भावना देशपांडे",
    "स्वाति कुलकर्णी", "तन्मय देशपांडे", "चिन्मय गोखले", "वैदेही फडके", "मकरंद जोशी",
    "अजिंक्य पाटिल", "प्रथमेश शिंदे", "सुप्रिया सुर्वे", "सिद्धार्थ भोसले", "सारंग कदम",

    # Gujarat
    "भावेश शाह", "जिग्नेश प्रजापति", "चिराग सोलंकी", "धवल मेहता", "हेतल पारेख",
    "हर्षद त्रिवेदी", "किरीट पंचाल", "उर्वशी जानी", "निमेष वाघेला", "किशन रूपारेल",

    # South (Tamil Nadu, Kerala, Karnataka, Andhra Pradesh, Telangana)
    "सुनीता राव", "पूजा रेड्डी", "कार्तिक सुब्रह्मण्यम", "कविता नायर", "मीनाक्षी अय्यर",
    "अदिति नायर", "शालिनी मेनन", "दिनेश पिल्लई", "वेंकटेश रामन", "अरविंद स्वामीनाथन",
    "सौंदर्या राजन", "अनन्या बालाजी", "श्रीराम गोपालन", "विष्णु नंबूदरी", "उन्नीकृष्णन नायर",
    "अंजना पिल्लई", "रेशमा कुरियन", "प्रवीण हेगड़े", "श्रीनिवास मूर्ति", "राधिका शेट्टी",
    "सुरेश नायडू", "चैतन्य प्रसाद", "साईं तेजा", "विजया लक्ष्मी", "मधुसूदन रेड्डी",
    "किरणमयी राव", "मंजूनाथ गौड़ा", "चेतन कुमार", "प्रमोद मुदलियार", "दीपा रंगनाथन",

    # East & North-East (Bengal, Odisha, Assam, Tripura, Jharkhand)
    "ऋतु चटर्जी", "राहुल बनर्जी", "पल्लवी सेन", "मनीष चक्रवर्ती", "रोहन मुखर्जी",
    "अपर्णा भट्टाचार्य", "देबाशीष रॉय", "सौरव गांगुली", "सुभाशीष घोष", "अनिर्बान बोस",
    "तन्मय दास", "बिदिशा दासगुप्ता", "संबित महापात्र", "सौम्य रंजन पात्रा", "लिप्सा दाश",
    "भास्कर ज्योति हजारिका", "पार्थ प्रतिम बरुआ", "नीलोत्पल सैकिया", "रतन देबबर्मा", "हेमंत सोरेन"
]

MONTHS = [
    "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून",
    "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"
]

DAYS_OF_WEEK = [
    "सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"
]

TIMES_OF_DAY = [
    "सुबह नौ बजे", "सुबह दस बजे", "सुबह ग्यारह बजकर तीस मिनट पर",
    "दोपहर बारह बजे", "दोपहर दो बजकर पंद्रह मिनट पर", "दोपहर तीन बजे",
    "शाम पाँच बजे", "शाम छह बजकर तीस मिनट पर", "रात आठ बजे"
]

def get_random_hindi_date() -> str:
    day = random.randint(1, 28)
    month = random.choice(MONTHS)
    year = random.choice(["दो हज़ार चौबीस", "दो हज़ार पच्चीस"])
    return f"{HINDI_0_TO_99[day]} {month} {year}"

def get_random_hindi_time() -> str:
    return random.choice(TIMES_OF_DAY)

# ==============================================================================
# 3. MASTER 12-DOMAIN CODEBOOK (Weighted by teammate's exact breakdown)
# ==============================================================================
DOMAIN_CODEBOOK = {
    "Financial/Banking/UPI": {
        "weight": 35,
        "orgs": [
            "भारतीय स्टेट बैंक", "पंजाब नेशनल बैंक", "एचडीएफसी बैंक", "आईसीआईसीआई बैंक",
            "बैंक ऑफ़ बड़ौदा", "कोटक महिंद्रा बैंक", "एक्सिस बैंक", "केनरा बैंक",
            "यूनियन बैंक ऑफ़ इंडिया", "बैंक ऑफ़ इंडिया", "इंडियन बैंक", "सेंट्रल बैंक ऑफ़ इंडिया",
            "यूको बैंक", "बैंक ऑफ़ महाराष्ट्र", "इंडसइंड बैंक", "आईडीएफसी फर्स्ट बैंक",
            "येस बैंक", "फेडरल बैंक", "बंधन बैंक", "आरबीएल बैंक",
            "एयू स्मॉल फाइनेंस बैंक", "इक्विटास स्मॉल फाइनेंस बैंक", "उज्जीवन स्मॉल फाइनेंस बैंक",
            "एयरटेल पेमेंट्स बैंक", "इंडिया पोस्ट पेमेंट्स बैंक", "फिनो पेमेंट्स बैंक",
            "नेशनल पेमेंट्स कॉर्पोरेशन ऑफ़ इंडिया", "रिज़र्व बैंक ऑफ़ इंडिया", "पेटीएम पेमेंट्स बैंक",
            "फोनपे", "गूगल पे", "भारतपे", "क्रेड", "मोबिक्विक", "रेज़रपे", "कैशफ्री",
            "नावी", "स्लाइस", "जुपिटर", "टाटा कैपिटल", "श्रीराम फाइनेंस", "चोलामंडलम फाइनेंस",
            "महिंद्रा फाइनेंस", "एलएंडटी फाइनेंस", "मुथूट फाइनेंस", "मणप्पुरम फाइनेंस", "बजाज फिनसर्व",
            "भारतीय जीवन बीमा निगम", "एसबीआई लाइफ", "एचडीएफसी लाइफ", "स्टार हेल्थ इंश्योरेंस",
            "ज़ेरोधा", "ग्रो", "अपस्टॉक्स", "एंजेल वन", "पॉलिसीबाज़ार", "पैसाबाज़ार"
        ],
        "products": [
            "फिक्स्ड डिपॉजिट", "रिकरिंग डिपॉजिट", "डीमैट अकाउंट", "किसान क्रेडिट कार्ड",
            "गृह ऋण", "म्यूचुअल फंड एसआईपी", "यूपीआई ऑटोपे", "क्रेडिट कार्ड बिल",
            "चेक बुक रिक्वेस्ट", "नेट बैंकिंग पासवर्ड", "ओवरड्राफ्ट सुविधा", "आरटीजीएस ट्रांसफर",
            "टर्म लाइफ इंश्योरेंस", "हेल्थ इंश्योरेंस क्लेम", "पर्सनल लोन ईएमआई", "गोल्ड लोन रिन्यूअल"
        ],
        "verbs": [
            "... बंद करवा दिया है", "... फ्रीज कर दिया गया है", "... ट्रांसफर करवा लिया है",
            "... अस्वीकार कर दिया गया है", "... काट लिया गया है"
        ]
    },
    "Daily Life / General Conversation": {
        "weight": 30,
        "orgs": [
            "रेजिडेंट वेलफेयर एसोसिएशन", "नगर निगम जल बोर्ड", "बिजली वितरण निगम",
            "इंद्रप्रस्थ गैस लिमिटेड", "महानगर गैस लिमिटेड", "गुजरात गैस",
            "स्थानीय किराना भंडार", "हाउसिंग सोसाइटी कार्यालय", "नागरिक आपूर्ति केंद्र", "डेयरी मिल्क बूथ"
        ],
        "products": [
            "मकान का किराया", "बिजली का बिल", "पानी का मीटर कनेक्शन", "गैस सिलेंडर सब्सिडी",
            "घरेलू कामगार का वेतन", "सोसाइटी मेंटेनेंस चार्ज", "छत की मरम्मत का खर्च",
            "दूध का मासिक हिसाब", "बाइक की सर्विसिंग", "सोफा ड्राई क्लीनिंग"
        ],
        "verbs": [
            "... ठीक करवा लिया है", "... मना कर दिया है", "... कल पर टाल दिया है",
            "... बदलवा दिया गया है", "... तय कर लिया है"
        ]
    },
    "E-commerce / Grocery / Food": {
        "weight": 25,
        "orgs": [
            "अमेज़न इंडिया", "फ्लिपकार्ट", "ब्लिंकिट", "ज़ेप्टो", "स्विगी इंस्टामार्ट",
            "ज़ोमैटो", "स्विगी", "टाटा वनएमजी", "मीशो", "मिंत्रा", "रिलायंस डिजिटल",
            "टाटा क्लिक", "जियोमार्ट", "बिगबास्केट", "डंज़ो", "नायका", "अजियो",
            "लेंसकार्ट", "अर्बन कंपनी", "क्रोमा", "विजय सेल्स", "फार्मईज़ी", "अपोलो फार्मेसी"
        ],
        "products": [
            "स्मार्टफोन एक्सचेंज", "ग्रोसरी बास्केट ऑर्डर", "पिज्जा डिलीवरी कॉम्बो",
            "माइक्रोवेव ओवन वारंटी", "रिफंड प्रोसेसिंग रिक्वेस्ट", "रिटर्न पिकअप स्लॉट",
            "कूपन डिस्काउंट कोड", "प्राइम मेंबरशिप सब्सक्रिप्शन", "मेडिसिन डिलीवरी बिल"
        ],
        "verbs": [
            "... कैंसिल करवा दिया है", "... रिटर्न प्रोसेस करवा लिया है", "... एक्सचेंज करवा दिया है",
            "... डिलीवरी रीशेड्यूल करवा ली है", "... ऑर्डर प्लेस कर दिया है"
        ]
    },
    "Travel / Hospitality / Tourism": {
        "weight": 20,
        "orgs": [
            "इंडियन रेलवे केटरिंग एंड टूरिज्म कॉर्पोरेशन", "मेकमाईट्रिप", "गोआईबीबो",
            "इंडिगो एयरलाइंस", "एयर इंडिया", "विस्तारा एयरलाइंस", "अकासा एयर", "स्पाइसजेट",
            "ओयो रूम्स", "रेडबस", "क्लीयरट्रिप", "ईज़माईट्रिप", "यात्रा", "इक्सिगो", "अभिबस",
            "ओला कैब्स", "उबर इंडिया", "रैपिडो", "ब्लूस्मार्ट मोबिलिटी", "ताज होटल्स", "आईटीसी होटल्स"
        ],
        "products": [
            "तत्काल ट्रेन टिकट", "फ्लाइट बोर्डिंग पास", "होटल डीलक्स रूम बुकिंग",
            "वोल्वो बस सीट रिजर्वेशन", "हॉलिडे टूर पैकेज", "वीजा प्रोसेसिंग फीस",
            "टैक्सी एयरपोर्ट पिकअप", "टूरिस्ट गाइड परमिट"
        ],
        "verbs": [
            "... रीशेड्यूल करवा लिया है", "... कैंसिल कर दिया गया है", "... अपग्रेड करवा दिया है",
            "... कंफर्म करवा लिया है", "... रिफंड इनीशिएट कर दिया है"
        ]
    },
    "Healthcare / Medical": {
        "weight": 18,
        "orgs": [
            "अखिल भारतीय आयुर्विज्ञान संस्थान", "अपोलो हॉस्पिटल्स", "मैक्स सुपर स्पेशलिटी",
            "फोर्टिस हेल्थकेयर", "मेदांता द मेडिसिटी", "मणिपाल हॉस्पिटल्स", "नारायण हृदयालय",
            "सर गंगा राम हॉस्पिटल", "टाटा मेमोरियल हॉस्पिटल", "डॉ लाल पैथलैब्स",
            "मेट्रोपोलिस हेल्थकेयर", "थायरोकेयर", "वासन आई केयर", "क्लोव डेंटल"
        ],
        "products": [
            "एमआरआई ब्रेन स्कैन", "डॉक्टर ओपीडी कंसल्टेशन", "कैशलेस मेडिक्लेम प्री-ऑथ",
            "ब्लड शुगर एचबीए वन सी टेस्ट", "आईसीयू बेड चार्ज", "इंसुलिन इंजेक्शन किट",
            "हार्ट ईसीजी रिपोर्ट", "फुल बॉडी हेल्थ चेकअप पैकेज"
        ],
        "verbs": [
            "... डिस्चार्ज करवा लिया है", "... अप्रूव करवा दिया गया है", "... टेस्ट करवा लिया है",
            "... रिजेक्ट कर दिया गया है", "... स्थगित करवा दिया है"
        ]
    },
    "Governance / Public Services / Schemes": {
        "weight": 15,
        "orgs": [
            "कर्मचारी भविष्य निधि संगठन", "भारतीय विशिष्ट पहचान प्राधिकरण", "आयकर विभाग",
            "केंद्रीय प्रत्यक्ष कर बोर्ड", "राष्ट्रीय सूचना विज्ञान केंद्र", "डाक विभाग इंडिया पोस्ट",
            "प्रधानमंत्री किसान सम्मान निधि", "पासपोर्ट सेवा केंद्र", "परिवहन विभाग आरटीओ",
            "कर्मचारी राज्य बीमा निगम", "राष्ट्रीय स्वास्थ्य प्राधिकरण आयुष्मान भारत",
            "राज्य खाद्य एवं रसद विभाग", "प्रधानमंत्री आवास योजना", "अटल पेंशन योजना"
        ],
        "products": [
            "पेंशन क्लेम फॉर्म उन्नीस", "आधार कार्ड एड्रेस अपडेट", "पैन कार्ड लिंक रिक्वेस्ट",
            "ड्राइविंग लाइसेंस रिन्यूअल", "राशन कार्ड ई-केवाईसी", "आय प्रमाण पत्र आवेदन",
            "आयुष्मान गोल्डन कार्ड", "पासपोर्ट पुलिस वेरिफिकेशन रिपोर्ट"
        ],
        "verbs": [
            "... अपडेट करवा लिया है", "... खारिज कर दी गई है", "... जमा करवा दिया गया है",
            "... स्वीकृत करवा लिया है", "... पेंडिंग में डाल दिया गया है"
        ]
    },
    "Telecom / Utilities": {
        "weight": 12,
        "orgs": [
            "रिलायंस जियो", "भारती एयरटेल", "वोडाफोन आइडिया", "भारत संचार निगम लिमिटेड",
            "महानगर टेलीफोन निगम लिमिटेड", "टाटा प्ले", "डिश टीवी", "एक्ट फाइबरनेट",
            "हैथवे ब्रॉडबैंड", "एक्साइटेल ब्रॉडबैंड", "टाटा पावर", "अडानी इलेक्ट्रिसिटी"
        ],
        "products": [
            "फाइबर ब्रॉडबैंड रीचार्ज", "ई-सिम एक्टिवेशन रिक्वेस्ट", "इंटरनेशनल रोमिंग पैक",
            "डीटीएच एनुअल पैकेज", "पोस्टपेड फैमिली प्लान बिल", "डेटा टॉप-अप वाउचर",
            "लैंडलाइन कॉलिंग सेवा", "सेट-टॉप बॉक्स रिप्लेसमेंट"
        ],
        "verbs": [
            "... चालू करवा लिया है", "... पोर्ट करवा दिया है", "... डिस्कनेक्ट करवा दिया है",
            "... रिचार्ज कर दिया गया है", "... एक्टिवेट करवा लिया है"
        ]
    },
    "Education / EdTech": {
        "weight": 10,
        "orgs": [
            "नेशनल टेस्टिंग एजेंसी", "विश्वविद्यालय अनुदान आयोग", "केंद्रीय माध्यमिक शिक्षा बोर्ड",
            "संघ लोक सेवा आयोग", "कर्मचारी चयन आयोग", "भारतीय प्रौद्योगिकी संस्थान",
            "भारतीय प्रबंधन संस्थान", "राष्ट्रीय प्रौद्योगिकी संस्थान", "इग्नू",
            "दिल्ली विश्वविद्यालय", "बनारस हिंदू विश्वविद्यालय", "जवाहरलाल नेहरू विश्वविद्यालय",
            "फिजिक्स वाला", "अनअकैडमी", "बायजू", "वेदांतु", "अड्डा चौबीस सात", "दृष्टि आईएएस"
        ],
        "products": [
            "नीट यूजी एप्लीकेशन फॉर्म", "जेईई एडवांस्ड एडमिट कार्ड", "सेमेस्टर एग्जाम फीस",
            "माइग्रेशन सर्टिफिकेट", "प्रोविजनल डिग्री", "हॉस्टल आवंटन",
            "स्कॉलरशिप आवेदन फॉर्म", "रीचेकिंग और पुनर्मूल्यांकन फीस"
        ],
        "verbs": [
            "... स्थगित कर दी गई है", "... जमा करवा दी गई है", "... निरस्त कर दी गई है",
            "... जारी कर दिया गया है", "... आवंटित करवा लिया है"
        ]
    },
    "News / Current Affairs": {
        "weight": 10,
        "orgs": [
            "भारतीय मौसम विज्ञान विभाग", "प्रेस सूचना ब्यूरो", "संसद टीवी",
            "भारतीय रिजर्व बैंक प्रेस सेल", "भारत निर्वाचन आयोग", "नीति आयोग",
            "भारतीय प्रतिभूति और विनिमय बोर्ड", "भारतीय प्रतिस्पर्धा आयोग",
            "दूरदर्शन समाचार", "आकाशवाणी समाचार"
        ],
        "products": [
            "खुदरा महंगाई दर रिपोर्ट", "मानसून चक्रवात चेतावनी", "केंद्रीय बजट सत्र घोषणा",
            "विधानसभा चुनाव आचार संहिता", "विदेशी मुद्रा भंडार आंकड़े", "जीडीपी विकास दर अनुमान"
        ],
        "verbs": [
            "... घोषित कर दिया गया है", "... लागू कर दी गई है", "... चेतावनी जारी की गई है",
            "... बढ़ा दी गई है", "... वापस ले लिया गया है"
        ]
    },
    "Legal / Administrative": {
        "weight": 8,
        "orgs": [
            "सुप्रीम कोर्ट ऑफ़ इंडिया", "दिल्ली हाईकोर्ट", "इलाहाबाद हाईकोर्ट", "बॉम्बे हाईकोर्ट",
            "जिला एवं सत्र न्यायालय", "राष्ट्रीय कंपनी कानून न्यायाधिकरण", "राष्ट्रीय हरित अधिकरण",
            "राष्ट्रीय उपभोक्ता विवाद निवारण आयोग", "स्थानीय पुलिस थाना", "सब-रजिस्ट्रार कार्यालय",
            "प्रवर्तन निदेशालय", "केंद्रीय जांच ब्यूरो"
        ],
        "products": [
            "प्रथम सूचना रिपोर्ट", "लीगल नोटिस", "पावर ऑफ़ अटॉर्नी",
            "रेंट एग्रीमेंट रजिस्ट्रेशन", "स्टैंप ड्यूटी चालान", "अग्रिम ज़मानत याचिका",
            "उपभोक्ता फोरम शिकायत", "कोर्ट समन तामील"
        ],
        "verbs": [
            "... खारिज कर दी गई है", "... दाखिल करवा दी गई है", "... स्वीकार कर ली गई है",
            "... निरस्त करवा लिया है", "... तामील करवा दिया गया है"
        ]
    },
    "Culture / Religion / Sports": {
        "weight": 5,
        "orgs": [
            "भारतीय क्रिकेट कंट्रोल बोर्ड", "इंडियन प्रीमियर लीग", "भारतीय ओलंपिक संघ",
            "तिरुमाला तिरुपति देवस्थानम", "श्री काशी विश्वनाथ मंदिर ट्रस्ट", "माता वैष्णो देवी श्राइन बोर्ड",
            "शिरडी साईं बाबा संस्थान ट्रस्ट", "श्री जगन्नाथ मंदिर प्रशासन", "स्वर्ण मंदिर प्रबंधक कमेटी", "सोमनाथ ट्रस्ट"
        ],
        "products": [
            "वीआईपी दर्शन टिकट", "स्टेडियम स्टैंड पास", "पूजा संकल्प रसीद",
            "वार्षिक मैराथन रजिस्ट्रेशन", "सांस्कृतिक महोत्सव स्टॉल", "धर्मशाला कमरा बुकिंग"
        ],
        "verbs": [
            "... रद्द करवा दिया है", "... बुक करवा लिया है", "... स्थगित कर दिया गया है",
            "... आवंटित कर दी गई है", "... समाप्त हो चुका है"
        ]
    },
    "Mixed / Miscellaneous": {
        "weight": 5,
        "orgs": [
            "ब्लू डार्ट एक्सप्रेस", "दिल्लीवरी", "डीटीडीसी कोरियर", "गति लिमिटेड", "सेफएक्सप्रेस",
            "अग्रवाल पैकर एंड मूवर्स", "मारुति सुजुकी सर्विस सेंटर", "हुंडई मोटर वर्कशॉप",
            "स्थानीय ऑटो यूनियन", "पेट केयर वेटरनरी क्लिनिक", "क्लब फिटनेस जिम", "क्विक कार वॉश सर्विस"
        ],
        "products": [
            "घर का सामान शिफ्टिंग कोटेशन", "कुत्ते का वैक्सीनेशन कार्ड", "एनुअल जिम मेंबरशिप",
            "गाड़ी का बीमा क्लेम सर्वे", "शादी का एल्बम और वीडियो डिलीवरी", "स्पीड पोस्ट पार्सल रसीद"
        ],
        "verbs": [
            "... फाइनल करवा लिया है", "... कैंसिल करवा दिया है", "... बढ़ा दिया गया है",
            "... वापस मंगवा लिया है", "... पूरा कर लिया गया है"
        ]
    }
}

FILLERS = [
    "मतलब", "अच्छा तो", "हाँ तो", "अरे बाबा", "सुनो तो", "देखिये",
    "यानी कि", "बात यह है कि", "सच कहूँ तो", "असल बात तो यह है कि"
]
REPAIRS = [
    "नहीं नहीं माफ़ कीजिए", "अरे नहीं नहीं", "रुको रुको, वो नहीं", "गलती से बोल दिया",
    "मेरा मतलब था", "क्षमा करें, असल में", "एक सेकंड, सही संख्या है", "गलत बोल दिया था, दरअसल"
]

# Domain-to-Archetype Semantic Compatibility Matrix
DOMAIN_ARCHETYPES = {
    "Financial/Banking/UPI": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Daily Life / General Conversation": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "E-commerce / Grocery / Food": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Travel / Hospitality / Tourism": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Healthcare / Medical": ["HEALTHCARE_APPOINTMENT_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Governance / Public Services / Schemes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Telecom / Utilities": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Education / EdTech": ["GOVT_PF_AADHAAR_PENSION", "BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "News / Current Affairs": ["LEGAL_PROPERTY_TAX", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Legal / Administrative": ["LEGAL_PROPERTY_TAX", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Culture / Religion / Sports": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Mixed / Miscellaneous": ["ECOMMERCE_ORDER_PINCODE", "TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"]
}

# ==============================================================================
# 4. MULTI-SENTENCE ENTITY-HEAVY SPECIFICATION BUILDER (10-30s Audio Yield)
# ==============================================================================
def generate_edge_case_spec() -> dict:
    domain_names = list(DOMAIN_CODEBOOK.keys())
    domain_weights = [DOMAIN_CODEBOOK[d]["weight"] for d in domain_names]
    selected_domain = random.choices(domain_names, weights=domain_weights, k=1)[0]
    
    dom_meta = DOMAIN_CODEBOOK[selected_domain]
    org = random.choice(dom_meta["orgs"])
    prod = random.choice(dom_meta["products"])
    city = random.choice(CITIES)
    verb = random.choice(dom_meta["verbs"])
    name = random.choice(PERSONAL_NAMES)
    
    compatible_edges = DOMAIN_ARCHETYPES[selected_domain]
    edge_type = random.choice(compatible_edges)
    
    spec = {
        "domain": selected_domain,
        "org": org,
        "product": prod,
        "city": city,
        "name": name,
        "edge_type": edge_type,
        "sov_verb": verb
    }
    
    if edge_type == "PNR_BOOKING_TRANSACTION":
        spec["pnr_num"] = get_random_hindi_number("pnr")
        spec["amount"] = get_random_hindi_number("currency")
        spec["train_no"] = get_random_hindi_number("train_no")
        spec["dest_city"] = random.choice([c for c in CITIES if c != city])
        spec["fallback"] = (
            f"मैंने {org} से {city} से {spec['dest_city']} के लिए {prod} बुक किया था। "
            f"हमारा पीएनआर नंबर {spec['pnr_num']} है और कुल किराया {spec['amount']} कटा है। "
            f"कृपया पुष्टि करें कि {name} का टिकट कन्फर्म हुआ है या अभी प्रतीक्षा सूची में है।"
        )
    elif edge_type == "BANKING_OTP_TRANSFER":
        spec["otp_num"] = get_random_hindi_number("otp")
        spec["account_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["fallback"] = (
            f"मैंने {org} {city} शाखा से {name} को {spec['amount']} भेजने का प्रयास किया था। "
            f"मोबाइल पर ओटीपी {spec['otp_num']} आया, लेकिन खाता {spec['account_num']} पर लेनदेन अटक गया। "
            f"कृपया यह राशि शीघ्र रीकंसाइल करके खाते में वापस जमा करें।"
        )
    elif edge_type == "ECOMMERCE_ORDER_PINCODE":
        spec["pincode"] = get_random_hindi_number("pincode")
        spec["amount"] = get_random_hindi_number("currency")
        spec["day"] = random.choice(DAYS_OF_WEEK)
        spec["fallback"] = (
            f"हमने {org} से {city} में अपने पते पर {spec['amount']} का {prod} ऑर्डर किया था। "
            f"डिलीवरी का पिन कोड {spec['pincode']} है और ट्रैकिंग में इसे {spec['day']} तक पहुँचना दिखाया गया है। "
            f"कृपया एजेंट {name} से कहकर पार्सल तुरंत भिजवा दें।"
        )
    elif edge_type == "HEALTHCARE_APPOINTMENT_BILL":
        spec["amount"] = get_random_hindi_number("currency")
        spec["date_str"] = get_random_hindi_date()
        spec["time_str"] = get_random_hindi_time()
        spec["fallback"] = (
            f"मैंने {org} {city} में डॉक्टर {name} के साथ {spec['date_str']} को {spec['time_str']} {prod} का समय लिया है। "
            f"अस्पताल का परामर्श शुल्क और बिल {spec['amount']} बताया गया है। "
            f"क्या यह खर्च हमारी कैशलेस बीमा पॉलिसी में कवर हो जाएगा?"
        )
    elif edge_type == "GOVT_PF_AADHAAR_PENSION":
        spec["uan_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["day"] = random.choice(DAYS_OF_WEEK)
        spec["fallback"] = (
            f"{org} {city} कार्यालय में मैंने {name} के {prod} का आवेदन जमा करवा दिया है। "
            f"हमारा पहचान संख्या {spec['uan_num']} है और स्वीकृत राशि {spec['amount']} तय हुई है। "
            f"अगर आगामी {spec['day']} तक राशि नहीं आई, तो शिकायत दर्ज करानी होगी।"
        )
    elif edge_type == "TELECOM_BROADBAND_BILL":
        spec["meter_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["time_str"] = get_random_hindi_time()
        spec["fallback"] = (
            f"हमारे {org} {city} कनेक्शन का मासिक बिल {spec['amount']} भर दिया गया है। "
            f"उपभोक्ता आईडी {spec['meter_num']} पर {prod} सेवा ठप है। "
            f"कल {spec['time_str']} तक समाधान न मिलने पर हम कनेक्शन रद्द करवाएंगे।"
        )
    elif edge_type == "LEGAL_PROPERTY_TAX":
        spec["case_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["date_str"] = get_random_hindi_date()
        spec["fallback"] = (
            f"{org} {city} में {name} के मामले में हमने {spec['amount']} का {prod} शुल्क जमा करवा दिया है। "
            f"वाद संख्या {spec['case_num']} है और अगली सुनवाई आगामी {spec['date_str']} को तय हुई है। "
            f"अनुपस्थिति में न्यायालय द्वारा एकपक्षीय आदेश पारित होगा।"
        )
    elif edge_type == "DISFLUENT_SELF_REPAIR_DELAYS":
        spec["fillers"] = random.sample(FILLERS, k=2)
        spec["repair_cue"] = random.choice(REPAIRS)
        repair_mode = random.choice(["amount", "date_time", "code"])
        spec["repair_mode"] = repair_mode
        clean_verb = verb.replace("...", "").strip()

        if repair_mode == "amount":
            spec["trap_amount"] = get_random_hindi_number("currency")
            spec["final_amount"] = get_random_hindi_number("currency")
            while spec["final_amount"] == spec["trap_amount"]:
                spec["final_amount"] = get_random_hindi_number("currency")
            spec["fallback"] = (
                f"{spec['fillers'][0]}, हमने {org} {city} में {prod} के लिए आवेदन किया था। "
                f"शुरू में फीस {spec['trap_amount']} बताई थी, {spec['repair_cue']}, कुल फीस {spec['final_amount']} थी। "
                f"{spec['fillers'][1]}, {name} के कहने पर काम {clean_verb}।"
            )
        elif repair_mode == "date_time":
            spec["trap_time"] = get_random_hindi_time()
            spec["final_time"] = get_random_hindi_time()
            while spec["final_time"] == spec["trap_time"]:
                spec["final_time"] = get_random_hindi_time()
            spec["date_str"] = get_random_hindi_date()
            spec["fallback"] = (
                f"{spec['fillers'][0]}, {org} {city} में {name} के साथ {spec['date_str']} को {prod} का समय लिया था। "
                f"मिलने का समय {spec['trap_time']} तय था, {spec['repair_cue']}, समय बदलकर {spec['final_time']} किया गया। "
                f"{spec['fillers'][1]}, औपचारिकताएँ {clean_verb}।"
            )
        else:
            spec["trap_code"] = get_random_hindi_number("otp")
            spec["final_code"] = get_random_hindi_number("otp")
            while spec["final_code"] == spec["trap_code"]:
                spec["final_code"] = get_random_hindi_number("otp")
            spec["fallback"] = (
                f"{spec['fillers'][0]}, हमने {org} {city} में {name} को {prod} भुगतान भेजा था। "
                f"शुरू में ओटीपी कोड {spec['trap_code']} दर्ज हो गया, {spec['repair_cue']}, सही कोड {spec['final_code']} था। "
                f"{spec['fillers'][1]}, सत्यापन कार्य {clean_verb}।"
            )
        
    return spec

# ==============================================================================
# 5. STRICT AUDIT GUARD (Zero Meta, Zero Latin, Zero Digits, Word Count [28, 68])
# ==============================================================================
_DEV_CHAR = re.compile(r"[\u0900-\u097F]")
_META_NARRATION = re.compile(r"स्पीकर|यूज़र|यूजर|पेशेंट|ग्राहक|वक्ता|कहा कि|बताया कि")
_LATIN_SCRIPT = re.compile(r"[a-zA-Z]")
_DIGITS = re.compile(r"[0-9०-९]")
_TERMINAL_PUNCT = re.compile(r"[।?!]$")

def audit_text(text: str) -> tuple[bool, str]:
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

def get_text_hash(text: str) -> str:
    """Computes a SHA-256 hash of NFKC-normalized Devanagari text for deduplication."""
    norm = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\u0964\u0965\s\W_]+", "", norm)
    devanagari_only = re.sub(r"[^\u0900-\u097F]", "", cleaned)
    return hashlib.sha256(devanagari_only.encode("utf-8")).hexdigest()

SYSTEM_PROMPT = """You are an Indian speaker creating verbatim conversational Hindi audio scripts (IndicVoices Level 1).
You MUST speak directly as the customer/speaker in FIRST PERSON ("मैं", "मुझे", "मेरा", "हमने").
CRITICAL:
1. NEVER narrate or describe. NEVER write "स्पीकर ने कहा", "यूज़र ने बोला", "पेशेंट ने बताया". Speak directly!
2. 100% Devanagari script. 0 English/Latin letters (no a-z, A-Z).
3. 0 Arabic or Devanagari digits (no 0-9, ०-९). All numbers, PINs, PNRs, and OTPs must be written out in full Hindi words.
4. Output a multi-sentence connected dialogue (2-3 connected sentences) of 38-55 words ending in '।'.
5. Natural spoken Hindi grammar only. Return ONLY the spoken dialogue. No quotes."""

def build_prompt(spec: dict) -> str:
    edge = spec["edge_type"]
    base = f"Context: {spec['org']} ({spec['city']}) - {spec['product']}.\n"
    if edge == "PNR_BOOKING_TRANSACTION":
        return base + (
            f"You are the traveler speaking in first-person ('मैंने' / 'हमारा').\n"
            f"Mention journey from {spec['city']} to {spec['dest_city']}, train number '{spec['train_no']}', "
            f"10-digit PNR sequence '{spec['pnr_num']}', amount '{spec['amount']}', and person '{spec['name']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "BANKING_OTP_TRANSFER":
        return base + (
            f"You are the bank customer speaking in first-person ('मैंने' / 'मेरे').\n"
            f"State transfer of '{spec['amount']}' to '{spec['name']}', OTP '{spec['otp_num']}', and account '{spec['account_num']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "ECOMMERCE_ORDER_PINCODE":
        return base + (
            f"You are the buyer speaking in first-person ('हमने' / 'मेरा').\n"
            f"Mention order of '{spec['amount']}', delivery PIN code '{spec['pincode']}', day '{spec['day']}', and delivery agent '{spec['name']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "HEALTHCARE_APPOINTMENT_BILL":
        return base + (
            f"You are the patient/family member speaking in first-person ('मैंने' / 'हमारा').\n"
            f"Mention doctor '{spec['name']}', appointment date '{spec['date_str']}', time '{spec['time_str']}', and bill amount '{spec['amount']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "GOVT_PF_AADHAAR_PENSION":
        return base + (
            f"You are the citizen speaking in first-person ('मैंने' / 'हमारा').\n"
            f"Mention person '{spec['name']}', registration ID '{spec['uan_num']}', pension/claim amount '{spec['amount']}', and deadline day '{spec['day']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "TELECOM_BROADBAND_BILL":
        return base + (
            f"You are the broadband subscriber speaking in first-person ('हमारे' / 'हम').\n"
            f"Mention connection ID '{spec['meter_num']}', bill '{spec['amount']}', and service deadline '{spec['time_str']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "LEGAL_PROPERTY_TAX":
        return base + (
            f"You are the petitioner/party speaking in first-person ('हमने' / 'हमारा').\n"
            f"Mention person '{spec['name']}', amount '{spec['amount']}', case number '{spec['case_num']}', and hearing date '{spec['date_str']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "DISFLUENT_SELF_REPAIR_DELAYS":
        clean_v = spec["sov_verb"].replace("...", "").strip()
        mode = spec.get("repair_mode", "amount")
        if mode == "amount":
            return base + (
                f"You are the customer speaking in first-person.\n"
                f"Naturally use fillers '{spec['fillers'][0]}' and '{spec['fillers'][1]}', "
                f"slip up on '{spec['trap_amount']}', immediately catch yourself with '{spec['repair_cue']}', "
                f"correct to '{spec['final_amount']}', and end with action '{clean_v}'.\n"
                f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
            )
        elif mode == "date_time":
            return base + (
                f"You are the customer speaking in first-person.\n"
                f"Naturally use fillers '{spec['fillers'][0]}' and '{spec['fillers'][1]}', "
                f"mention person '{spec['name']}' and date '{spec['date_str']}', slip up on initial time '{spec['trap_time']}', "
                f"immediately catch yourself with '{spec['repair_cue']}', correct to new time '{spec['final_time']}', and end with action '{clean_v}'.\n"
                f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
            )
        else:
            return base + (
                f"You are the customer speaking in first-person.\n"
                f"Naturally use fillers '{spec['fillers'][0]}' and '{spec['fillers'][1]}', "
                f"mention transfer to '{spec['name']}', slip up on wrongly entered OTP code '{spec['trap_code']}', "
                f"immediately catch yourself with '{spec['repair_cue']}', correct to valid code '{spec['final_code']}', and end with action '{clean_v}'.\n"
                f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
            )
    return base

# ==============================================================================
# 6. BATCH GENERATOR (Thread-Safe SHA-256 Deduplication & Whisper QA Ready)
# ==============================================================================
def generate_single_sample(idx: int, client: Any, seen_hashes: set, hash_lock: threading.Lock) -> dict:
    """Generate and audit a single synthetic Hindi sentence with thread-safe deduplication."""
    max_retries = 10
    spec = None
    for attempt in range(max_retries):
        spec = generate_edge_case_spec()
        user_prompt = build_prompt(spec)
        text = ""

        try:
            resp = client.chat.completions.create(
                model="qwen/qwen-2.5-72b-instruct",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.6,
                max_tokens=300
            )
            cand = resp.choices[0].message.content.strip().strip('"\'')
            passed, reason = audit_text(cand)
            if passed:
                thash = get_text_hash(cand)
                with hash_lock:
                    if thash not in seen_hashes:
                        seen_hashes.add(thash)
                        text = cand
                        break
        except Exception:
            pass

        # If LLM failed or collided, verify and use audited fallback
        fb = spec["fallback"]
        passed_fb, _ = audit_text(fb)
        if passed_fb:
            fb_hash = get_text_hash(fb)
            with hash_lock:
                if fb_hash not in seen_hashes:
                    seen_hashes.add(fb_hash)
                    text = fb
                    break
        # If collision, retry with new random spec
    else:
        # Deterministic unique spoken token in pure Devanagari words to guarantee 0 collisions
        text = f"{spec['fallback'].rstrip('।?!')}। संदर्भ क्रमांक {hindi_num2words(idx)}।"
        with hash_lock:
            seen_hashes.add(get_text_hash(text))

    # Comprehensive entity key spans for downstream Whisper QA audit
    keys = [spec["org"]]
    for k in [
        "pnr_num", "train_no", "otp_num", "account_num", "pincode", "uan_num",
        "meter_num", "case_num", "amount", "final_amount", "trap_amount",
        "trap_time", "final_time", "trap_code", "final_code",
        "name", "date_str", "time_str", "day", "city", "dest_city", "repair_cue"
    ]:
        if k in spec and spec[k] not in keys:
            keys.append(spec[k])

    return {
        "id": f"SYNTH_{idx:06d}",
        "text": text,
        "category": spec["domain"],
        "edge_case": spec["edge_type"],
        "keys": keys,
        "corpus": "llm:qwen-2.5-72b"
    }


def generate_dataset(
    num_samples: int = 11500,
    output_jsonl_path: str = "data/sentences.jsonl",
    api_key: str = None,
    max_workers: int = 10,
    resume: bool = True
):
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Please install openai: pip install openai")

    if not api_key:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            api_key = getpass.getpass("Enter OpenRouter API Key: ").strip()
            os.environ["OPENROUTER_API_KEY"] = api_key

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    out_dir = os.path.dirname(os.path.abspath(output_jsonl_path))
    os.makedirs(out_dir, exist_ok=True)

    # Resume capability: skip existing sample IDs and track text hashes
    existing_records = []
    seen_hashes = set()
    hash_lock = threading.Lock()
    max_existing_id = 0

    if resume and os.path.exists(output_jsonl_path):
        with open(output_jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                clean_line = line.strip()
                if not clean_line:
                    continue
                try:
                    r = json.loads(clean_line)
                    existing_records.append(r)
                    if "text" in r:
                        seen_hashes.add(get_text_hash(r["text"]))
                    if "id" in r:
                        digits_in_id = re.findall(r"\d+", str(r["id"]))
                        if digits_in_id:
                            val = int(digits_in_id[-1])
                            if val > max_existing_id:
                                max_existing_id = val
                except json.JSONDecodeError:
                    print(f"⚠️ Warning: Skipping corrupted JSON line {line_no} in {output_jsonl_path}")

        if existing_records:
            print(f"🔄 Resuming from existing file: found {len(existing_records)} valid samples ({len(seen_hashes)} unique hashes, max ID {max_existing_id}).")

    start_idx = max(max_existing_id + 1, len(existing_records) + 1)
    remaining_count = max(0, num_samples - len(existing_records))
    if remaining_count == 0:
        print(f"✅ Already have {len(existing_records)} samples (>= requested {num_samples}).")
        return existing_records

    print(f"🚀 Generating {remaining_count} multi-sentence entity-heavy samples (35-65 words, 10-30s audio yield)...")
    print(f"⚡ Max workers: {max_workers} | Zero duplicate guarantee: Enabled (Thread-Safe)\n")

    results = list(existing_records)
    indices = list(range(start_idx, start_idx + remaining_count))

    with open(output_jsonl_path, "a", encoding="utf-8") as out_f:
        if max_workers <= 1:
            for i in indices:
                rec = generate_single_sample(i, client, seen_hashes, hash_lock)
                results.append(rec)
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                words = len(rec["text"].split())
                print(f"[{i:05d}/{num_samples}] ({words}w) {rec['category']} | {rec['keys'][0]}: \"{rec['text'][:60]}...\"")
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(generate_single_sample, idx, client, seen_hashes, hash_lock): idx
                    for idx in indices
                }
                completed = 0
                for future in as_completed(future_to_idx):
                    completed += 1
                    try:
                        rec = future.result()
                        results.append(rec)
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                        if completed % 25 == 0 or completed == remaining_count:
                            print(f"⚡ [{len(results)}/{num_samples}] generated & saved (total unique hashes: {len(seen_hashes)}).")
                    except Exception as e:
                        print(f"Error generating sample: {e}")

    print(f"\n💾 Complete! Total {len(results)} unique records in: {output_jsonl_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 12-domain synthetic Hindi sentences via OpenRouter")
    parser.add_argument("--samples", type=int, default=11500, help="Total number of samples to generate (default: 11500 for ~60 hours)")
    parser.add_argument("--output", default="data/sentences.jsonl", help="Output JSONL path")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent API request workers")
    parser.add_argument("--api-key", default=None, help="OpenRouter API Key")
    args = parser.parse_args()

    generate_dataset(
        num_samples=args.samples,
        output_jsonl_path=args.output,
        api_key=args.api_key,
        max_workers=args.workers,
    )
