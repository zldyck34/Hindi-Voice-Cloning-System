"""
Pipeline 1: 12-Domain Scaled Synthetic Hindi Codebook & Text Generator
Inter IIT Tech Meet 15.0 - Sarvam AI Speech-to-Speech Translation (Part A)

Generates verbatim Hindi speech transcripts following IndicVoices Level 1:
- 100% Devanagari script (0 Latin/English letters, 0 Arabic digits).
- Conversational disfluencies, fillers, self-corrections, and SOV verb delays.
- Exactly matches the 12-domain distribution requested by your team (200h master plan -> 80h synthetic split).
- Outputs JSONL ready for Mr-Meeseks (OmniVoice + Whisper Large-v3 QA).
"""

import os
import re
import json
import random
import getpass
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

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

def get_random_hindi_number(mode="currency") -> str:
    if mode == "currency":
        choice = random.choice(["simple_lakh", "simple_thousand", "fraction", "crore"])
        if choice == "simple_lakh":
            return f"{hindi_num2words(random.randint(1, 99))} लाख रुपये"
        elif choice == "simple_thousand":
            return f"{hindi_num2words(random.randint(1, 99))} हज़ार रुपये"
        elif choice == "fraction":
            fraction_prefix = random.choice(["सवा", "डेढ़", "ढाई", "पौने दो", "पौने तीन", "साढ़े तीन", "साढ़े चार"])
            unit = random.choice(["लाख", "करोड़", "हज़ार"])
            return f"{fraction_prefix} {unit} रुपये"
        else:
            return f"{hindi_num2words(random.randint(1, 20))} करोड़ रुपये"
    elif mode == "digits":
        digits = "".join([str(random.randint(0, 9)) for _ in range(random.choice([8, 10, 12]))])
        return " ".join(HINDI_0_TO_99[int(d)] for d in digits)
    return f"{hindi_num2words(random.randint(10, 999))}"

# ==============================================================================
# 2. PAN-INDIAN GAZETTEERS (Geography, Names, Calendar & Clock)
# ==============================================================================
CITIES = [
    "तिरुवनंतपुरम", "विशाखापत्तनम", "कोयंबटूर", "मुज़फ़्फ़रपुर", "वाराणसी",
    "गोरखपुर", "चंडीगढ़", "अहमदाबाद", "भोपाल", "भुवनेश्वर",
    "गुवाहाटी", "सूरत", "इंदौर", "राजकोट", "जोधपुर",
    "अमृतसर", "रांची", "देहरादून", "श्रीनगर", "मैसूर",
    "लखनऊ", "पटना", "नागपुर", "वडोदरा", "लुधियाना"
]

PERSONAL_NAMES = [
    "राजेश शर्मा", "प्रिया वर्मा", "अमित पटेल", "सुनीता राव", "विक्रम सिंह",
    "नेहा गुप्ता", "सुरेश कुमार", "अंजलि मेहता", "दीपक जोशी", "पूजा रेड्डी",
    "कार्तिक सुब्रह्मण्यम", "ऋतु चटर्जी", "मनोज तिवारी", "कविता नायर", "संदीप यादव",
    "श्वेता कुलकर्णी", "राहुल बनर्जी", "दिव्या देशमुख", "आनंद श्रीवास्तव", "मीनाक्षी अय्यर"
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
    return f"{HINDI_0_TO_99[day]} {month}"

def get_random_hindi_time() -> str:
    return random.choice(TIMES_OF_DAY)

# ==============================================================================
# 3. MASTER 12-DOMAIN CODEBOOK (Weighted by teammate's exact breakdown)
# ==============================================================================
DOMAIN_CODEBOOK = {
    "Financial/Banking/UPI": {
        "weight": 35,
        "orgs": [
            "स्टेट बैंक ऑफ़ इंडिया", "पंजाब नेशनल बैंक", "एचडीएफसी बैंक", "आईसीआईसीआई बैंक",
            "बैंक ऑफ़ बड़ौदा", "कोटक महिंद्रा बैंक", "एक्सिस बैंक", "केनरा बैंक",
            "नेशनल पेमेंट्स कॉर्पोरेशन ऑफ़ इंडिया", "रिज़र्व बैंक ऑफ़ इंडिया", "पेटीएम पेमेंट्स बैंक",
            "फोनपे", "गूगल पे", "भारतपे", "क्रेड", "मुथूट फाइनेंस", "बजाज फिनसर्व"
        ],
        "products": [
            "फिक्स्ड डिपॉजिट", "रिकरिंग डिपॉजिट", "डीमैट अकाउंट", "किसान क्रेडिट कार्ड",
            "गृह ऋण", "म्यूचुअल फंड एसआईपी", "यूपीआई ऑटोपे", "क्रेडिट कार्ड बिल",
            "चेक बुक रिक्वेस्ट", "नेट बैंकिंग पासवर्ड", "ओवरड्राफ्ट सुविधा", "आरटीजीएस ट्रांसफर"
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
            "इंद्रप्रस्थ गैस लिमिटेड", "स्थानीय किराना भंडार", "हाउसिंग सोसाइटी कार्यालय"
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
            "फ्लिपकार्ट", "अमेज़न इंडिया", "ब्लिंकइट", "ज़ेप्टो", "स्विगी इंस्टामार्ट",
            "ज़ोमैटो", "मीशो", "मिंत्रा", "टाटा वनएमजी", "बिगबास्केट", "नायका"
        ],
        "products": [
            "रिफंड रिक्वेस्ट", "डिलीवरी स्लॉट", "रिटर्न पिकअप", "कैश ऑन डिलीवरी ऑर्डर",
            "स्मार्टवॉच पार्सल", "डिस्काउंट कूपन कोड", "क्षतिग्रस्त सामान का रिप्लेसमेंट",
            "ऑर्डर कैंसलेशन", "सुपरफास्ट ग्रोसरी डिलीवरी"
        ],
        "verbs": [
            "... वापस भिजवा दिया है", "... कैंसिल करवा लिया है", "... एक्सचेंज में डाल दिया है",
            "... डिलीवर कर दिया गया है", "... रिजेक्ट कर दिया गया है"
        ]
    },
    "Government / Public Services": {
        "weight": 20,
        "orgs": [
            "भारतीय विशिष्ट पहचान प्राधिकरण", "कर्मचारी भविष्य निधि संगठन", "आयकर विभाग",
            "पासपोर्ट सेवा केंद्र", "कर्मचारी राज्य बीमा निगम", "भारतीय डाक विभाग",
            "राष्ट्रीय राजमार्ग प्राधिकरण", "दिल्ली विकास प्राधिकरण"
        ],
        "products": [
            "आधार कार्ड बायोमेट्रिक अपडेट", "पीएफ निकासी क्लेम", "पैन कार्ड सुधार",
            "ड्राइविंग लाइसेंस नवीनीकरण", "राशन कार्ड ट्रांसफर", "वृद्धावस्था पेंशन",
            "संपत्ति कर चालान", "किसान सम्मान निधि किस्त", "निवास प्रमाण पत्र"
        ],
        "verbs": [
            "... खारिज कर दिया गया है", "... अनुमोदित कर दिया गया है", "... लंबित रखा गया है",
            "... निरस्त कर दिया गया है", "... नवीनीकृत करवा लिया है"
        ]
    },
    "Travel / Transport": {
        "weight": 20,
        "orgs": [
            "भारतीय रेलवे", "आईआरसीटीसी", "इंडिगो एयरलाइंस", "एयर इंडिया",
            "स्पाइसजेट", "ओला कैब्स", "उबर इंडिया", "रेडबस", "दिल्ली मेट्रो रेल कॉर्पोरेशन"
        ],
        "products": [
            "तत्काल ट्रेन टिकट", "बोर्डिंग पास", "फ्लाइट रीशेड्यूलिंग", "वेटिंग लिस्ट कन्फर्मेशन",
            "अतिरिक्त सामान शुल्क", "कैब पिकअप लोकेशन", "टूर पैकेज बुकिंग",
            "मेट्रो स्मार्ट कार्ड रिचार्ज", "टोल प्लाजा फास्टैग"
        ],
        "verbs": [
            "... रद्द करवा लिया है", "... लेट कर दिया गया है", "... रीशेड्यूल करवा लिया है",
            "... छूट गई है", "... डायवर्ट कर दिया गया है"
        ]
    },
    "Healthcare": {
        "weight": 15,
        "orgs": [
            "अखिल भारतीय आयुर्विज्ञान संस्थान", "अपोलो हॉस्पिटल्स", "फोर्टिस हेल्थकेयर",
            "मेदांता द मेडिसिटी", "मैक्स सुपर स्पेशलिटी", "डॉ. लाल पैथलैब्स",
            "नेशनल हेल्थ अथॉरिटी"
        ],
        "products": [
            "ओपीडी रजिस्ट्रेशन पर्ची", "फुल बॉडी ब्लड टेस्ट", "एमआरआई स्कैन रिपोर्ट",
            "आपातकालीन आईसीयू बेड", "स्वास्थ्य बीमा कैशलेस क्लेम", "डॉक्टर परामर्श शुल्क",
            "मोतियाबिंद ऑपरेशन", "जेनेरिक दवाई का पर्चा", "डिस्चार्ज समरी"
        ],
        "verbs": [
            "... डिस्चार्ज कर दिया गया है", "... भर्ती करवा लिया गया है", "... पोस्टपोन कर दिया गया है",
            "... पास कर दिया गया है", "... रोक लिया गया है"
        ]
    },
    "Technology / Telecom": {
        "weight": 15,
        "orgs": [
            "रिलायंस जियो", "भारती एयरटेल", "वोडाफोन आइडिया", "भारत संचार निगम लिमिटेड",
            "सैमसंग इलेक्ट्रॉनिक्स", "शाओमी इंडिया", "गूगल इंडिया", "टाटा कंसल्टेंसी सर्विसेज"
        ],
        "products": [
            "फाइबर ब्रॉडबैंड कनेक्शन", "पोस्टपेड बिल प्लान", "इंटरनेशनल रोमिंग पैक",
            "सिम कार्ड पोर्टेबिलिटी", "वाई-फाई राउटर इंस्टॉलेशन", "स्क्रीन वारंटी क्लेम",
            "डेटा ओवरएज चार्ज", "क्लाउड स्टोरेज सब्सक्रिप्शन", "ई-सिम एक्टिवेशन"
        ],
        "verbs": [
            "... डिस्कनेक्ट करवा दिया है", "... पोर्ट करवा लिया है", "... एक्टिवेट कर दिया गया है",
            "... ब्लॉक करवा लिया है", "... अपग्रेड करवा लिया है"
        ]
    },
    "Education": {
        "weight": 12,
        "orgs": [
            "नेशनल टेस्टिंग एजेंसी", "दिल्ली विश्वविद्यालय", "भारतीय प्रौद्योगिकी संस्थान",
            "केंद्रीय माध्यमिक शिक्षा बोर्ड", "विश्वविद्यालय अनुदान आयोग", "इग्नू"
        ],
        "products": [
            "जेईई मेन प्रवेश पत्र", "नीट परीक्षा केंद्र", "सेमेस्टर फीस भुगतान",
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
            "भारतीय रिजर्व बैंक प्रेस सेल", "भारत निर्वाचन आयोग", "नीति आयोग"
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
            "सुप्रीम कोर्ट ऑफ़ इंडिया", "दिल्ली हाईकोर्ट", "जिला एवं सत्र न्यायालय",
            "राष्ट्रीय उपभोक्ता विवाद निवारण आयोग", "स्थानीय पुलिस थाना", "सब-रजिस्ट्रार कार्यालय"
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
            "भारतीय क्रिकेट कंट्रोल बोर्ड", "तिरुमाला तिरुपति देवस्थानम",
            "श्री काशी विश्वनाथ मंदिर ट्रस्ट", "वैष्णो देवी श्राइन बोर्ड", "इंडियन प्रीमियर लीग"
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
            "स्थानीय ऑटो यूनियन", "अग्रवाल पैकर एंड मूवर्स", "पेट केयर वेटरनरी क्लिनिक",
            "क्लब फिटनेस जिम", "क्विक कार वॉश सर्विस"
        ],
        "products": [
            "घर का सामान शिफ्टिंग कोटेशन", "कुत्ते का वैक्सीनेशन कार्ड", "एनुअल जिम मेंबरशिप",
            "गाड़ी का बीमा क्लेम सर्वे", "शादी का एल्बम और वीडियो डिलीवरी"
        ],
        "verbs": [
            "... फाइनल करवा लिया है", "... कैंसिल करवा दिया है", "... बढ़ा दिया गया है",
            "... वापस मंगवा लिया है", "... पूरा कर लिया गया है"
        ]
    }
}

FILLERS = ["मतलब", "अच्छा तो", "हाँ तो", "अरे बाबा", "सुनो तो", "देखिये"]
REPAIRS = ["नहीं नहीं माफ़ कीजिए", "अरे नहीं नहीं", "रुको रुको, वो नहीं", "गलती से बोल दिया", "मेरा मतलब था"]

# ==============================================================================
# 4. FIRST-PERSON SPECIFICATION BUILDER & DETERMINISTIC FAIL-SAFE
# ==============================================================================
def generate_edge_case_spec():
    domain_names = list(DOMAIN_CODEBOOK.keys())
    domain_weights = [DOMAIN_CODEBOOK[d]["weight"] for d in domain_names]
    selected_domain = random.choices(domain_names, weights=domain_weights, k=1)[0]
    
    dom_meta = DOMAIN_CODEBOOK[selected_domain]
    org = random.choice(dom_meta["orgs"])
    prod = random.choice(dom_meta["products"])
    city = random.choice(CITIES)
    verb = random.choice(dom_meta["verbs"])
    
    # 7 Comprehensive Archetypes covering 100% of Problem Statement §4 & §7 requirements
    edge_type = random.choice([
        "SELF_CORRECTION",
        "SOV_DELAY",
        "HIGH_DENSITY_NUMBERS",
        "DISFLUENT_FILLERS",
        "CONDITIONAL_NEGATION",
        "DATE_TIME_APPOINTMENT",
        "INQUIRY_QUESTION",
    ])
    
    spec = {
        "domain": selected_domain,
        "org": org,
        "product": prod,
        "city": city,
        "edge_type": edge_type,
        "sov_verb": verb
    }
    
    if edge_type == "SELF_CORRECTION":
        spec["trap_amount"] = get_random_hindi_number("currency")
        spec["repair_cue"] = random.choice(REPAIRS)
        spec["final_amount"] = get_random_hindi_number("currency")
        while spec["final_amount"] == spec["trap_amount"]:
            spec["final_amount"] = get_random_hindi_number("currency")
        spec["fallback"] = f"मैं {org} {city} में {spec['trap_amount']} का {prod} लेना चाहता था, {spec['repair_cue']}, मुझे {spec['final_amount']} का ही {prod} चाहिए।"
    elif edge_type == "HIGH_DENSITY_NUMBERS":
        spec["account_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["fallback"] = f"मैंने {org} {city} में {prod} के लिए खाता संख्या {spec['account_num']} पर {spec['amount']} का भुगतान कर दिया है।"
    elif edge_type == "DISFLUENT_FILLERS":
        spec["fillers"] = random.sample(FILLERS, k=2)
        spec["amount"] = get_random_hindi_number("currency")
        spec["fallback"] = f"{spec['fillers'][0]}, {org} {city} में {prod} पर {spec['amount']} का खर्च आएगा, {spec['fillers'][1]} यह काम आज ही पूरा करना होगा।"
    elif edge_type == "SOV_DELAY":
        spec["amount"] = get_random_hindi_number("currency")
        clean_verb = verb.replace("...", "").strip()
        spec["fallback"] = f"हमने {org} {city} से {spec['amount']} का {prod} लिया था, लेकिन अब उन्होंने उसे {clean_verb}।"
    elif edge_type == "CONDITIONAL_NEGATION":
        spec["day"] = random.choice(DAYS_OF_WEEK)
        spec["amount"] = get_random_hindi_number("currency")
        spec["fallback"] = f"अगर {spec['day']} तक {org} {city} से {spec['amount']} का रिफंड नहीं आया, तो मैं {prod} का नवीनीकरण नहीं करवाऊँगा।"
    elif edge_type == "DATE_TIME_APPOINTMENT":
        spec["name"] = random.choice(PERSONAL_NAMES)
        spec["date_str"] = get_random_hindi_date()
        spec["time_str"] = get_random_hindi_time()
        spec["fallback"] = f"मैंने {spec['name']} के साथ {org} {city} में {spec['date_str']} को {spec['time_str']} {prod} का समय निर्धारित किया है।"
    elif edge_type == "INQUIRY_QUESTION":
        spec["name"] = random.choice(PERSONAL_NAMES)
        spec["amount"] = get_random_hindi_number("currency")
        spec["fallback"] = f"क्या {org} {city} में {spec['name']} के खाते पर {spec['amount']} का {prod} सक्रिय हो गया है या अभी लंबित है?"
        
    return spec

# ==============================================================================
# 5. STRICT AUDIT GUARD (Zero Meta-Narration, Zero Latin, Zero Digits)
# ==============================================================================
def audit_text(text: str) -> tuple[bool, str]:
    if re.search(r"स्पीकर|यूज़र|यूजर|पेशेंट|ग्राहक|वक्ता|कहा कि|बताया कि", text):
        return False, "Failed: Contains third-person meta-narration"
    if re.search(r"[a-zA-Z]", text):
        return False, "Failed: Contains Latin script"
    if re.search(r"[0-9०-९]", text):
        return False, "Failed: Contains Arabic or Devanagari digits"
    if not re.search(r"[।?!]$", text.strip()):
        return False, "Failed: Missing terminal punctuation (। or ? or !)"
    if len(text.strip().split()) < 8:
        return False, "Failed: Too short (< 8 words)"
    return True, "PASSED"

SYSTEM_PROMPT = """You are an Indian speaker creating verbatim conversational Hindi audio scripts (IndicVoices Level 1).
You MUST speak directly as the customer/speaker in FIRST PERSON ("मैं", "मुझे", "मेरा", "हमने").
CRITICAL:
1. NEVER narrate or describe. NEVER write "स्पीकर ने कहा", "यूज़र ने बोला", "पेशेंट ने बताया". Speak directly!
2. 100% Devanagari script. 0 English/Latin letters (no a-z, A-Z).
3. 0 Arabic or Devanagari digits (no 0-9, ०-९). All numbers must be in full Hindi words.
4. Natural spoken Hindi grammar only.
5. End with valid terminal punctuation (। or ?). Return ONLY the spoken dialogue. No quotes."""

def build_prompt(spec: dict) -> str:
    edge = spec["edge_type"]
    base = f"Context: {spec['org']} ({spec['city']}) - {spec['product']}.\n"
    if edge == "SELF_CORRECTION":
        return base + (
            f"You are the customer speaking directly in first-person ('मैं' / 'मुझे').\n"
            f"You slip up and say '{spec['trap_amount']}', immediately catch yourself with '{spec['repair_cue']}', and correct to '{spec['final_amount']}'.\n"
            f"Output ONLY a 15-22 word natural Hindi sentence ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "SOV_DELAY":
        clean_v = spec["sov_verb"].replace("...", "").strip()
        return base + (
            f"You are the customer speaking directly in first-person ('मैंने' / 'हमने').\n"
            f"Mention '{spec['amount']}', and the action '{clean_v}' MUST be the very last words of your sentence.\n"
            f"Output ONLY a 15-22 word natural Hindi sentence ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "HIGH_DENSITY_NUMBERS":
        return base + (
            f"You are the customer speaking directly in first-person ('मैंने' / 'मेरा').\n"
            f"State the digit sequence '{spec['account_num']}' and the amount '{spec['amount']}'.\n"
            f"Output ONLY a 15-22 word natural Hindi sentence ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "DISFLUENT_FILLERS":
        return base + (
            f"You are the customer speaking directly in first-person.\n"
            f"Naturally incorporate spoken fillers '{spec['fillers'][0]}' and '{spec['fillers'][1]}', and mention '{spec['amount']}'.\n"
            f"Output ONLY a 15-22 word natural Hindi sentence ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "CONDITIONAL_NEGATION":
        return base + (
            f"You are the customer speaking directly in first-person ('अगर' / 'मैं').\n"
            f"State a strict IF-THEN conditional ('अगर... तो...') with a clear refusal or negation ('नहीं' or 'मत').\n"
            f"Mention day '{spec['day']}' and amount '{spec['amount']}'.\n"
            f"Output ONLY a 15-22 word natural Hindi sentence ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "DATE_TIME_APPOINTMENT":
        return base + (
            f"You are the customer speaking directly in first-person ('मैंने' / 'मुझे').\n"
            f"Schedule an appointment involving person '{spec['name']}', date '{spec['date_str']}', and time '{spec['time_str']}'.\n"
            f"Output ONLY a 15-22 word natural Hindi sentence ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "INQUIRY_QUESTION":
        return base + (
            f"You are the customer speaking directly in first-person asking an urgent inquiry question.\n"
            f"Ask whether for person '{spec['name']}', the '{spec['product']}' with amount '{spec['amount']}' is confirmed or still pending.\n"
            f"Output ONLY a 15-22 word natural Hindi question ending in '?'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    return base

# ==============================================================================
# 6. BATCH GENERATOR (Saves directly to sentences.jsonl for Mr-Meeseks)
# ==============================================================================
def generate_single_sample(idx: int, client: OpenAI) -> dict:
    """Generate and audit a single synthetic Hindi sentence with fallback resilience."""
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
            temperature=0.4,
            max_tokens=200
        )
        cand = resp.choices[0].message.content.strip().strip('"\'')
        passed, reason = audit_text(cand)
        if passed:
            text = cand
        else:
            text = spec["fallback"]
    except Exception:
        text = spec["fallback"]

    # Build key spans for Whisper QA audit
    keys = [spec["org"]]
    if "final_amount" in spec:
        keys.append(spec["final_amount"])
    elif "amount" in spec:
        keys.append(spec["amount"])

    if "name" in spec:
        keys.append(spec["name"])
    if "date_str" in spec:
        keys.append(spec["date_str"])
    if "day" in spec:
        keys.append(spec["day"])
    if spec["edge_type"] == "CONDITIONAL_NEGATION":
        keys.append("नहीं")

    return {
        "id": f"SYNTH_{idx:06d}",
        "text": text,
        "category": spec["domain"],
        "edge_case": spec["edge_type"],
        "keys": keys,
        "corpus": "llm:qwen-2.5-72b"
    }


def generate_dataset(
    num_samples: int = 5,
    output_jsonl_path: str = "sentences.jsonl",
    api_key: str = None,
    max_workers: int = 10,
    resume: bool = True
):
    if not api_key:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            api_key = getpass.getpass("Enter OpenRouter API Key: ").strip()
            os.environ["OPENROUTER_API_KEY"] = api_key

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    out_dir = os.path.dirname(os.path.abspath(output_jsonl_path))
    os.makedirs(out_dir, exist_ok=True)

    # Resume capability: skip existing sample IDs
    existing_records = []
    existing_ids = set()
    if resume and os.path.exists(output_jsonl_path):
        with open(output_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing_records.append(r)
                    existing_ids.add(r.get("id"))
        if existing_records:
            print(f"🔄 Resuming from existing file: found {len(existing_records)} samples.")

    start_idx = len(existing_records) + 1
    remaining_count = max(0, num_samples - len(existing_records))
    if remaining_count == 0:
        print(f"✅ Already have {len(existing_records)} samples (>= requested {num_samples}).")
        return existing_records

    print(f"🚀 Generating {remaining_count} samples across 12 domains (max_workers={max_workers})...\n")

    results = list(existing_records)
    indices = list(range(start_idx, start_idx + remaining_count))

    with open(output_jsonl_path, "a", encoding="utf-8") as out_f:
        if max_workers <= 1:
            for i in indices:
                rec = generate_single_sample(i, client)
                results.append(rec)
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                print(f"[{i:05d}/{num_samples}] {rec['category']} | {rec['keys'][0]}: \"{rec['text']}\"")
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(generate_single_sample, idx, client): idx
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
                        if completed % 10 == 0 or completed == remaining_count:
                            print(f"⚡ [{len(results)}/{num_samples}] generated & saved.")
                    except Exception as e:
                        print(f"Error generating sample: {e}")

    print(f"\n💾 Complete! Total {len(results)} records in: {output_jsonl_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 12-domain synthetic Hindi sentences via OpenRouter")
    parser.add_argument("--samples", type=int, default=5, help="Total number of samples to generate")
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
