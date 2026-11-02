"""Deterministic template-based sentence generator for testing and CI."""
from __future__ import annotations

import random
from typing import Iterator

from .base import Sentence


class StubTextGenerator:
    """Generates deterministic sentences across all PS categories without an external LLM."""

    CATEGORIES = [
        "amount",
        "digit_string",
        "date_time",
        "name",
        "organisation",
        "place",
        "product",
        "negation",
        "condition",
        "self_correction",
        "codemixed",
        "multi_entity",
    ]

    TEMPLATES = {
        "amount": [
            ("मैंने {amt1} रुपये नहीं, बल्कि {amt2} रुपये खाते में ट्रांसफर किए हैं।", ["{amt1}", "{amt2}", "नहीं"]),
            ("इस तिमाही कंपनी को {amt1} रुपये का शुद्ध मुनाफा हुआ है।", ["{amt1}"]),
            ("परियोजना की कुल अनुमानित लागत लगभग {amt1} रुपये तय की गई है।", ["{amt1}"]),
        ],
        "digit_string": [
            ("आपका नया सुरक्षा कोड {digits} दर्ज किया गया है।", ["{digits}"]),
            ("कृपया ग्राहक सेवा के लिए {digits} पर संपर्क करें।", ["{digits}"]),
            ("बैंक खाते के अंतिम चार अंक {digits} हैं।", ["{digits}"]),
        ],
        "date_time": [
            ("समीक्षा बैठक {date} को सुबह {time} बजे आयोजित की जाएगी।", ["{date}", "{time}"]),
            ("ट्रेन {date} को दोपहर {time} बजे स्टेशन पर पहुंचेगी।", ["{date}", "{time}"]),
        ],
        "name": [
            ("आज के व्याख्यान के मुख्य वक्ता {name1} और {name2} होंगे।", ["{name1}", "{name2}"]),
            ("{name1} ने इस शोध कार्य का नेतृत्व किया है।", ["{name1}"]),
        ],
        "organisation": [
            ("{org} ने नए तकनीकी मानकों की घोषणा की है।", ["{org}"]),
            ("हमारा संस्थान {org} के साथ मिलकर काम कर रहा है।", ["{org}"]),
        ],
        "place": [
            ("अगला अंतरराष्ट्रीय सम्मेलन {place1} और {place2} में होगा।", ["{place1}", "{place2}"]),
            ("यह ऐतिहासिक स्थल {place1} के निकट स्थित है।", ["{place1}"]),
        ],
        "product": [
            ("कंपनी ने बाज़ार में अपना नया {product} पेश कर दिया है।", ["{product}"]),
            ("ग्राहकों द्वारा इस {product} की बहुत सराहना की जा रही है।", ["{product}"]),
        ],
        "negation": [
            ("यह दस्तावेज़ अभी तक सत्यापित नहीं किया गया है।", ["नहीं"]),
            ("कृपया बिना अनुमति के इस कक्ष में प्रवेश मत कीजिए।", ["मत"]),
        ],
        "condition": [
            ("अगर तकनीकी समस्या हल हो गई, तो हम कल काम शुरू करेंगे।", ["अगर", "तो"]),
            ("यदि मौसम अनुकूल रहा, तो उड़ान समय पर रवाना होगी।", ["यदि", "तो"]),
        ],
        "self_correction": [
            ("मीटिंग शुक्रवार को नहीं, मेरा मतलब है शनिवार को होगी।", ["नहीं", "मेरा मतलब", "शनिवार"]),
            ("वह पाँच बजे नहीं, बल्कि छह बजे आएगा।", ["पाँच", "छह", "नहीं", "बल्कि"]),
        ],
        "codemixed": [
            ("कृपया इस प्रोजेक्ट की डेडलाइन और बजट का स्टेटस अपडेट कर दीजिए।", ["प्रोजेक्ट", "डेडलाइन", "बजट", "स्टेटस"]),
            ("ऑनलाइन पोर्टल पर लॉगिन करके अपना वेरिफिकेशन पूरा करें।", ["ऑनलाइन", "पोर्टल", "लॉगिन", "वेरिफिकेशन"]),
        ],
        "multi_entity": [
            ("{name1} ने {org} से {amt1} रुपये का {product} {date} को खरीदा।", ["{name1}", "{org}", "{amt1}", "{product}", "{date}"]),
        ],
    }

    AMOUNTS = [
        "पाँच लाख", "तीन लाख", "पचास हजार", "दो करोड़", "पचहत्तर हजार", "दस लाख", "चार करोड़"
    ]
    DIGIT_WORDS = [
        "नौ आठ सात छह पाँच", "चार तीन दो एक शून्य", "आठ तीन नौ दो एक पाँच", "पाँच चार आठ दो"
    ]
    DATES = ["पंद्रह जनवरी", "बीस नवंबर", "बारह मार्च", "पाँच अगस्त", "दस अक्टूबर"]
    TIMES = ["ग्यारह बजकर पैंतालीस मिनट", "नौ", "दस बजकर तीस मिनट", "चार"]
    NAMES = ["सिद्धार्थ", "अनुराधा", "विक्रम", "मीनाक्षी", "राजेश", "प्रियंका"]
    ORGS = ["रिजर्व बैंक ऑफ इंडिया", "माइक्रोसॉफ्ट कॉर्पोरेशन", "स्टेट बैंक", "गूगल इंडिया"]
    PLACES = ["कैनबरा", "अमरेली", "हैदराबाद", "वाराणसी", "चंडीगढ़"]
    PRODUCTS = ["स्मार्टफोन", "सॉफ्टवेयर पैकेज", "इलेक्ट्रिक स्कूटर", "लैपटॉप"]

    def __init__(self, corpus: str = "stub:deterministic", include_disfluency: bool = False):
        self.corpus = corpus
        self.include_disfluency = include_disfluency

    def generate(
        self,
        n: int,
        seed: int = 0,
        categories: list[str] | None = None,
    ) -> Iterator[Sentence]:
        rng = random.Random(seed)
        cats = categories or self.CATEGORIES

        for i in range(n):
            cat = cats[i % len(cats)]
            templates = self.TEMPLATES.get(cat, self.TEMPLATES["amount"])
            tmpl, raw_keys = rng.choice(templates)

            subs = {
                "amt1": rng.choice(self.AMOUNTS),
                "amt2": rng.choice(self.AMOUNTS),
                "digits": rng.choice(self.DIGIT_WORDS),
                "date": rng.choice(self.DATES),
                "time": rng.choice(self.TIMES),
                "name1": rng.choice(self.NAMES),
                "name2": rng.choice(self.NAMES),
                "org": rng.choice(self.ORGS),
                "place1": rng.choice(self.PLACES),
                "place2": rng.choice(self.PLACES),
                "product": rng.choice(self.PRODUCTS),
            }

            text = tmpl.format(**subs)
            resolved_keys = [k.format(**subs) for k in raw_keys]

            if self.include_disfluency and rng.random() < 0.2:
                text = "अह, " + text

            sid = f"stub_{seed}_{i+1:05d}"
            yield Sentence(id=sid, text=text, keys=resolved_keys, category=cat, corpus=self.corpus)
