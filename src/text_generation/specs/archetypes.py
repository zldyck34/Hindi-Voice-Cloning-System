"""Structured archetype specification builder for 10-30s audio yield."""
from __future__ import annotations

import random
from typing import Any

from ..codebook.archetypes import DOMAIN_ARCHETYPES
from ..codebook.disfluencies import FILLERS, REPAIRS
from ..codebook.domains import DOMAIN_CODEBOOK
from ..gazetteers.cities import CITIES
from ..gazetteers.names import PERSONAL_NAMES
from ..gazetteers.temporal import get_random_hindi_date, get_random_hindi_time, DAYS_OF_WEEK
from ..numbers.generator import get_random_hindi_number


def generate_edge_case_spec() -> dict[str, Any]:
    """Builds a structured specification for a multi-sentence conversational turn."""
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

    spec: dict[str, Any] = {
        "domain": selected_domain,
        "org": org,
        "product": prod,
        "city": city,
        "name": name,
        "edge_type": edge_type,
        "sov_verb": verb,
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
