"""Structured archetype specification builder for 10-30s audio yield.

Uses multi-template pools (108 unique syntactic frames) for organic
sentence variety matching LLM-level diversity while maintaining
100% Devanagari purity and deterministic entity ground truth.
"""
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
from .templates import TEMPLATE_POOLS, DISFLUENT_POOLS


def generate_edge_case_spec() -> dict[str, Any]:
    """Builds a structured specification for a multi-sentence conversational turn.

    Randomly selects from 108 syntactic frame templates across 8 archetypes,
    combined with dynamic entity slot-filling (230+ companies, 120 names,
    50 cities, millions of number permutations) to produce >10^15 unique
    surface-level sentences.
    """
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
        template = random.choice(TEMPLATE_POOLS["PNR_BOOKING_TRANSACTION"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "BANKING_OTP_TRANSFER":
        spec["otp_num"] = get_random_hindi_number("otp")
        spec["account_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        template = random.choice(TEMPLATE_POOLS["BANKING_OTP_TRANSFER"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "ECOMMERCE_ORDER_PINCODE":
        spec["pincode"] = get_random_hindi_number("pincode")
        spec["amount"] = get_random_hindi_number("currency")
        spec["day"] = random.choice(DAYS_OF_WEEK)
        template = random.choice(TEMPLATE_POOLS["ECOMMERCE_ORDER_PINCODE"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "HEALTHCARE_APPOINTMENT_BILL":
        spec["amount"] = get_random_hindi_number("currency")
        spec["date_str"] = get_random_hindi_date()
        spec["time_str"] = get_random_hindi_time()
        template = random.choice(TEMPLATE_POOLS["HEALTHCARE_APPOINTMENT_BILL"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "GOVT_PF_AADHAAR_PENSION":
        spec["uan_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["day"] = random.choice(DAYS_OF_WEEK)
        template = random.choice(TEMPLATE_POOLS["GOVT_PF_AADHAAR_PENSION"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "TELECOM_BROADBAND_BILL":
        spec["meter_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["time_str"] = get_random_hindi_time()
        template = random.choice(TEMPLATE_POOLS["TELECOM_BROADBAND_BILL"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "LEGAL_PROPERTY_TAX":
        spec["case_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency")
        spec["date_str"] = get_random_hindi_date()
        template = random.choice(TEMPLATE_POOLS["LEGAL_PROPERTY_TAX"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "DISFLUENT_SELF_REPAIR_DELAYS":
        spec["fillers"] = random.sample(FILLERS, k=2)
        spec["repair_cue"] = random.choice(REPAIRS)
        repair_mode = random.choice(["amount", "date_time", "code"])
        spec["repair_mode"] = repair_mode

        # Flatten fillers for template formatting
        spec["filler_0"] = spec["fillers"][0]
        spec["filler_1"] = spec["fillers"][1]

        if repair_mode == "amount":
            spec["trap_amount"] = get_random_hindi_number("currency")
            spec["final_amount"] = get_random_hindi_number("currency")
            while spec["final_amount"] == spec["trap_amount"]:
                spec["final_amount"] = get_random_hindi_number("currency")
            template = random.choice(DISFLUENT_POOLS["amount"])
            spec["fallback"] = template.format(**spec)

        elif repair_mode == "date_time":
            spec["trap_time"] = get_random_hindi_time()
            spec["final_time"] = get_random_hindi_time()
            while spec["final_time"] == spec["trap_time"]:
                spec["final_time"] = get_random_hindi_time()
            template = random.choice(DISFLUENT_POOLS["date_time"])
            spec["fallback"] = template.format(**spec)

        elif repair_mode == "code":
            spec["trap_code"] = get_random_hindi_number("otp")
            spec["final_code"] = get_random_hindi_number("otp")
            while spec["final_code"] == spec["trap_code"]:
                spec["final_code"] = get_random_hindi_number("otp")
            template = random.choice(DISFLUENT_POOLS["code"])
            spec["fallback"] = template.format(**spec)

    return spec
