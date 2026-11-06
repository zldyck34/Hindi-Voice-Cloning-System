"""Structured archetype specification builder for dual-tier audio yield.

Uses multi-template pools (108+ standard + 84+ long syntactic frames) and semantically
grounded service clusters for organic sentence variety matching LLM-level diversity while
maintaining 100% Devanagari purity, realistic economic scales, and deterministic entity ground truth.

Tiers:
  - "standard" (default): 28-68 words → 10-30s audio (60% of corpus)
  - "long":               60-120 words → 30-50s audio (40% of corpus)
"""
from __future__ import annotations

import random
from typing import Any

from ..codebook.disfluencies import FILLERS, REPAIRS
from ..codebook.domains import DOMAIN_CODEBOOK
from ..gazetteers.cities import CITIES
from ..gazetteers.names import PERSONAL_NAMES
from ..gazetteers.temporal import get_random_hindi_date, get_random_hindi_time, DAYS_OF_WEEK
from ..numbers.generator import get_random_hindi_number
from .templates import TEMPLATE_POOLS, DISFLUENT_POOLS, LONG_TEMPLATE_POOLS, LONG_DISFLUENT_POOLS


def generate_edge_case_spec(tier: str = "standard") -> dict[str, Any]:
    """Builds a structured specification for a multi-sentence conversational turn.

    Args:
        tier: Duration tier — "standard" (10-30s) or "long" (30-50s).

    Selects a coherent semantic cluster within a domain so that organizations,
    products, archetypes, and financial amounts strictly match real-world context.
    """
    domain_names = list(DOMAIN_CODEBOOK.keys())
    domain_weights = [DOMAIN_CODEBOOK[d]["weight"] for d in domain_names]
    selected_domain = random.choices(domain_names, weights=domain_weights, k=1)[0]

    dom_meta = DOMAIN_CODEBOOK[selected_domain]
    cluster = random.choice(dom_meta["clusters"])
    org = random.choice(cluster["orgs"])
    prod = random.choice(cluster["products"])
    city = random.choice(CITIES)
    name = random.choice(PERSONAL_NAMES)
    edge_type = random.choice(cluster["archetypes"])
    curr_ctx = cluster.get("currency_context", "general")

    spec: dict[str, Any] = {
        "domain": selected_domain,
        "org": org,
        "product": prod,
        "city": city,
        "name": name,
        "edge_type": edge_type,
        "sov_verb": "सत्यापित कर दिया गया है",
        "currency_context": curr_ctx,
        "tier": tier,
    }

    # Select the right template pool based on tier
    tpool = LONG_TEMPLATE_POOLS if tier == "long" else TEMPLATE_POOLS
    dpool = LONG_DISFLUENT_POOLS if tier == "long" else DISFLUENT_POOLS

    # For long tier, generate extra entities for richer multi-clause sentences
    if tier == "long":
        spec["name2"] = random.choice([n for n in PERSONAL_NAMES if n != name])
        spec["amount2"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["date_str"] = get_random_hindi_date()
        spec["time_str"] = get_random_hindi_time()
        spec["day"] = random.choice(DAYS_OF_WEEK)

    if edge_type == "PNR_BOOKING_TRANSACTION":
        spec["pnr_num"] = get_random_hindi_number("pnr")
        spec["amount"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["train_no"] = get_random_hindi_number("train_no")
        spec["dest_city"] = random.choice([c for c in CITIES if c != city])
        if tier == "long":
            spec["pnr_num2"] = get_random_hindi_number("pnr")
        template = random.choice(tpool["PNR_BOOKING_TRANSACTION"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "BANKING_OTP_TRANSFER":
        spec["otp_num"] = get_random_hindi_number("otp")
        spec["account_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency", context=curr_ctx)
        if tier == "long":
            spec["otp_num2"] = get_random_hindi_number("otp")
        template = random.choice(tpool["BANKING_OTP_TRANSFER"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "ECOMMERCE_ORDER_PINCODE":
        spec["pincode"] = get_random_hindi_number("pincode")
        spec["amount"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["day"] = random.choice(DAYS_OF_WEEK)
        template = random.choice(tpool["ECOMMERCE_ORDER_PINCODE"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "HEALTHCARE_APPOINTMENT_BILL":
        spec["amount"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["date_str"] = get_random_hindi_date()
        spec["time_str"] = get_random_hindi_time()
        template = random.choice(tpool["HEALTHCARE_APPOINTMENT_BILL"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "GOVT_PF_AADHAAR_PENSION":
        spec["uan_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["day"] = random.choice(DAYS_OF_WEEK)
        template = random.choice(tpool["GOVT_PF_AADHAAR_PENSION"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "TELECOM_BROADBAND_BILL":
        spec["meter_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["time_str"] = get_random_hindi_time()
        template = random.choice(tpool["TELECOM_BROADBAND_BILL"])
        spec["fallback"] = template.format(**spec)

    elif edge_type == "LEGAL_PROPERTY_TAX":
        spec["case_num"] = get_random_hindi_number("digits")
        spec["amount"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["date_str"] = get_random_hindi_date()
        template = random.choice(tpool["LEGAL_PROPERTY_TAX"])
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
            spec["trap_amount"] = get_random_hindi_number("currency", context=curr_ctx)
            spec["final_amount"] = get_random_hindi_number("currency", context=curr_ctx)
            while spec["final_amount"] == spec["trap_amount"]:
                spec["final_amount"] = get_random_hindi_number("currency", context=curr_ctx)
            template = random.choice(dpool["amount"])
            spec["fallback"] = template.format(**spec)

        elif repair_mode == "date_time":
            spec["trap_time"] = get_random_hindi_time()
            spec["final_time"] = get_random_hindi_time()
            while spec["final_time"] == spec["trap_time"]:
                spec["final_time"] = get_random_hindi_time()
            template = random.choice(dpool["date_time"])
            spec["fallback"] = template.format(**spec)

        elif repair_mode == "code":
            spec["trap_code"] = get_random_hindi_number("otp")
            spec["final_code"] = get_random_hindi_number("otp")
            while spec["final_code"] == spec["trap_code"]:
                spec["final_code"] = get_random_hindi_number("otp")
            template = random.choice(dpool["code"])
            spec["fallback"] = template.format(**spec)

    return spec
