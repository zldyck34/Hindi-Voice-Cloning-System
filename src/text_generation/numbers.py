"""Hindi numbers as spoken words, and random amounts, PNRs, OTPs and other codes."""
from __future__ import annotations

import random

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
    if n < 0:
        raise ValueError(f"hindi_num2words needs a non-negative integer, got {n}")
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


def _random_rupees(context: str) -> str:
    """An amount that is realistic for the context (a power bill never costs lakhs)."""
    if context == "utility":
        # Broadband, DTH, electricity, water, gas: ₹350 to ₹9,500
        amt = random.choice([
            random.randint(350, 950),
            random.randint(1, 9) * 1000 + random.choice([0, 250, 500, 750, 800])
        ])
        return f"{hindi_num2words(amt)} रुपये"

    if context == "ecommerce_food":
        # Food delivery, grocery, electronics, fashion: ₹250 to ₹45,000
        amt = random.choice([
            random.randint(250, 990),
            random.randint(1, 15) * 1000 + random.choice([0, 250, 499, 500, 800]),
            random.randint(16, 45) * 1000 + random.choice([0, 500])
        ])
        return f"{hindi_num2words(amt)} रुपये"

    if context == "travel":
        # Train, flight, bus, hotel, cab: ₹350 to ₹28,000
        amt = random.choice([
            random.randint(350, 950),
            random.randint(1, 28) * 1000 + random.choice([0, 250, 500, 750])
        ])
        return f"{hindi_num2words(amt)} रुपये"

    if context == "diagnostic":
        # Blood test, pathology, MRI scan, OPD consultation: ₹500 to ₹12,500
        amt = random.choice([
            random.randint(500, 950),
            random.randint(1, 12) * 1000 + random.choice([0, 500])
        ])
        return f"{hindi_num2words(amt)} रुपये"

    if context == "hospital_surgery":
        # Inpatient admission, surgery estimate, cashless claim: ₹25,000 to ₹12,50,000
        choice = random.choice(["thousand", "lakh", "fraction_lakh"])
        if choice == "thousand":
            amt = random.randint(25, 95) * 1000
            return f"{hindi_num2words(amt)} रुपये"
        if choice == "fraction_lakh":
            prefix = random.choice(["सवा", "डेढ़", "ढाई", "साढ़े तीन", "साढ़े चार", "पौने पाँच"])
            return f"{prefix} लाख रुपये"
        lakhs = random.randint(2, 12)
        return f"{hindi_num2words(lakhs)} लाख रुपये"

    if context == "banking_transfer":
        # UPI, NEFT, personal transfer: ₹1,000 to ₹2,50,000
        choice = random.choice(["thousand", "lakh", "fraction_lakh"])
        if choice == "thousand":
            amt = random.randint(1, 95) * 1000 + random.choice([0, 500])
            return f"{hindi_num2words(amt)} रुपये"
        if choice == "fraction_lakh":
            prefix = random.choice(["सवा", "डेढ़", "ढाई"])
            return f"{prefix} लाख रुपये"
        lakhs = random.randint(1, 3)
        return f"{hindi_num2words(lakhs)} लाख रुपये"

    if context == "loan_property_govt":
        # PF withdrawal, home loan, stamp duty, court fee, pension: ₹45,000 to ₹45,00,000
        choice = random.choice(["thousand", "lakh", "fraction_lakh"])
        if choice == "thousand":
            amt = random.randint(45, 95) * 1000
            return f"{hindi_num2words(amt)} रुपये"
        if choice == "fraction_lakh":
            prefix = random.choice(["सवा", "डेढ़", "ढाई", "साढ़े तीन", "साढ़े चार", "साढ़े सात", "साढ़े बारह"])
            return f"{prefix} लाख रुपये"
        lakhs = random.randint(2, 45)
        return f"{hindi_num2words(lakhs)} लाख रुपये"

    # General: ₹1,000 to ₹95,000
    amt = random.randint(1, 95) * 1000 + random.choice([0, 500])
    return f"{hindi_num2words(amt)} रुपये"


def get_random_hindi_number(mode: str = "currency", context: str = "general") -> str:
    """A random number of the given kind, spoken in Hindi. context only affects currency."""
    if mode == "currency":
        return _random_rupees(context)

    if mode == "percentage":
        whole = random.randint(5, 18)
        frac = random.choice(["पाँच", "दो पाँच", "सात पाँच"])
        return f"{hindi_num2words(whole)} दशमलव {frac} प्रतिशत"

    if mode == "pnr":
        # 10-digit Indian Railways / Flight PNR
        digits = "".join([str(random.randint(1 if i == 0 else 0, 9)) for i in range(10)])
        return digits_to_words(digits)

    if mode == "pincode":
        # 6-digit Indian Postal PIN Code (Zones 1-8)
        digits = "".join([str(random.randint(1, 8))] + [str(random.randint(0, 9)) for _ in range(5)])
        return digits_to_words(digits)

    if mode == "otp":
        # 4-digit or 6-digit Banking/E-commerce OTP
        length = random.choice([4, 6])
        digits = "".join([str(random.randint(0, 9)) for _ in range(length)])
        return digits_to_words(digits)

    if mode == "train_no":
        # 5-digit Indian Railways train number
        digits = "".join([str(random.randint(1, 2))] + [str(random.randint(0, 9)) for _ in range(4)])
        return digits_to_words(digits)

    if mode == "digits":
        # 8-10 digit account / transaction / meter / policy number
        digits = "".join([str(random.randint(0, 9)) for _ in range(random.choice([8, 10]))])
        return digits_to_words(digits)

    return hindi_num2words(random.randint(10, 999))
