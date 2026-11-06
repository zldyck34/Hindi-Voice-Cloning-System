"""Spoken numerical sequence generator for high-density Hindi entities."""
from __future__ import annotations

import random
from .engine import hindi_num2words, digits_to_words


def get_random_hindi_number(mode: str = "currency") -> str:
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
        # 6-digit Indian Postal PIN Code (Zones 1-8)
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
