"""The keep / reject rule for a generated clip."""
from __future__ import annotations

import re
from typing import Any

_CRITICAL_KEY = re.compile(
    r"[0-9]|नहीं|नही|मत|बिना|शून्य|एक|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|दस|"
    r"हज़ार|हजार|लाख|करोड़|करोड|सौ|रुपये|रुपए|प्रतिशत|दशमलव"
)


def decide(
    check: dict[str, Any],
    cer_limit: float = 0.20,
    cer_limit_no_keys: float = 0.25,
    cer_max_all_keys: float = 0.35,
) -> tuple[bool, str]:
    """Keep a clip if every key span is found and CER is healthy.

    Enforces strict quality guards:
    1. Sentences without key spans: accepted if CER <= cer_limit_no_keys (default 0.25).
    2. All key spans found: accepted ONLY if CER <= cer_max_all_keys (default 0.35) to reject garbled / hallucinated audio.
    3. Missing key spans: strictly REJECTED if any missed key is critical (numbers, amounts, negations).
       Only non-critical keys (names/entities) may be forgiven if overall CER <= cer_limit (default 0.20).
    """
    cer = check.get("cer")
    if cer is None or (isinstance(cer, float) and (cer != cer)):
        return False, "CER is undefined or NaN (transcription or scoring error)"

    keys_total = check.get("keys_total", 0)
    if keys_total == 0:
        ok = cer <= cer_limit_no_keys
        return ok, f"no key spans; CER {cer:.2f} {'<=' if ok else '>'} {cer_limit_no_keys}"

    if check.get("all_keys"):
        if cer > cer_max_all_keys:
            return False, f"all keys found but CER {cer:.2f} > {cer_max_all_keys} (garbled/hallucination)"
        return True, "all key spans found"

    missed_keys = check.get("missed", [])
    if any(_CRITICAL_KEY.search(k) for k in missed_keys):
        return False, f"critical key span missed ({', '.join(missed_keys)}); CER {cer:.2f} > {cer_limit}"

    if cer <= cer_limit:
        return True, f"non-critical key missing ({', '.join(missed_keys)}) but CER {cer:.2f} <= {cer_limit} (spelling)"

    return False, f"key span missing ({', '.join(missed_keys)}) and CER {cer:.2f} > {cer_limit}"
