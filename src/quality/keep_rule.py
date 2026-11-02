"""The keep / reject rule for a generated clip."""
from __future__ import annotations

from typing import Any


def decide(check: dict[str, Any], cer_limit: float = 0.20, cer_limit_no_keys: float = 0.25) -> tuple[bool, str]:
    """Keep a clip if every key span is found, or if its CER is small.

    Calibrated by listening: missing key span AND high CER = real audio errors (words dropped);
    missing key span but low CER, or all key spans but high CER = fine (CER inflated by spelling).
    Sentences without key spans are judged on CER alone.
    Returns (keep: bool, reason: str).
    """
    cer = check["cer"]
    if check["keys_total"] == 0:
        ok = cer <= cer_limit_no_keys
        return ok, f"no key spans; CER {cer:.2f} {'<=' if ok else '>'} {cer_limit_no_keys}"
    if check["all_keys"]:
        return True, "all key spans found"
    if cer <= cer_limit:
        return True, f"key span missing ({', '.join(check['missed'])}) but CER {cer:.2f} <= {cer_limit} (spelling)"
    return False, f"key span missing ({', '.join(check['missed'])}) and CER {cer:.2f} > {cer_limit}"
