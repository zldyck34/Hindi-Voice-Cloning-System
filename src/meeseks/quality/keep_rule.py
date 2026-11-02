"""Keep / reject decision logic for synthetic audio clips."""
from __future__ import annotations


def decide(
    check: dict,
    cer_limit: float = 0.20,
    cer_limit_no_keys: float = 0.25,
    rate_ratio: float | None = None,
    min_rate_ratio: float = 0.5,
    max_rate_ratio: float = 1.8,
) -> tuple[bool, str]:
    """Judge whether a generated synthetic clip meets quality criteria.

    Rules:
    1. If speaking rate ratio is outside [min_rate_ratio, max_rate_ratio], reject (pacing distortion).
    2. If no key entities exist: keep if CER <= cer_limit_no_keys.
    3. If all key entities are found: keep.
    4. If any key entity is missed but CER <= cer_limit: keep (variation is transliteration/spelling).
    5. Otherwise: reject and regenerate with new seed.

    Returns:
        (keep: bool, reason: str)
    """
    if rate_ratio is not None:
        if rate_ratio < min_rate_ratio or rate_ratio > max_rate_ratio:
            return False, f"speaking rate ratio {rate_ratio:.2f} outside [{min_rate_ratio}, {max_rate_ratio}]"

    cer = check["cer"]

    if check["keys_total"] == 0:
        ok = cer <= cer_limit_no_keys
        return ok, f"no key spans; CER {cer:.2f} {'<=' if ok else '>'} {cer_limit_no_keys}"

    if check["all_keys"]:
        return True, "all key spans found"

    missed_str = ", ".join(check["missed"])
    if cer <= cer_limit:
        return True, f"key span missing ({missed_str}) but CER {cer:.2f} <= {cer_limit} (spelling)"

    return False, f"key span missing ({missed_str}) and CER {cer:.2f} > {cer_limit}"
