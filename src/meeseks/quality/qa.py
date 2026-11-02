"""Quality assurance sampling and statistical error rate estimation."""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from ..io.manifest import read_jsonl


def error_rate_bound(sample_size: int, errors: int = 0, confidence: float = 0.95) -> float:
    """Calculate the 1-sided upper confidence limit on dataset defect rate using Clopper-Pearson.

    With 0 errors in 60 samples: upper bound is ~4.87% (proves < 5%).
    With 0 errors in 300 samples: upper bound is ~0.995% (proves < 1%).
    """
    if sample_size <= 0:
        return 1.0

    if errors == 0:
        # Exact rule of three / binomial zero formula: 1 - alpha^(1/n)
        alpha = 1.0 - confidence
        return 1.0 - math.pow(alpha, 1.0 / sample_size)

    try:
        from scipy.stats import beta
        # Clopper-Pearson upper bound
        return float(beta.ppf(confidence, errors + 1, sample_size - errors))
    except ImportError:
        # Normal approximation fallback
        p = errors / sample_size
        z = 1.645 if confidence == 0.95 else 2.326
        return min(1.0, p + z * math.sqrt(p * (1 - p) / sample_size))


def sample_for_listening(
    manifest_path: str | Path,
    sample_size: int = 60,
    seed: int = 0,
    out_csv: str | Path | None = None,
) -> list[dict]:
    """Sample records stratified across speakers and categories for human listening verification."""
    records = read_jsonl(manifest_path)
    if not records:
        raise ValueError(f"Manifest at {manifest_path} is empty or not found.")

    rng = random.Random(seed)
    rng.shuffle(records)

    # Stratify by speaker if possible
    by_spk = {}
    for r in records:
        by_spk.setdefault(r.get("speaker_id", "unknown"), []).append(r)

    sampled = []
    spk_keys = sorted(by_spk.keys())
    rng.shuffle(spk_keys)

    idx = 0
    while len(sampled) < min(sample_size, len(records)):
        spk = spk_keys[idx % len(spk_keys)]
        if by_spk[spk]:
            sampled.append(by_spk[spk].pop(0))
        idx += 1
        if not any(by_spk.values()):
            break

    sheet_rows = []
    for r in sampled:
        first_sent = r.get("sentences", [{}])[0]
        sheet_rows.append({
            "id": r.get("id"),
            "audio": r.get("audio"),
            "duration": r.get("duration"),
            "speaker_id": r.get("speaker_id"),
            "hi_text": first_sent.get("hi_text", ""),
            "auditor_status": "",       # PASS or FAIL
            "auditor_notes": "",        # e.g., 'dropped word', 'clear', 'mumbled'
        })

    if out_csv:
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["id", "audio", "duration", "speaker_id", "hi_text", "auditor_status", "auditor_notes"]
        with open(out_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(sheet_rows)

    return sheet_rows


def tally_audit(
    audited_csv: str | Path,
    confidence: float = 0.95,
) -> dict:
    """Tally results from an audited QA sheet and compute statistical upper bounds."""
    p = Path(audited_csv)
    if not p.exists():
        raise FileNotFoundError(f"Audited sheet not found: {audited_csv}")

    total = 0
    passed = 0
    failed = 0
    unreviewed = 0

    with open(p, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            status = str(row.get("auditor_status", "")).strip().upper()
            if status in ("PASS", "OK", "GOOD", "P"):
                passed += 1
                total += 1
            elif status in ("FAIL", "BAD", "F", "REJECT"):
                failed += 1
                total += 1
            else:
                unreviewed += 1

    bound = error_rate_bound(total, failed, confidence=confidence) if total > 0 else 1.0

    return {
        "total_reviewed": total,
        "passed": passed,
        "failed": failed,
        "unreviewed": unreviewed,
        "observed_failure_rate": round(failed / total, 4) if total > 0 else 0.0,
        "upper_bound_failure_rate": round(bound, 4),
        "confidence": confidence,
    }
