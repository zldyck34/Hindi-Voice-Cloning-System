import pytest
from meeseks.quality import (
    decide,
    error_rate_bound,
    sample_for_listening,
    tally_audit,
)


def test_keep_decision():
    # Passed: all keys found
    res = {"keys_total": 2, "all_keys": True, "cer": 0.35}
    kept, reason = decide(res, cer_limit=0.20)
    assert kept is True

    # Passed: keys missing but CER <= limit
    res = {"keys_total": 2, "all_keys": False, "cer": 0.15}
    kept, reason = decide(res, cer_limit=0.20)
    assert kept is True

    # Failed: keys missing and CER > limit
    res = {"keys_total": 2, "all_keys": False, "cer": 0.28}
    kept, reason = decide(res, cer_limit=0.20)
    assert kept is False

    # Speaking rate pace guard
    res = {"keys_total": 1, "all_keys": True, "cer": 0.05}
    kept, reason = decide(res, rate_ratio=2.5, min_rate_ratio=0.5, max_rate_ratio=1.8)
    assert kept is False


def test_clopper_pearson_bounds():
    # 0 errors in 60 samples at 95% confidence gives bound ~4.87%
    bound_60 = error_rate_bound(0, 60, confidence=0.95)
    assert 0.048 <= bound_60 <= 0.049

    # 0 errors in 300 samples at 95% confidence gives bound < 1%
    bound_300 = error_rate_bound(0, 300, confidence=0.95)
    assert bound_300 < 0.010


def test_tally_audit(tmp_path):
    p = tmp_path / "audit.csv"
    p.write_text(
        "id,audio,duration,speaker_id,hi_text,auditor_status,auditor_notes\n"
        "1,a1.wav,5.0,s1,नमस्ते,PASS,ok\n"
        "2,a2.wav,5.0,s1,नमस्ते,FAIL,garbled\n"
        "3,a3.wav,5.0,s1,नमस्ते,UNREVIEWED,\n",
        encoding="utf-8",
    )
    res = tally_audit(p)
    assert res["total_reviewed"] == 2
    assert res["passed"] == 1
    assert res["failed"] == 1
    assert res["unreviewed"] == 1
