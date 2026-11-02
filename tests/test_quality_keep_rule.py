from meeseks.quality.keep_rule import decide


def test_decide_all_keys_found():
    chk = {"cer": 0.35, "keys_total": 2, "all_keys": True, "missed": []}
    keep, reason = decide(chk, cer_limit=0.20)
    assert keep
    assert "all key spans found" in reason


def test_decide_missing_key_low_cer():
    chk = {"cer": 0.12, "keys_total": 2, "all_keys": False, "missed": ["सिद्धार्थ"]}
    keep, reason = decide(chk, cer_limit=0.20)
    assert keep
    assert "spelling" in reason


def test_decide_missing_key_high_cer_rejects():
    chk = {"cer": 0.38, "keys_total": 2, "all_keys": False, "missed": ["पाँच लाख"]}
    keep, reason = decide(chk, cer_limit=0.20)
    assert not keep
    assert "and CER" in reason


def test_decide_no_keys_evaluates_on_cer_limit_no_keys():
    chk_pass = {"cer": 0.22, "keys_total": 0, "all_keys": True, "missed": []}
    assert decide(chk_pass, cer_limit_no_keys=0.25)[0]

    chk_fail = {"cer": 0.32, "keys_total": 0, "all_keys": True, "missed": []}
    assert not decide(chk_fail, cer_limit_no_keys=0.25)[0]


def test_decide_rate_ratio_guard():
    chk = {"cer": 0.05, "keys_total": 1, "all_keys": True, "missed": []}
    # Rate ratio too slow (< 0.5) or too fast (> 1.8)
    assert not decide(chk, rate_ratio=0.3)[0]
    assert not decide(chk, rate_ratio=2.2)[0]
    # Normal pace passes
    assert decide(chk, rate_ratio=1.1)[0]
