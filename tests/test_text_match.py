from meeseks.text.match import check_clip, entity_score, key_hit, wer_cer


def test_latin_spellings_and_digits_are_accepted():
    # Whisper commonly writes numbers as digits and English loanwords in Latin characters
    assert key_hit("मीटिंग|meeting", "कल की meeting में बात होगी")
    assert key_hit("9876543210", "मेरा नंबर 9876543210 है")
    assert key_hit("9876543210", "नौ आठ सात छह पाँच चार तीन दो एक शून्य")


def test_wrong_digits_negation_and_amounts_still_fail_even_when_tolerant():
    # Fuzzy matching must NEVER accept wrong numbers, negations, or amounts
    assert not key_hit("9876543210", "9876543211", fuzzy=75)
    assert not key_hit("पाँच लाख", "चार लाख", fuzzy=75)
    assert not key_hit("नहीं", "हाँ सब ठीक है", fuzzy=75)


def test_tolerant_matching_accepts_small_spelling_changes_in_names_only():
    assert not key_hit("सिद्धार्थ", "सिधार्थ")                  # exact: no
    assert key_hit("सिद्धार्थ", "सिधार्थ", fuzzy=75)             # tolerant: yes


def test_check_clip_and_filter_rule():
    text = "मैंने पाँच लाख नहीं, तीन लाख रुपये जमा किए।"
    keys = ["पाँच लाख", "तीन लाख", "नहीं"]
    good = check_clip(text, keys, "मैंने पांच लाक नहीं तीन लाक रुपये जमा किये")
    assert good["all_keys"]
    assert good["cer"] < 0.20

    bad = check_clip(text, keys, "मैंने चार लाख जमा किए")
    assert not bad["all_keys"]
    assert "नहीं" in bad["missed"]
