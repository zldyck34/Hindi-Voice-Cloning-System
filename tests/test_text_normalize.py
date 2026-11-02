from meeseks.text.normalize import collapse_digits, digits_only, norm, nosp


def test_spelling_variants_match_exactly_after_normalisation():
    # Anusvara vs Candrabindu, I vs Ii, nukta, punctuation
    assert norm("पाँच") == norm("पांच")
    assert norm("रुपये") == norm("रूपये")
    assert norm("ज़िला") == norm("जिला")
    assert norm("वाक्य।") == norm("वाक्य")
    assert norm("लाक") == norm("लाख")


def test_digits_only_extracts_spoken_and_numeric_digits():
    assert digits_only("नौ आठ सात छह पाँच चार तीन दो एक शून्य") == "9876543210"
    assert digits_only("मेरा फ़ोन 98765 है") == "98765"


def test_collapse_digits_merges_consecutive_words():
    assert collapse_digits("कोड नौ आठ सात दर्ज करें") == "कोड 987 दर्ज करें"
    assert collapse_digits("नंबर 5 4 8 2") == "नंबर 5482"


def test_nosp_strips_all_whitespace():
    assert nosp("  यह   एक   वाक्य   है   ") == "यहएकवाक्यहै"
