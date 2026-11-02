from meeseks.text.rules import text_issues


def test_valid_sentences_pass():
    assert text_issues("मैंने पाँच लाख नहीं, तीन लाख रुपये जमा किए।") == []
    assert text_issues("नमस्ते दोस्तों, क्या आप तैयार हैं?") == []
    assert text_issues("यह एक साधारण वाक्य है।") == []


def test_missing_punctuation_fails():
    issues = text_issues("यह वाक्य बिना विराम चिह्न का है")
    assert any("sentence-final punctuation" in i for i in issues)


def test_digits_fail():
    issues = text_issues("मैंने 5 लाख रुपये जमा किए।")
    assert any("contains digits" in i for i in issues)

    issues_dev = text_issues("मैंने ५ लाख रुपये जमा किए।")
    assert any("contains digits" in i for i in issues_dev)


def test_latin_letters_fail():
    issues = text_issues("मैं ICICI Bank जा रहा हूँ।")
    assert any("contains Latin letters" in i for i in issues)


def test_empty_string_fails():
    assert any("empty" in i for i in text_issues(""))
    assert any("empty" in i for i in text_issues(None))
