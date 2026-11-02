import pytest
from meeseks.text import (
    DIGW,
    FileTextGenerator,
    Sentence,
    StubTextGenerator,
    check_clip,
    chunk_digit_words,
    collapse_digits,
    digits_only,
    entity_score,
    get_provider,
    key_hit,
    list_providers,
    norm,
    nosp,
    paired_bootstrap,
    prepare_for_tts,
    text_issues,
    wer_cer,
)


def test_text_rules():
    assert text_issues("यह एक सही वाक्य है।") == []
    assert text_issues("क्या आप आ रहे हैं?") == []
    assert any("empty" in iss for iss in text_issues(""))
    assert any("punctuation" in iss for iss in text_issues("यह बिना विराम का है"))
    assert any("digits" in iss for iss in text_issues("खाते में 100 रुपये हैं।"))
    assert any("Latin" in iss for iss in text_issues("यह OTP नंबर है।"))


def test_text_normalize():
    assert norm("१२३") == "123"
    assert norm("लाक") == "लाख"
    assert norm("बारा") == "बारह"
    assert nosp("  यह   एक   परीक्षण  ") == "यहएकपरीक्षण"
    assert digits_only("दो शून्य दो चार") == "2024"
    assert collapse_digits("नौ आठ सात") == "987"


def test_text_match():
    assert key_hit("एसबीआई|स्टेट बैंक", "स्टेट बैंक की शाखा") is True
    assert key_hit("हज़ार", "सौ रुपये") is False
    assert key_hit("रमेश शर्मा", "रमेश शमा", fuzzy=75) is True

    hits, total, _ = entity_score(["एक", "दो", "तीन"], "एक दो")
    assert hits == 2
    assert total == 3

    wer, cer = wer_cer("यह सही है।", "यह सही है।")
    assert wer == 0.0
    assert cer == 0.0

    diff, ci = paired_bootstrap([1.0, 2.0, 3.0], [0.5, 1.5, 2.5])
    assert abs(diff - 0.5) < 1e-4


def test_text_tts_prep():
    raw = "कोड नौ आठ सात छह पाँच चार है।"
    chunked = chunk_digit_words(raw, chunk_size=3)
    assert chunked == "कोड नौ आठ सात, छह पाँच चार है।"
    assert prepare_for_tts(raw, chunk_digits=False) == raw
    assert prepare_for_tts(raw, chunk_digits=True) == chunked


def test_text_generation(tmp_path):
    stub_gen = StubTextGenerator()
    sentences = list(stub_gen.generate(n=10, seed=42))
    assert len(sentences) == 10
    assert all(isinstance(s, Sentence) for s in sentences)

    p = tmp_path / "test.jsonl"
    p.write_text('{"id": "1", "text": "नमस्ते।", "category": "greeting", "keys": ["नमस्ते"]}\n', encoding="utf-8")
    file_gen = FileTextGenerator(p)
    f_sents = list(file_gen.generate(n=1))
    assert len(f_sents) == 1
    assert f_sents[0].text == "नमस्ते।"

    assert "file" in list_providers()
    assert "stub" in list_providers()
