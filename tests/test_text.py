"""Unit tests for text rules, normalisation, key-span matching, and text sources."""
from __future__ import annotations

from pathlib import Path
import pytest

from meeseks.registry import get_text_source, register_text_source
from meeseks.text.match import check_clip, entity_score, key_hit, paired_bootstrap, wer_cer
from meeseks.text.normalize import (
    DIGW,
    chunk_digit_words,
    collapse_digits,
    digits_only,
    norm,
    normalize_whisper_to_devanagari,
    nosp,
    number_to_hindi,
)
from meeseks.text.rules import is_valid_text, text_issues
from meeseks.text.sources.base import Sentence, TextSource
from meeseks.text.sources.file import FileTextSource
from meeseks.quality.keep_rule import decide


def test_spelling_variants_match_exactly_after_normalisation():
    hit, tot, _ = entity_score(
        ["पुणे", "बारह हजार चार सौ पचास"],
        "पार्सल पुने में है बारा हजार चार सो पचास रुपए",
    )
    assert hit == tot == 2


def test_latin_spellings_and_digits_are_accepted():
    assert key_hit("टाटा|tata", "Tata Consultancy")
    assert key_hit("9876543210", "मेरा नंबर 98765 43210 है")
    assert key_hit("9876543210", "नौ आठ सात छह पाँच चार तीन दो एक शून्य")


def test_wrong_digits_negation_and_amounts_still_fail_even_when_tolerant():
    assert not key_hit("9876543210", "9876543201", fuzzy=75)
    assert not key_hit("नहीं चाहिए|नही चाहिए", "मुझे यह लोन चाहिए", fuzzy=75)
    assert not key_hit("बीस हजार", "पैंतालीस हजार", fuzzy=75)
    assert not key_hit("तीन लाख", "तीन हजार", fuzzy=75)


def test_tolerant_matching_accepts_small_spelling_changes_in_names_only():
    assert not key_hit("सिद्धार्थ", "सिधार्थ")
    assert key_hit("सिद्धार्थ", "सिधार्थ", fuzzy=75)
    assert key_hit("घाटकोपर", "घटकोपर", fuzzy=75)


def test_check_clip_and_filter_rule():
    text = "मैंने पाँच लाख नहीं, तीन लाख रुपये जमा किए।"
    keys = ["पाँच लाख", "तीन लाख", "नहीं"]
    good = check_clip(text, keys, "मैंने पांच लाक नहीं तीन लाक रुपये जमा किये")
    assert decide(good)[0] and good["all_keys"]

    dropped = check_clip(text, keys, "मैंने रुपये जमा")
    keep, reason = decide(dropped)
    assert not keep and "CER" in reason

    spelling_only = {"keys_total": 2, "all_keys": False, "missed": ["x"], "cer": 0.10}
    assert decide(spelling_only)[0]

    no_keys = {"keys_total": 0, "all_keys": True, "missed": [], "cer": 0.40}
    assert not decide(no_keys)[0]


def test_text_rules():
    assert text_issues("यह एक सही वाक्य है।") == []
    assert text_issues("क्या आप आ रहे हैं?") == []
    assert is_valid_text("यह सही वाक्य है।") is True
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


def test_chunk_digit_words():
    raw = "कोड नौ आठ सात छह पाँच चार है।"
    chunked = chunk_digit_words(raw, chunk_size=3)
    assert chunked == "कोड नौ आठ सात, छह पाँच चार है।"


def test_text_sources_and_registry(tmp_path: Path):
    # Test JSONL reading
    p_jsonl = tmp_path / "sents.jsonl"
    p_jsonl.write_text('{"id": "s1", "text": "नमस्ते।", "keys": ["नमस्ते"], "category": "greeting", "corpus": "test"}\n', encoding="utf-8")
    src = FileTextSource(p_jsonl)
    sents = list(src.sentences())
    assert len(sents) == 1
    assert sents[0].id == "s1"
    assert sents[0].text == "नमस्ते।"
    assert sents[0].keys == ["नमस्ते"]

    # Test CSV reading
    p_csv = tmp_path / "sents.csv"
    p_csv.write_text("id,text,keys,category\ns2,धन्यवाद।,\"['धन्यवाद']\",courtesy\n", encoding="utf-8")
    src_csv = FileTextSource(p_csv)
    sents_csv = list(src_csv.sentences())
    assert len(sents_csv) == 1
    assert sents_csv[0].id == "s2"
    assert "धन्यवाद" in sents_csv[0].keys

    # Test TXT reading
    p_txt = tmp_path / "sents.txt"
    p_txt.write_text("एक वाक्य।\nदूसरा वाक्य।\n", encoding="utf-8")
    src_txt = FileTextSource(p_txt)
    sents_txt = list(src_txt.sentences())
    assert len(sents_txt) == 2
    assert sents_txt[0].id == "s-00001"

    # Test registry
    cls = get_text_source("file")
    assert cls is FileTextSource


def test_number_to_hindi():
    assert number_to_hindi(0) == "शून्य"
    assert number_to_hindi(12) == "बारह"
    assert number_to_hindi(66) == "छियासठ"
    assert number_to_hindi(66000) == "छियासठ हज़ार"
    assert number_to_hindi(5500000) == "पचपन लाख"
    assert number_to_hindi(25050000) == "दो करोड़ पचास लाख पचास हज़ार"


def test_normalize_whisper_to_devanagari():
    raw_whisper = "मैं HDFC Bank में 66,000 रुपए जमा करना चाहता हूँ।"
    normalized = normalize_whisper_to_devanagari(raw_whisper)
    assert "एचडीएफसी" in normalized
    assert "बैंक" in normalized
    assert "छियासठ हज़ार" in normalized


def test_automatic_acronym_matching():
    target = "नेशनल टेस्टिंग एजेंसी ने नया प्रवेश पत्र जारी कर दिया है।"
    keys = ["नेशनल टेस्टिंग एजेंसी", "दो हज़ार रुपये"]
    hyp = "NTA ने नया प्रवेश पत्र जारी कर दिया है।"

    chk = check_clip(target, keys, hyp)
    assert chk["keys_found"] >= 1
    assert "नेशनल टेस्टिंग एजेंसी" in chk["hyp_normalized"]


def test_indian_currency_and_numbers_normalization():
    # Indian commas and currency prefixes
    raw = "मैंने खाते में ₹1,50,000 जमा किए और 7.5% ब्याज मिला।"
    norm_text = normalize_whisper_to_devanagari(raw)
    assert "एक लाख पचास हज़ार रुपये" in norm_text
    assert "सात दशमलव पाँच प्रतिशत" in norm_text


def test_parenthetical_acronym_and_fraction_matching():
    # Parenthetical institutional acronyms
    target = "अखिल भारतीय आयुर्विज्ञान संस्थान (एम्स) ने नई गाइडलाइन जारी की।"
    keys = ["अखिल भारतीय आयुर्विज्ञान संस्थान (एम्स)", "डेढ़ लाख रुपये"]
    hyp = "AIIMS ने नई गाइडलाइन जारी की और 1.5 लाख रुपये का बजट दिया।"

    chk = check_clip(target, keys, hyp)
    assert chk["all_keys"] is True
    assert chk["keys_found"] == 2


def test_pnr_pin_otp_digit_sequence_matching():
    # Spoken PNR, PIN, and OTP matching against Whisper digit transcripts
    target = "आईआरसीटीसी में पीएनआर दो चार छह आठ एक तीन पाँच सात नौ शून्य दर्ज है, और पिन कोड एक एक शून्य शून्य शून्य एक पर डिलीवरी है।"
    keys = ["आईआरसीटीसी", "दो चार छह आठ एक तीन पाँच सात नौ शून्य", "एक एक शून्य शून्य शून्य एक"]
    hyp = "IRCTC में PNR 2468135790 दर्ज है, और पिन कोड 110001 पर डिलीवरी है।"

    chk = check_clip(target, keys, hyp)
    assert chk["all_keys"] is True
    assert chk["keys_found"] == 3


def test_quantity_and_cardinal_numbers_without_currency():
    target = "जनसंख्या पच्चीस हज़ार है।"
    keys = ["पच्चीस हज़ार"]
    hyp = "जनसंख्या 25000 है।"

    chk = check_clip(target, keys, hyp)
    assert chk["all_keys"] is True
    assert chk["keys_found"] == 1
    assert chk["cer"] == 0.0
    assert decide(chk)[0] is True


def test_codemix_loanwords_normalization():
    target = "कल की मीटिंग में प्रोजेक्ट की डेडलाइन पर बात होगी।"
    keys = ["मीटिंग", "प्रोजेक्ट", "डेडलाइन"]
    hyp = "कल की meeting में project की deadline पर बात होगी।"

    chk = check_clip(target, keys, hyp)
    assert chk["all_keys"] is True
    assert chk["keys_found"] == 3
    assert chk["cer"] == 0.0
    assert decide(chk)[0] is True


def test_healthcare_loanwords_normalization():
    target = "अपोलो हॉस्पिटल में ओपीडी का समय क्या है?"
    keys = ["अपोलो", "हॉस्पिटल", "ओपीडी"]
    hyp = "Apollo Hospital में OPD का समय क्या है?"

    chk = check_clip(target, keys, hyp)
    assert chk["all_keys"] is True
    assert chk["keys_found"] == 3
    assert chk["cer"] == 0.0
    assert decide(chk)[0] is True


def test_real_errors_are_strictly_rejected():
    # Audio spoke wrong amount with high CER and missed key span
    target = "खाते में तीन लाख रुपये हैं।"
    keys = ["तीन लाख रुपये"]
    hyp = "खाते में बीस करोड़ रुपये हैं।"

    chk = check_clip(target, keys, hyp)
    assert chk["all_keys"] is False
    assert decide(chk)[0] is False  # Must reject!

    # Dropped words
    target2 = "कृपया अपना आधार कार्ड और पैन कार्ड साथ लाएं।"
    keys2 = ["आधार कार्ड", "पैन कार्ड"]
    hyp2 = "कृपया अपना आधार कार्ड लाएं।"

    chk2 = check_clip(target2, keys2, hyp2)
    assert chk2["all_keys"] is False
    assert decide(chk2)[0] is False  # Must reject!


def test_hindi_orthographic_and_inflection_variants():
    # Negation variant: नहीं vs नही
    assert key_hit("नहीं", "मैं आज नही आऊंगा")
    assert key_hit("नही", "मैं आज नहीं आऊंगा")

    # Verbal and grammatical variants
    assert key_hit("गई", "ट्रेन चली गयी")
    assert key_hit("हुई", "बातचीत हुयी")
    assert key_hit("गए", "वे चले गये")
    assert key_hit("आए", "अतिथि आये")
    assert key_hit("नई", "नयी नीति")
    assert key_hit("चाहिए", "मुझे सहायता चाहिये")
    assert key_hit("किए", "काम पूरे किये")
    assert key_hit("लिए", "आपके लिये")


def test_bidirectional_acronym_and_institution_expansion():
    # Key span is acronym -> transcript has full Hindi name or English acronym
    assert key_hit("आईआईटी", "भारतीय प्रौद्योगिकी संस्थान में नामांकन शुरू है।")
    assert key_hit("आईआईटी", "IIT में नामांकन शुरू है।")
    assert key_hit("एम्स", "अखिल भारतीय आयुर्विज्ञान संस्थान में जांच होगी।")
    assert key_hit("एम्स", "AIIMS में जांच होगी।")
    assert key_hit("एनटीए", "National Testing Agency ने परिणाम घोषित किया।")


def test_currency_and_english_units_whisper_normalization():
    # Trailing slash in currency: ₹1,50,000/-
    norm_slash = normalize_whisper_to_devanagari("कुल ₹1,50,000/- जमा हुए।")
    assert "रुपये" in norm_slash
    assert "/-" not in norm_slash

    # English loanwords for Indian units: 50 lakh, 2 crore, 10 percent
    chk = check_clip("पचास लाख रुपये", ["पचास लाख"], "50 lakh rupees")
    assert chk["all_keys"] is True

    chk2 = check_clip("दो करोड़ रुपये", ["दो करोड़"], "2 crore rupees")
    assert chk2["all_keys"] is True

    # Time expressions: साढ़े पाँच बजे vs 5:30 बजे
    assert key_hit("साढ़े पाँच बजे", "गाड़ी 5:30 बजे आएगी")
    assert key_hit("साढ़े पांच बजे", "गाड़ी 5:30 बजे आएगी")


