from meeseks.text.tts_prep import chunk_digit_words, prepare_for_tts


def test_prepare_for_tts_default_preserves_text():
    orig = "मेरा फ़ोन नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है।"
    assert prepare_for_tts(orig, chunk_digits=False) == orig


def test_chunk_digit_words_adds_commas():
    orig = "कोड नौ आठ सात छह पाँच चार है।"
    chunked = chunk_digit_words(orig, chunk_size=3)
    assert chunked == "कोड नौ आठ सात, छह पाँच चार है।"


def test_prepare_for_tts_with_chunking():
    orig = "नंबर नौ आठ सात छह पाँच चार।"
    res = prepare_for_tts(orig, chunk_digits=True, digit_chunk_size=3)
    assert "नौ आठ सात," in res
