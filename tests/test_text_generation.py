import pytest

from meeseks.text.generation import (
    FileTextGenerator,
    Sentence,
    StubTextGenerator,
    get_provider,
    list_providers,
    register_provider,
)
from meeseks.text.rules import text_issues


def test_registry_contains_file_and_stub():
    providers = list_providers()
    assert "file" in providers
    assert "stub" in providers


def test_registry_unknown_provider_raises_error():
    with pytest.raises(ValueError, match="Unknown text generation provider"):
        get_provider("non_existent_provider_xyz")


def test_stub_provider_generates_valid_sentences():
    gen = StubTextGenerator()
    sentences = list(gen.generate(n=20, seed=42))
    assert len(sentences) == 20

    for s in sentences:
        assert isinstance(s, Sentence)
        assert s.text.endswith(("।", "?", "!"))
        # Must pass PS text rules (Devanagari, punctuation, no digits, no Latin)
        assert text_issues(s.text) == []
        # Keys must all exist in text
        for k in s.keys:
            assert k in s.text


def test_stub_provider_is_deterministic():
    gen1 = StubTextGenerator()
    gen2 = StubTextGenerator()
    s1 = list(gen1.generate(n=5, seed=123))
    s2 = list(gen2.generate(n=5, seed=123))
    assert [x.text for x in s1] == [x.text for x in s2]


def test_file_provider_loads_jsonl(tmp_path):
    p = tmp_path / "sentences.jsonl"
    p.write_text(
        '{"id": "test_1", "text": "यह पहला परीक्षण वाक्य है।", "keys": ["पहला"], "category": "plain"}\n'
        '{"id": "test_2", "text": "यह दूसरा वाक्य है।", "keys": [], "category": "plain"}\n',
        encoding="utf-8",
    )
    gen = FileTextGenerator(p)
    items = list(gen.generate())
    assert len(items) == 2
    assert items[0].id == "test_1"
    assert items[0].keys == ["पहला"]
