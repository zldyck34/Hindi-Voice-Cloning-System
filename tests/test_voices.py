import numpy as np
import pytest
import soundfile as sf
from meeseks.voices import (
    Reference,
    append_to_bank,
    assign_voices,
    is_valid_lahaja_clip,
    load_bank,
    prepare_reference,
    prepare_references_from_table,
    save_bank,
    select_diverse_speakers,
)


def test_reference_dataclass():
    r = Reference(id="r1", wav="test.wav", text="परीक्षण।")
    assert r.speaker == "r1"
    assert r.language == "hi"


def test_save_and_load_bank(tmp_path):
    p = tmp_path / "bank.csv"
    refs = [
        Reference(id="r1", speaker="spk1", wav="audio1.wav", text="वाक्य एक।"),
        Reference(id="r2", speaker="spk2", wav="audio2.wav", text="वाक्य दो।"),
    ]
    save_bank(p, refs)
    loaded = load_bank(p)
    assert len(loaded) == 2
    assert loaded[0].speaker == "spk1"
    assert loaded[1].text == "वाक्य दो।"


def test_append_to_bank(tmp_path):
    p = tmp_path / "bank.csv"
    r1 = Reference(id="r1", speaker="spk1", wav="audio1.wav", text="पहला।")
    append_to_bank(p, r1)
    loaded = load_bank(p)
    assert len(loaded) == 1
    assert loaded[0].id == "r1"


def test_prepare_reference(tmp_path):
    src = tmp_path / "src.wav"
    dst = tmp_path / "dst.wav"
    sf.write(str(src), np.zeros(24000 * 4, dtype=np.float32), 24000, subtype="PCM_16")

    ref = prepare_reference(src, dst, text="नमस्ते।", consent="yes", trim=False, loudnorm=False)
    assert ref.id == "dst"
    assert 3.9 <= ref.duration <= 4.1

    with pytest.raises(ValueError, match="Consent is required"):
        prepare_reference(src, dst, text="नमस्ते।", consent="", trim=False, loudnorm=False)


def test_lahaja_filter_and_selection():
    valid_clip = {
        "scenario": "extempore",
        "duration": "7.5",
        "verbatim": "यह एक वाक्य है।",
        "text": "यह एक वाक्य है।",
        "sp_id": "spk01",
        "gender": "Female",
        "native_state": "Assam",
    }
    ok, _ = is_valid_lahaja_clip(valid_clip)
    assert ok is True

    read_clip = dict(valid_clip, scenario="read")
    assert not is_valid_lahaja_clip(read_clip)[0]


def test_voice_assignment():
    sentences = [{"id": f"s_{i}", "text": f"वाक्य {i}।"} for i in range(10)]
    bank = [
        Reference(id="r1", speaker="spk1", wav="1.wav", text="त"),
        Reference(id="r2", speaker="spk2", wav="2.wav", text="थ"),
    ]
    pairs = assign_voices(sentences, bank, per_sentence=1, balance_by="speaker")
    assert len(pairs) == 10
    spk_counts = [r.speaker for _, r in pairs]
    assert spk_counts.count("spk1") == 5
    assert spk_counts.count("spk2") == 5
