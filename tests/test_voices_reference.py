import numpy as np
import soundfile as sf

from meeseks.voices.reference import Reference, append_to_bank, load_bank, save_bank


def test_bank_save_and_load_roundtrip(tmp_path):
    bank_csv = tmp_path / "refs.csv"
    r1 = Reference(
        id="spk01",
        wav=str(tmp_path / "spk01.wav"),
        text="यह पहला वाक्य है।",
        speaker="lah001",
        language="hi",
        gender="F",
        native_language="Hindi",
        state="Delhi",
        consent="self",
        duration=5.2,
    )
    save_bank(bank_csv, [r1])
    loaded = load_bank(bank_csv)
    assert len(loaded) == 1
    assert loaded[0].id == "spk01"
    assert loaded[0].speaker == "lah001"
    assert loaded[0].consent == "self"
    assert loaded[0].duration == 5.2


def test_append_to_bank_replaces_duplicate_id(tmp_path):
    bank_csv = tmp_path / "refs.csv"
    r1 = Reference(id="v1", wav="v1.wav", text="पाठ एक", consent="self")
    append_to_bank(bank_csv, r1)

    r1_updated = Reference(id="v1", wav="v1.wav", text="अपडेटेड पाठ", consent="self")
    append_to_bank(bank_csv, r1_updated)

    loaded = load_bank(bank_csv)
    assert len(loaded) == 1
    assert loaded[0].text == "अपडेटेड पाठ"


def test_legacy_lahaja_bank_format_loads(tmp_path):
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    sf.write(str(ref_dir / "spk01.wav"), np.zeros(24000, dtype="float32"), 24000)
    csvp = ref_dir / "refs.csv"
    csvp.write_text(
        "file,text,speaker_id,gender,age,native_language,state,district,duration,est_snr_db\n"
        "ref/spk01.wav,नमस्ते दोस्तों,111,Female,18-30,Marathi,Maharashtra,Yavatmal,6.2,20\n",
        encoding="utf-8",
    )
    loaded = load_bank(csvp)
    assert loaded[0].id == "spk01"
    assert loaded[0].native_language == "Marathi"
    assert loaded[0].speaker == "111"
    assert loaded[0].wav.endswith("spk01.wav")
