import numpy as np
import soundfile as sf

from meeseks.io.manifest import build_record, validate_manifest, validate_record
from meeseks.text.rules import text_issues


def make(tmp_path, text="यह एक वाक्य है।", sr=24000, subtype="PCM_16", dur=2.0, channels=1):
    y = np.zeros((int(sr * dur), channels) if channels > 1 else int(sr * dur), dtype="float32")
    sf.write(str(tmp_path / "a.wav"), y, sr, subtype=subtype)
    return build_record("rec-1", "a.wav", dur, "spk", text, "llm:test", "a.wav", "fake:sine", "spk")


def test_valid_record_passes(tmp_path):
    assert validate_record(make(tmp_path), tmp_path) == []


def test_text_rules():
    assert text_issues("यह वाक्य है") == ["hi_text must end with sentence-final punctuation"]
    assert any("digits" in m for m in text_issues("मेरा नंबर 12 है।"))
    assert any("Latin" in m for m in text_issues("मेरा account है।"))
    assert text_issues("मेरा अकाउंट ब्लॉक हो गया है।") == []


def test_audio_format_rules(tmp_path):
    assert any("24000" in m for m in validate_record(make(tmp_path, sr=16000), tmp_path))
    assert any("16-bit" in m for m in validate_record(make(tmp_path, subtype="FLOAT"), tmp_path))
    assert any("mono" in m for m in validate_record(make(tmp_path, channels=2), tmp_path))
    assert any("limit" in m for m in validate_record(make(tmp_path, dur=61.0), tmp_path))


def test_final_stage_requires_alignment_and_translation(tmp_path):
    rec = make(tmp_path)
    assert validate_record(rec, tmp_path, stage="synth") == []
    final = validate_record(rec, tmp_path, stage="final")
    assert any("alignment" in m for m in final) and any("en_text" in m for m in final)
    rec["sentences"][0].update(hi_start=0.1, hi_end=1.9, en_text="This is a sentence.")
    rec["hi_words"] = [{"w": "यह", "start": 0.1, "end": 0.4}, {"w": "एक", "start": 0.05, "end": 0.6}]  # out of order
    assert any("not ordered" in m for m in validate_record(rec, tmp_path, stage="final"))
    rec["hi_words"] = [{"w": "यह", "start": 0.1, "end": 0.4}, {"w": "एक", "start": 0.2, "end": 0.6}]   # overlap
    assert any("overlaps" in m for m in validate_record(rec, tmp_path, stage="final"))
    rec["hi_words"] = [{"w": "यह", "start": 0.1, "end": 0.4}, {"w": "एक", "start": 0.5, "end": 0.9}]
    assert validate_record(rec, tmp_path, stage="final") == []


def test_validate_manifest(tmp_path):
    manifest_p = tmp_path / "manifest.jsonl"
    rec = make(tmp_path)
    from meeseks.io.manifest import write_jsonl
    write_jsonl(manifest_p, [rec])
    res = validate_manifest(manifest_p, audio_root=tmp_path)
    assert res["records"] == 1
    assert res["issues"] == []
