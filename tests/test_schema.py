"""Unit tests for Problem Statement Section 5.2 schema validation, config, and registry."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf

from meeseks.config import Config, load_config
from meeseks.registry import get_asr, get_tts, register_asr, register_tts
from meeseks.schema import build_record, validate_manifest, validate_record
from meeseks.text.rules import text_issues


def make_record(tmp_path: Path, text: str = "यह एक वाक्य है।", sr: int = 24000, subtype: str = "PCM_16", dur: float = 2.0, channels: int = 1):
    y = np.zeros((int(sr * dur), channels) if channels > 1 else int(sr * dur), dtype="float32")
    sf.write(str(tmp_path / "a.wav"), y, sr, subtype=subtype)
    return build_record(
        rec_id="rec-1",
        audio_rel="a.wav",
        duration=dur,
        speaker_id="spk",
        hi_text=text,
        corpus="llm:test",
        source_file="a.wav",
        model="fake:sine",
        voice="spk_1",
    )


def test_valid_record_passes(tmp_path: Path):
    rec = make_record(tmp_path)
    assert validate_record(rec, tmp_path) == []


def test_text_rules_in_manifest():
    assert text_issues("यह वाक्य है") == ["hi_text must end with sentence-final punctuation"]
    assert any("digits" in m for m in text_issues("मेरा नंबर 12 है।"))
    assert any("Latin" in m for m in text_issues("मेरा account है।"))
    assert text_issues("मेरा अकाउंट ब्लॉक हो गया है।") == []


def test_audio_format_rules(tmp_path: Path):
    assert any("24000" in m for m in validate_record(make_record(tmp_path, sr=16000), tmp_path))
    assert any("16-bit" in m for m in validate_record(make_record(tmp_path, subtype="FLOAT"), tmp_path))
    assert any("mono" in m for m in validate_record(make_record(tmp_path, channels=2), tmp_path))
    assert any("limit" in m for m in validate_record(make_record(tmp_path, dur=61.0), tmp_path))


def test_final_stage_requires_alignment_and_translation(tmp_path: Path):
    rec = make_record(tmp_path)
    assert validate_record(rec, tmp_path, stage="synth") == []
    final = validate_record(rec, tmp_path, stage="final")
    assert any("alignment" in m for m in final) and any("en_text" in m for m in final)

    rec["sentences"][0].update(hi_start=0.1, hi_end=1.9, en_text="This is a sentence.")
    rec["hi_words"] = [{"w": "यह", "start": 0.1, "end": 0.4}, {"w": "एक", "start": 0.05, "end": 0.6}]  # out of order
    assert any("not ordered" in m for m in validate_record(rec, tmp_path, stage="final"))

    rec["hi_words"] = [{"w": "यह", "start": 0.1, "end": 0.4}, {"w": "एक", "start": 0.2, "end": 0.6}]  # overlap > 50ms
    assert any("overlaps" in m for m in validate_record(rec, tmp_path, stage="final"))

    rec["hi_words"] = [{"w": "यह", "start": 0.1, "end": 0.4}, {"w": "एक", "start": 0.5, "end": 0.9}]
    assert validate_record(rec, tmp_path, stage="final") == []


def test_config_and_registry(tmp_path: Path):
    cfg_file = tmp_path / "custom_config.yaml"
    cfg_file.write_text("""
text_source:
  name: "file"
  path: "custom_sents.jsonl"
tts:
  name: "omnivoice"
  model: "custom/tts"
asr:
  name: "whisper"
  model: "custom/whisper"
max_attempts: 5
gap_ms: 400
""", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.tts.model == "custom/tts"
    assert cfg.asr.model == "custom/whisper"
    assert cfg.max_attempts == 5
    assert cfg.gap_ms == 400

    # Test registry lookups
    assert get_tts("omnivoice") is not None
    assert get_asr("whisper") is not None


def test_min_sec_duration_validation(tmp_path: Path):
    rec_short = make_record(tmp_path, dur=2.0)
    # Default (min_sec=None) passes
    assert validate_record(rec_short, tmp_path) == []

    # With min_sec=10.0, short clip fails
    issues = validate_record(rec_short, tmp_path, min_sec=10.0)
    assert any("minimum required is 10.0s" in iss for iss in issues)
