import numpy as np
import pytest
import soundfile as sf
from meeseks.config import Config
from meeseks.schema import (
    ManifestRecord,
    SentenceRecord,
    SourceInfo,
    WordRecord,
    build_record,
    read_jsonl,
    read_sentences,
    validate_manifest,
    validate_record,
    write_jsonl,
)


def test_config_load_yaml(tmp_path):
    yaml_content = """
sample_rate: 24000
tts:
  model: "k2-fsa/OmniVoice"
quality:
  cer_limit: 0.18
"""
    p = tmp_path / "custom.yaml"
    p.write_text(yaml_content, encoding="utf-8")
    cfg = Config.load(p)
    assert cfg.sample_rate == 24000
    assert cfg.tts_model == "k2-fsa/OmniVoice"
    assert cfg.cer_limit == 0.18


def test_schema_models():
    rec = ManifestRecord(
        id="c1",
        audio="audio/c1.wav",
        duration=10.0,
        speaker_id="spk01",
        source=SourceInfo(
            corpus="synthetic-llm",
            source_file="c1.wav",
            start=0.0,
            end=10.0,
            synthetic=True,
            model="k2-fsa/OmniVoice",
            voice="v1",
        ),
        sentences=[SentenceRecord(hi_text="यह एक वाक्य है।", hi_start=0.0, hi_end=9.5)],
        hi_words=[WordRecord(w="यह", start=0.0, end=0.8)],
    )
    assert rec.id == "c1"
    d = rec.model_dump()
    assert d["source"]["model"] == "k2-fsa/OmniVoice"


def test_manifest_validation(tmp_path):
    wav_p = tmp_path / "a.wav"
    sf.write(str(wav_p), np.zeros(24000 * 2, dtype=np.float32), 24000, subtype="PCM_16")

    manifest_p = tmp_path / "manifest.jsonl"
    rec = build_record(
        rec_id="rec-1",
        audio_rel="a.wav",
        duration=2.0,
        speaker_id="spk01",
        corpus="test",
        source_file="a.wav",
        model="m",
        voice="v",
        hi_text="यह एक वाक्य है।",
        hi_start=0.0,
        hi_end=2.0,
    )
    write_jsonl(manifest_p, [rec])
    res = validate_manifest(manifest_p, audio_root=tmp_path, stage="synth")
    assert res["valid"] is True
    assert res["records"] == 1
