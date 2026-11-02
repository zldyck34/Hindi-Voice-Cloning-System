from pathlib import Path
from meeseks.config import Config
from meeseks.schema import ManifestRecord, SentenceRecord, SourceInfo, WordRecord


def test_config_load_yaml(tmp_path):
    yaml_content = """
sample_rate: 24000
tts:
  model: "k2-fsa/OmniVoice"
asr:
  model: "openai/whisper-large-v3"
quality:
  cer_limit: 0.18
composition:
  silence_ms: 400
"""
    p = tmp_path / "custom.yaml"
    p.write_text(yaml_content, encoding="utf-8")
    cfg = Config.load(p)
    assert cfg.sample_rate == 24000
    assert cfg.tts_model == "k2-fsa/OmniVoice"
    assert cfg.asr_model == "openai/whisper-large-v3"
    assert cfg.cer_limit == 0.18
    assert cfg.compose_silence_ms == 400


def test_schema_manifest_record_valid():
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
        sentences=[
          SentenceRecord(hi_text="यह एक वाक्य है।", hi_start=0.0, hi_end=9.5)
        ],
        hi_words=[
          WordRecord(w="यह", start=0.0, end=0.8)
        ],
    )
    assert rec.id == "c1"
    assert len(rec.sentences) == 1
    d = rec.model_dump()
    assert d["source"]["model"] == "k2-fsa/OmniVoice"
