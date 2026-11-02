import shutil
import numpy as np
import pytest
import soundfile as sf

from meeseks.config import Config
from meeseks.voices.prepare import prepare_reference, prepare_references_from_table

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class DummyASR:
    def transcribe(self, y, sr=24000):
        return "यह स्वतः उत्पन्न हुआ पाठ है।"


def test_prepare_reference_requires_consent(tmp_path):
    cfg = Config()
    wav_p = tmp_path / "test.wav"
    sf.write(str(wav_p), np.zeros(int(24000 * 5.0), dtype=np.float32), 24000)
    with pytest.raises(ValueError, match="Consent is required"):
        prepare_reference(wav_p, tmp_path / "out", "ref01", "पाठ।", cfg, consent="")


def test_prepare_reference_auto_transcript_and_duration_bounds(tmp_path):
    cfg = Config()
    # 5 second clip
    wav_p = tmp_path / "valid.wav"
    t = np.arange(int(24000 * 5.0)) / 24000
    sf.write(str(wav_p), 0.3 * np.sin(2 * np.pi * 300 * t), 24000)

    ref = prepare_reference(wav_p, tmp_path / "out", "r1", "", cfg, asr=DummyASR(), consent="self")
    assert ref.text_source == "auto"
    assert "auto-generated" in ref.notes
    assert 3.0 <= ref.duration <= 10.0


def test_prepare_reference_rejects_too_short(tmp_path):
    cfg = Config()
    short_p = tmp_path / "short.wav"
    sf.write(str(short_p), np.zeros(int(24000 * 1.5), dtype=np.float32), 24000)
    with pytest.raises(ValueError, match="requires at least"):
        prepare_reference(short_p, tmp_path / "out", "r_short", "पाठ।", cfg, consent="self")


def test_prepare_references_from_table(tmp_path):
    cfg = Config()
    audio_dir = tmp_path / "recordings"
    audio_dir.mkdir()
    w1 = audio_dir / "rec1.wav"
    sf.write(str(w1), 0.3 * np.sin(2 * np.pi * 300 * np.arange(int(24000 * 4.5)) / 24000), 24000)

    table_p = tmp_path / "table.csv"
    table_p.write_text("file,text,consent,gender,native_language\nrec1.wav,यह पहला वाक्य है।,self,F,Hindi\n", encoding="utf-8")

    bank_p = tmp_path / "refs.csv"
    refs = prepare_references_from_table(
        table_path=table_p,
        audio_dir=audio_dir,
        out_dir=tmp_path / "refs_wavs",
        bank_path=bank_p,
        cfg=cfg,
    )
    assert len(refs) == 1
    assert refs[0].gender == "F"
    assert refs[0].consent == "self"
