import numpy as np
import pytest
import soundfile as sf
from meeseks.audio import (
    audio_tail_report,
    compose_speaker_clips,
    probe_duration,
    read_audio,
    resample,
    speaking_rate,
    speaking_rate_ratio,
    trim_tails,
    write_wav16,
)


def test_audio_read_write(tmp_path):
    p = tmp_path / "test.wav"
    y = np.ones(24000 * 2, dtype=np.float32) * 0.5
    write_wav16(p, y, sr=24000)
    assert p.exists()

    dur = probe_duration(p)
    assert 1.99 <= dur <= 2.01

    loaded_y, sr = read_audio(p, target_sr=24000)
    assert sr == 24000
    assert len(loaded_y) == 48000


def test_audio_resample():
    y = np.zeros(16000, dtype=np.float32)
    y_res = resample(y, 16000, 24000)
    assert len(y_res) == 24000


def test_audio_tail_trimming():
    sr = 24000
    tone = np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    silence = np.zeros(sr // 2)
    y = np.concatenate([tone, silence]).astype(np.float32)

    trimmed, info = trim_tails(y, sr=sr, threshold_db=-22.0, margin_ms=80)
    assert info["trimmed"] is True
    assert len(trimmed) < len(y)


def test_speaking_rate():
    assert speaking_rate("एक दो तीन चार पाँच", 2.0) == 2.5
    ratio = speaking_rate_ratio("एक दो तीन", 1.0, "एक दो तीन", 2.0)
    assert ratio == 2.0


def test_audio_compose(tmp_path):
    sr = 24000
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    w1 = audio_dir / "s1.wav"
    w2 = audio_dir / "s2.wav"
    sf.write(str(w1), np.ones(sr * 6, dtype=np.float32) * 0.1, sr, subtype="PCM_16")
    sf.write(str(w2), np.ones(sr * 6, dtype=np.float32) * 0.1, sr, subtype="PCM_16")

    records = [
        {"id": "r1", "audio": "audio/s1.wav", "duration": 6.0, "speaker_id": "spk01", "sentences": [{"hi_text": "एक।"}]},
        {"id": "r2", "audio": "audio/s2.wav", "duration": 6.0, "speaker_id": "spk01", "sentences": [{"hi_text": "दो।"}]},
    ]

    out_d = tmp_path / "composed_out"
    comp, stats = compose_speaker_clips(
        records=records,
        audio_root=tmp_path,
        out_dir=out_d,
        min_sec=10.0,
        max_sec=55.0,
        silence_ms=350,
        sr=sr,
    )
    assert len(comp) == 1
    assert comp[0]["duration"] >= 12.0
    assert len(comp[0]["sentences"]) == 2
