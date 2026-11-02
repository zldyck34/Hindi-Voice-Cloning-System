"""Unit tests for audio conversion, checks, trimming, and session composition."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf

from meeseks.audio.checks import check_speaking_rate, is_silent_or_invalid_len, trim_silence_and_tails
from meeseks.audio.compose import compose_sessions
from meeseks.audio.convert import (
    get_duration,
    get_ffmpeg_path,
    prepare_wav,
    read_audio,
    resample,
    write_wav16,
)


def test_audio_read_write(tmp_path: Path):
    wav = tmp_path / "test.wav"
    y = np.linspace(-0.5, 0.5, 24000, dtype=np.float32)
    write_wav16(wav, y, sr=24000)

    info = sf.info(str(wav))
    assert info.channels == 1
    assert info.samplerate == 24000
    assert info.subtype == "PCM_16"

    y_read, sr = read_audio(wav)
    assert sr == 24000
    assert len(y_read) == 24000
    assert abs(get_duration(wav) - 1.0) < 0.01


def test_audio_resample():
    y = np.sin(np.linspace(0, 100, 16000)).astype(np.float32)
    y_24k = resample(y, 16000, 24000)
    assert len(y_24k) == 24000


def test_audio_tail_trimming():
    sr = 24000
    # Create speech signal preceded and followed by low level noise (-40 dB)
    speech = 0.5 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr).astype(np.float32)
    quiet_lead = 0.001 * np.ones(sr // 2, dtype=np.float32)
    quiet_tail = 0.001 * np.ones(sr // 2, dtype=np.float32)
    audio = np.concatenate([quiet_lead, speech, quiet_tail])

    trimmed = trim_silence_and_tails(
        audio,
        sr=sr,
        db_thresh=-22.0,
        margin_ms=80,
        fade_ms=5,
        lead_silence_ms=50,
        tail_silence_ms=100,
    )
    # Total duration should be speech (1s) + margins (~160ms) + lead/tail silence (150ms) ~ 1.3s
    dur = len(trimmed) / sr
    assert 1.1 <= dur <= 1.5
    # First 50ms and last 100ms should be digital silence (0.0)
    assert np.all(trimmed[: int(sr * 0.04)] == 0.0)
    assert np.all(trimmed[-int(sr * 0.09) :] == 0.0)


def test_speaking_rate():
    # Identical rate
    ok, ratio, _ = check_speaking_rate("नमस्ते", 2.0, "नमस्ते", 2.0)
    assert ok is True
    assert abs(ratio - 1.0) < 1e-3

    # Way too slow (ratio < 0.5)
    ok_slow, r_slow, reason_slow = check_speaking_rate("नमस्ते", 10.0, "नमस्ते", 2.0)
    assert ok_slow is False
    assert "too slow" in reason_slow

    # Way too fast (ratio > 1.8)
    ok_fast, r_fast, reason_fast = check_speaking_rate("नमस्ते दोस्तों आज का दिन बहुत अच्छा है", 1.0, "नमस्ते", 3.0)
    assert ok_fast is False
    assert "too fast" in reason_fast


def test_audio_compose(tmp_path: Path):
    sr = 24000
    clip1 = tmp_path / "c1.wav"
    clip2 = tmp_path / "c2.wav"
    sf.write(str(clip1), np.ones(sr * 2, dtype=np.float32) * 0.2, sr, subtype="PCM_16")
    sf.write(str(clip2), np.ones(sr * 3, dtype=np.float32) * 0.2, sr, subtype="PCM_16")

    clips = [
        {
            "id": "rec-1",
            "audio": str(clip1),
            "duration": 2.0,
            "speaker_id": "spk01",
            "sentences": [{"hi_text": "पहला वाक्य।"}],
            "source": {"voice": "spk01_1", "model": "fake", "corpus": "test"},
        },
        {
            "id": "rec-2",
            "audio": str(clip2),
            "duration": 3.0,
            "speaker_id": "spk01",
            "sentences": [{"hi_text": "दूसरा वाक्य।"}],
            "source": {"voice": "spk01_1", "model": "fake", "corpus": "test"},
        },
    ]

    composed = compose_sessions(clips, out_audio_dir=tmp_path / "out_audio", gap_ms=350, sample_rate=sr)
    assert len(composed) == 1
    session = composed[0]
    # Total duration = 2.0 + 0.35 + 3.0 = 5.35s
    assert abs(session["duration"] - 5.35) < 0.05
    sents = session["sentences"]
    assert len(sents) == 2
    assert sents[0]["hi_start"] == 0.0
    assert abs(sents[0]["hi_end"] - 2.0) < 0.05
    assert abs(sents[1]["hi_start"] - 2.35) < 0.05
    assert abs(sents[1]["hi_end"] - 5.35) < 0.05


def test_prepare_wav_with_imageio_ffmpeg(tmp_path: Path):
    assert Path(get_ffmpeg_path()).exists()
    src = tmp_path / "src.wav"
    dst = tmp_path / "dst.wav"
    t = np.arange(24000 * 3) / 24000
    y = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(str(src), y, 24000, subtype="PCM_16")
    dur = prepare_wav(src, dst, sr=24000)
    assert dst.exists()
    assert abs(dur - 3.0) < 0.1
