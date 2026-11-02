import numpy as np

from meeseks.audio.checks import audio_tail_report, speaking_rate, speaking_rate_ratio, trim_tails


def test_trim_tails_removes_low_amplitude_diffusion_mumble():
    sr = 24000
    # 2.0s loud speech tone (0.5 amplitude) followed by 1.0s low-level murmur (0.005 amplitude)
    t_speech = np.arange(int(sr * 2.0)) / sr
    speech = (0.5 * np.sin(2 * np.pi * 300 * t_speech)).astype(np.float32)

    t_tail = np.arange(int(sr * 1.0)) / sr
    tail = (0.005 * np.sin(2 * np.pi * 100 * t_tail)).astype(np.float32)

    y = np.concatenate([speech, tail])
    assert len(y) / sr == 3.0

    # Trimming at -22 dB should cut off the tail, retaining 2.0s speech + 80ms margin
    trimmed = trim_tails(y, sr=sr, threshold_db=-22.0, margin_ms=80)
    trimmed_dur = len(trimmed) / sr

    assert 2.0 <= trimmed_dur < 2.25
    assert trimmed_dur < 3.0


def test_trim_tails_preserves_clean_speech():
    sr = 24000
    t = np.arange(int(sr * 2.5)) / sr
    clean = (0.4 * np.sin(2 * np.pi * 400 * t)).astype(np.float32)
    trimmed = trim_tails(clean, sr=sr)
    assert abs(len(trimmed) / sr - 2.5) < 0.15


def test_speaking_rate_and_ratio():
    text = "मैंने पाँच लाख नहीं तीन लाख रुपये जमा किए"  # 9 words
    dur = 3.0
    rate = speaking_rate(text, dur)
    assert rate == 3.0  # 9 words / 3 sec = 3 words/sec

    # Reference rate: 9 words / 3 sec = 3.0
    # Generated clip: 9 words / 2 sec = 4.5
    ratio = speaking_rate_ratio(text, 2.0, text, 3.0)
    assert abs(ratio - 1.5) < 1e-4


def test_audio_tail_report():
    sr = 24000
    t = np.arange(int(sr * 2.0)) / sr
    y = np.concatenate([0.4 * np.sin(2 * np.pi * 300 * t), np.zeros(sr)])
    rep = audio_tail_report(y, sr=sr)
    assert rep["raw_sec"] == 3.0
    assert rep["trimmed_sec"] < 2.3
    assert rep["cut_sec"] > 0.7
