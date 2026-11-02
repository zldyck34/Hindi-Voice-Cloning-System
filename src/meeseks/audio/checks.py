"""Audio signal checks, tail trimming, and speaking-rate guards."""
from __future__ import annotations

import numpy as np


def trim_tails(
    audio: np.ndarray,
    sr: int = 24000,
    threshold_db: float = -22.0,
    margin_ms: int = 80,
) -> np.ndarray:
    """Trim low-level diffusion tails, trailing breath, and mumbling BEFORE ASR checking.

    Calculates RMS envelope in 25ms windows with 10ms hops.
    Frames exceeding (peak_db + threshold_db) are considered active speech.
    Cuts after the last speech frame plus margin_ms.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr

    win_len = int(sr * 0.025)
    hop_len = int(sr * 0.010)
    if len(arr) < win_len:
        return arr

    # Calculate frame-level RMS
    num_frames = (len(arr) - win_len) // hop_len + 1
    rms = np.array([
        np.sqrt(np.mean(arr[i * hop_len : i * hop_len + win_len] ** 2))
        for i in range(num_frames)
    ])

    if len(rms) == 0 or np.max(rms) <= 1e-7:
        return arr

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    peak_db = float(np.max(rms_db))
    cutoff_db = peak_db + threshold_db

    is_speech = rms_db > cutoff_db
    if not np.any(is_speech):
        return arr

    # Last frame with active speech
    last_frame = len(is_speech) - 1 - np.argmax(is_speech[::-1])

    margin_samples = int(sr * (margin_ms / 1000.0))
    end_sample = min(len(arr), (last_frame * hop_len + win_len) + margin_samples)

    trimmed = arr[:end_sample].copy()

    # Apply 10ms smooth fade-out to prevent clicks
    fade_len = int(sr * 0.010)
    if len(trimmed) > fade_len:
        trimmed[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    return trimmed


def speaking_rate(text: str, audio_sec: float) -> float:
    """Calculate words per second."""
    if audio_sec <= 0:
        return 0.0
    words = len(str(text or "").split())
    return words / audio_sec


def speaking_rate_ratio(
    gen_text: str,
    gen_sec: float,
    ref_text: str,
    ref_sec: float,
) -> float:
    """Calculate ratio of generated speaking rate to reference speaking rate.

    ratio = rate_gen / rate_ref
    Normal range: [0.5, 1.8].
    """
    gen_rate = speaking_rate(gen_text, gen_sec)
    ref_rate = speaking_rate(ref_text, ref_sec)
    if ref_rate <= 0:
        return 1.0
    return gen_rate / ref_rate


def audio_tail_report(audio: np.ndarray, sr: int = 24000, threshold_db: float = -22.0) -> dict:
    """Compute summary diagnostics on audio duration before and after tail trimming."""
    raw_dur = len(audio) / sr
    trimmed = trim_tails(audio, sr=sr, threshold_db=threshold_db)
    trim_dur = len(trimmed) / sr
    cut_sec = raw_dur - trim_dur
    return {
        "raw_sec": round(raw_dur, 3),
        "trimmed_sec": round(trim_dur, 3),
        "cut_sec": round(cut_sec, 3),
        "cut_ratio": round(cut_sec / raw_dur, 3) if raw_dur > 0 else 0.0,
    }
