"""Low-level audio verification checks, tail/lead-in trimming, and speaking rate analysis."""
from __future__ import annotations

import numpy as np


def trim_silence_and_tails(
    y: np.ndarray,
    sr: int = 24000,
    db_thresh: float = -22.0,
    margin_ms: int = 80,
    fade_ms: int = 5,
    lead_silence_ms: int = 50,
    tail_silence_ms: int = 100,
    max_sec: float | None = 60.0,
) -> np.ndarray:
    """Trim low-level tails and lead-ins before ASR check.
    
    Frames more than 22 dB below typical speech are trimmed, preserving an 80 ms margin,
    5 ms fades, and adding 50 ms lead and 100 ms tail of true digital silence.
    """
    if len(y) == 0:
        return y

    # Compute short-time energy in 20 ms windows (vectorized sliding window)
    frame_len = int(sr * 0.020)
    hop_len = int(sr * 0.010)
    if len(y) < frame_len:
        return y

    frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop_len]
    rms = np.sqrt(np.mean(frames.astype(np.float32, copy=False)**2, axis=-1) + 1e-12)

    # Reference speech level (90th percentile of RMS)
    ref_rms = float(np.percentile(rms, 90))
    if ref_rms < 1e-6:
        return y  # Entirely silent or near silent

    rms_db = 20.0 * np.log10(rms / (ref_rms + 1e-12))
    speech_frames = np.where(rms_db >= db_thresh)[0]
    if len(speech_frames) == 0:
        return y

    first_frame = speech_frames[0]
    last_frame = speech_frames[-1]

    # Convert frames back to sample indices
    start_sample = max(0, first_frame * hop_len - int(sr * (margin_ms / 1000.0)))
    end_sample = min(len(y), (last_frame * hop_len + frame_len) + int(sr * (margin_ms / 1000.0)))

    trimmed = y[start_sample:end_sample].copy()
    if len(trimmed) == 0:
        return y

    # Apply 5 ms linear fade-in and fade-out
    fade_len = int(sr * (fade_ms / 1000.0))
    if len(trimmed) > 2 * fade_len and fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        trimmed[:fade_len] *= fade_in
        trimmed[-fade_len:] *= fade_out

    # Add digital silence lead (50 ms) and tail (100 ms)
    lead_silence = np.zeros(int(sr * (lead_silence_ms / 1000.0)), dtype=np.float32)
    tail_silence = np.zeros(int(sr * (tail_silence_ms / 1000.0)), dtype=np.float32)

    res = np.concatenate([lead_silence, trimmed, tail_silence])
    if max_sec is not None and len(res) > int(sr * max_sec):
        res = res[: int(sr * max_sec)]
    return res


def check_speaking_rate(
    gen_text: str,
    gen_dur: float,
    ref_text: str,
    ref_dur: float,
    bounds: tuple[float, float] = (0.5, 1.8),
) -> tuple[bool, float, str]:
    """Check speaking rate ratio (characters/sec) of generated audio against reference audio."""
    if gen_dur <= 0.0 or ref_dur <= 0.0:
        return False, 0.0, "duration <= 0"

    # Count non-whitespace characters
    gen_chars = len("".join(gen_text.split()))
    ref_chars = len("".join(ref_text.split()))

    if ref_chars == 0 or gen_chars == 0:
        return True, 1.0, "empty text"

    gen_rate = gen_chars / gen_dur
    ref_rate = ref_chars / ref_dur
    ratio = gen_rate / (ref_rate + 1e-12)

    lo, hi = bounds
    if ratio < lo:
        return False, ratio, f"speaking rate ratio {ratio:.2f} < {lo:.1f} (too slow)"
    if ratio > hi:
        return False, ratio, f"speaking rate ratio {ratio:.2f} > {hi:.1f} (too fast)"

    return True, ratio, "ok"


def is_silent_or_invalid_len(
    y: np.ndarray,
    sr: int = 24000,
    min_sec: float = 0.3,
    max_sec: float = 60.0,
) -> tuple[bool, str]:
    """Check if audio is silent or duration is outside acceptable bounds."""
    dur = len(y) / sr
    if dur < min_sec:
        return True, f"audio duration {dur:.2f}s < minimum {min_sec}s"
    if dur > max_sec:
        return True, f"audio duration {dur:.2f}s > maximum {max_sec}s"
    if np.max(np.abs(y)) < 1e-4:
        return True, "audio is completely silent"
    return False, "ok"
