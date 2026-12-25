"""Loudness, clipping and noise measurements read from a WAV file."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

DEFAULT_SNR_DB = 35.0  # used when a clip has no quiet part to compare with


def _metrics_without_signal(duration: float = 0.0, sample_rate: int = 24000, channels: int = 1, bit_depth: int = 16) -> dict[str, Any]:
    return {
        "duration": duration,
        "sample_rate": sample_rate,
        "channels": channels,
        "bit_depth": bit_depth,
        "snr_db": "",
        "rms_db": "",
        "peak_db": "",
        "clipping_ratio": "0.0",
    }


def _decibels(level: float) -> float:
    return float(round(20.0 * np.log10(level + 1e-9), 2))


def _estimate_snr_db(y: np.ndarray, sr: int) -> float:
    """Compare the loud 20 ms frames (speech) with the quiet ones (background)."""
    frame_len = int(sr * 0.02)
    hop = int(sr * 0.01)
    if len(y) < frame_len:
        return DEFAULT_SNR_DB

    frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop]
    frame_rms = np.sqrt(np.mean(frames**2, axis=-1) + 1e-12)
    speech_level = np.percentile(frame_rms, 90)
    speech = frame_rms[frame_rms >= speech_level * 0.1]
    noise = frame_rms[frame_rms < speech_level * 0.02]
    if len(speech) == 0 or len(noise) == 0:
        return DEFAULT_SNR_DB
    return float(round(float(20.0 * np.log10(np.mean(speech) / (np.mean(noise) + 1e-9))), 2))


def extract_audio_dsp_metrics(wav_path: Path) -> dict[str, Any]:
    """Measure a WAV file. A missing or unreadable file gives blank metrics instead of an error."""
    if not wav_path.exists():
        return _metrics_without_signal()

    try:
        info = sf.info(str(wav_path))
        sr = info.samplerate
        bit_depth = 16 if "16" in info.subtype else 24 if "24" in info.subtype else 32

        y, _ = sf.read(str(wav_path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        duration = round(len(y) / sr if sr > 0 else 0.0, 3)
        if len(y) == 0:
            return _metrics_without_signal(duration, sr, info.channels, bit_depth)

        return {
            "duration": duration,
            "sample_rate": sr,
            "channels": info.channels,
            "bit_depth": bit_depth,
            "snr_db": _estimate_snr_db(y, sr),
            "rms_db": _decibels(float(np.sqrt(np.mean(y**2) + 1e-12))),
            "peak_db": _decibels(float(np.max(np.abs(y)))),
            "clipping_ratio": float(round(float(np.mean(np.abs(y) >= 0.999)), 6)),
        }
    except Exception:
        return _metrics_without_signal()
