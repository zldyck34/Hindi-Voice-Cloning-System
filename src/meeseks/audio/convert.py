"""Audio format conversions, ffmpeg processing, and resamplers."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


class AudioError(RuntimeError):
    """Raised when an external audio utility fails."""
    pass


def _need(tool: str) -> None:
    if shutil.which(tool) is None:
        raise AudioError(f"'{tool}' not found. Install ffmpeg (it includes ffprobe) and make sure it is on PATH.")


def probe_duration(path: str | Path) -> float:
    """Duration in seconds of any audio file ffprobe can read (m4a, mp3, wav, ...)."""
    _need("ffprobe")
    p = str(path)
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", p],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise AudioError(f"ffprobe failed on {p}: {r.stderr.strip()}")
    return float(json.loads(r.stdout)["format"]["duration"])


_TRIM = (
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,areverse,"
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,areverse"
)


def prepare_wav(
    in_path: str | Path,
    out_path: str | Path,
    sr: int = 24000,
    trim: bool = True,
    loudnorm: bool = True,
    max_sec: float | None = None,
    pad_end: float = 0.0,
) -> float:
    """Convert input audio to mono 16-bit WAV at `sr`.

    Trims leading and trailing silence, normalises loudness (-23 LUFS),
    optionally truncates to max_sec, and appends silence padding.
    Returns the resulting duration in seconds.
    """
    _need("ffmpeg")
    chain = []
    if trim:
        chain.append(_TRIM)
    if loudnorm:
        chain.append("loudnorm=I=-23:LRA=7:TP=-2")
    if pad_end and pad_end > 0:
        chain.append(f"apad=pad_dur={pad_end}")

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(in_path), "-vn"]
    if chain:
        cmd += ["-af", ",".join(chain)]
    cmd += ["-ac", "1", "-ar", str(sr), "-sample_fmt", "s16"]
    if max_sec:
        cmd += ["-t", str(max_sec)]

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd.append(str(dest))

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AudioError(f"ffmpeg failed on {in_path}: {r.stderr.strip()}")

    info = sf.info(str(dest))
    return info.frames / info.samplerate


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an audio file into a 1D float32 numpy array and return (waveform, sample_rate)."""
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return np.asarray(y, dtype=np.float32), sr


def write_wav16(path: str | Path, y: np.ndarray, sr: int = 24000) -> None:
    """Write waveform as 16-bit PCM mono WAV at specified sample rate."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    sf.write(str(dest), arr, sr, subtype="PCM_16")


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample 1D audio array from sr_in to sr_out using polyphase filtering."""
    if sr_in == sr_out:
        return np.asarray(y, dtype=np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(int(sr_in), int(sr_out))
    up = int(sr_out) // g
    down = int(sr_in) // g
    return resample_poly(np.asarray(y, dtype=np.float32), up, down).astype(np.float32)
