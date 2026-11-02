"""Audio conversion, tail trimming, pace checking, and session clip composition."""
from __future__ import annotations

import collections
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf


# ---------------------------------------------------------------------------
# Audio Conversion, I/O & Resampling
# ---------------------------------------------------------------------------

def read_audio(path: str | Path, target_sr: int = 24000) -> tuple[np.ndarray, int]:
    """Read an audio file, convert to mono float32, and resample if necessary."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != target_sr:
        mono = resample(mono, sr, target_sr)
        sr = target_sr
    return mono, sr


def write_wav16(path: str | Path, y: np.ndarray, sr: int = 24000) -> None:
    """Write float32 numpy array to a standard mono 16-bit PCM WAV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    y_clipped = np.clip(y, -1.0, 1.0)
    sf.write(str(p), y_clipped, sr, subtype="PCM_16")


def probe_duration(path: str | Path) -> float:
    """Get exact duration of an audio file in seconds via soundfile, falling back to ffprobe."""
    try:
        info = sf.info(str(path))
        return float(info.duration)
    except Exception:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(res.stdout.strip())


def resample(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio signal using scipy.signal.resample_poly."""
    import math
    from scipy.signal import resample_poly

    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(y, up, down).astype(np.float32)


_TRIM = (
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,areverse,"
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,areverse"
)


def prepare_wav(
    src_path: str | Path,
    dst_path: str | Path,
    sr: int = 24000,
    trim: bool = True,
    loudnorm: bool = True,
    max_sec: float | None = None,
    pad_end_sec: float = 0.0,
    trim_silence: bool | None = None,
) -> float:
    """Convert input audio to mono 16-bit WAV at `sr` using ffmpeg."""
    if trim_silence is not None:
        trim = trim_silence

    chain = []
    if trim:
        chain.append(_TRIM)
    if loudnorm:
        chain.append("loudnorm=I=-23:LRA=7:TP=-2")
    if pad_end_sec and pad_end_sec > 0:
        chain.append(f"apad=pad_dur={pad_end_sec}")

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_path), "-vn"]
    if chain:
        cmd += ["-af", ",".join(chain)]
    cmd += ["-ac", "1", "-ar", str(sr), "-sample_fmt", "s16"]
    if max_sec:
        cmd += ["-t", str(max_sec)]

    dest = Path(dst_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd.append(str(dest))

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src_path}: {r.stderr.strip()}")

    info = sf.info(str(dest))
    return float(info.frames / info.samplerate)


# ---------------------------------------------------------------------------
# Audio Checks: Tail Trimming & Speaking Rate
# ---------------------------------------------------------------------------

def trim_tails(
    y: np.ndarray,
    sr: int = 24000,
    threshold_db: float = -22.0,
    margin_ms: int = 80,
    frame_ms: int = 20,
) -> tuple[np.ndarray, dict]:
    """Trim low-level trailing audio before running ASR verification."""
    if len(y) == 0:
        return y, {"trimmed_sec": 0.0, "trimmed": False, "reason": "empty"}

    frame_len = int(sr * (frame_ms / 1000.0))
    margin_len = int(sr * (margin_ms / 1000.0))
    orig_dur = len(y) / sr

    peak = np.max(np.abs(y))
    if peak < 1e-6:
        return y, {"trimmed_sec": 0.0, "trimmed": False, "reason": "silence"}

    n_frames = len(y) // frame_len
    if n_frames == 0:
        return y, {"trimmed_sec": 0.0, "trimmed": False, "reason": "too_short"}

    rms_frames = []
    for i in range(n_frames):
        frame = y[i * frame_len : (i + 1) * frame_len]
        rms = np.sqrt(np.mean(frame**2))
        rms_frames.append(rms)

    max_rms = max(rms_frames)
    if max_rms < 1e-6:
        return y, {"trimmed_sec": 0.0, "trimmed": False, "reason": "low_rms"}

    cutoff_rms = max_rms * (10 ** (threshold_db / 20.0))

    last_active_frame = 0
    for i in range(n_frames - 1, -1, -1):
        if rms_frames[i] >= cutoff_rms:
            last_active_frame = i
            break

    cut_idx = min(len(y), (last_active_frame + 1) * frame_len + margin_len)
    trimmed_y = y[:cut_idx].copy()

    # Apply 10ms smooth fade-out
    fade_len = min(int(sr * 0.010), len(trimmed_y))
    if fade_len > 0:
        fade = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        trimmed_y[-fade_len:] *= fade

    trimmed_dur = len(trimmed_y) / sr
    diff = orig_dur - trimmed_dur

    return trimmed_y, {
        "orig_sec": orig_dur,
        "trimmed_sec": trimmed_dur,
        "diff_sec": diff,
        "trimmed": diff > 0.01,
    }


def speaking_rate(text: str, duration_sec: float) -> float:
    """Calculate speaking rate in words per second."""
    if duration_sec <= 0:
        return 0.0
    words = [w for w in text.split() if w.strip()]
    return len(words) / float(duration_sec)


def speaking_rate_ratio(
    synth_text: str,
    synth_dur: float,
    ref_text: str,
    ref_dur: float,
) -> float:
    """Calculate ratio of synthetic speaking rate to reference speaking rate."""
    r_synth = speaking_rate(synth_text, synth_dur)
    r_ref = speaking_rate(ref_text, ref_dur)
    if r_ref <= 0.0:
        return 1.0
    return r_synth / r_ref


def audio_tail_report(y: np.ndarray, sr: int = 24000) -> dict:
    """Produce analytical diagnostic of audio ending characteristics."""
    if len(y) == 0:
        return {"duration": 0.0, "tail_rms_db": -99.0}
    dur = len(y) / sr
    tail_len = min(len(y), int(sr * 0.5))
    tail_rms = np.sqrt(np.mean(y[-tail_len:] ** 2))
    overall_rms = np.sqrt(np.mean(y**2))

    tail_db = 20 * np.log10(tail_rms + 1e-9)
    rel_db = 20 * np.log10((tail_rms + 1e-9) / (overall_rms + 1e-9))
    return {
        "duration": dur,
        "tail_rms_db": tail_db,
        "tail_relative_db": rel_db,
    }


# ---------------------------------------------------------------------------
# Audio Clip Composition (Joining Sentences with Digital Silence)
# ---------------------------------------------------------------------------

def compose_speaker_clips(
    records: Sequence[dict],
    audio_root: str | Path,
    out_dir: str | Path,
    min_sec: float = 10.0,
    max_sec: float = 55.0,
    silence_ms: int = 350,
    sr: int = 24000,
) -> tuple[list[dict], dict]:
    """Join single-sentence clips belonging to the same speaker into 10-55s clips.
    Inserts exact digital silence (350 ms default) between sentences, never crossfading.
    Computes exact sentence-level timestamp boundaries (hi_start, hi_end).
    """
    audio_base = Path(audio_root)
    out_p = Path(out_dir)
    comp_audio_dir = out_p / "audio"
    comp_audio_dir.mkdir(parents=True, exist_ok=True)

    by_speaker = collections.defaultdict(list)
    for r in records:
        spk = r.get("speaker_id") or "unknown"
        by_speaker[spk].append(r)

    composed_records = []
    gap_samples = int(sr * (silence_ms / 1000.0))
    gap_silence = np.zeros(gap_samples, dtype=np.float32)
    gap_sec = round(gap_samples / sr, 3)

    comp_idx = 0

    for spk, spk_records in sorted(by_speaker.items(), key=lambda x: str(x[0])):
        idx = 0
        while idx < len(spk_records):
            chunk_records = []
            accum_dur = 0.0

            while idx < len(spk_records):
                cand = spk_records[idx]
                cand_dur = float(cand.get("duration", 0.0))
                added_dur = cand_dur + (gap_sec if chunk_records else 0.0)

                if chunk_records and (accum_dur + added_dur > max_sec):
                    break

                chunk_records.append(cand)
                accum_dur += added_dur
                idx += 1

                if accum_dur >= min_sec:
                    break

            if not chunk_records:
                break

            comp_id = f"comp_{spk}_{comp_idx:03d}"
            comp_idx += 1
            dst_wav = comp_audio_dir / f"{comp_id}.wav"

            audio_segments = []
            sentences = []
            cur_time = 0.0

            for s_idx, r in enumerate(chunk_records):
                if s_idx > 0:
                    audio_segments.append(gap_silence)
                    cur_time += gap_sec

                wav_rel = r.get("audio", "")
                wav_path = audio_base / wav_rel if not Path(wav_rel).is_absolute() else Path(wav_rel)

                data, _ = read_audio(wav_path, target_sr=sr)
                audio_segments.append(data)

                dur_s = len(data) / sr
                s_start = round(cur_time, 3)
                s_end = round(cur_time + dur_s, 3)

                sub_sentences = r.get("sentences", [])
                if sub_sentences:
                    for sub_s in sub_sentences:
                        sentences.append({
                            "hi_text": sub_s.get("hi_text", ""),
                            "hi_start": s_start,
                            "hi_end": s_end,
                            "en_text": sub_s.get("en_text"),
                            "en_alt": sub_s.get("en_alt"),
                        })
                else:
                    sentences.append({
                        "hi_text": r.get("text", r.get("hi_text", "")),
                        "hi_start": s_start,
                        "hi_end": s_end,
                        "en_text": None,
                        "en_alt": None,
                    })

                cur_time += dur_s

            final_audio = np.concatenate(audio_segments)
            write_wav16(dst_wav, final_audio, sr=sr)
            total_duration = round(len(final_audio) / sr, 3)

            first_source = chunk_records[0].get("source", {})
            composed_rec = {
                "id": comp_id,
                "audio": f"audio/{comp_id}.wav",
                "duration": total_duration,
                "speaker_id": spk,
                "source": {
                    "corpus": first_source.get("corpus", "synthetic-llm"),
                    "source_file": f"{comp_id}.wav",
                    "start": 0.0,
                    "end": total_duration,
                    "synthetic": True,
                    "model": first_source.get("model", "k2-fsa/OmniVoice"),
                    "voice": first_source.get("voice", spk),
                },
                "sentences": sentences,
                "hi_words": [],
                "translation_method": None,
            }
            composed_records.append(composed_rec)

    stats = {
        "input_single_clips": len(records),
        "composed_clips": len(composed_records),
        "total_composed_hours": sum(r["duration"] for r in composed_records) / 3600.0,
    }
    return composed_records, stats
