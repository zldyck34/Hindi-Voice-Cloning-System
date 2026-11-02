"""Join consecutive clips of one speaker into 10-55 s sessions with digital silence."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .convert import read_audio, write_wav16


@dataclass
class SentenceSegment:
    hi_text: str
    hi_start: float
    hi_end: float
    en_text: str = ""
    en_alt: list[str] = field(default_factory=list)


@dataclass
class ComposedSession:
    id: str
    speaker_id: str
    audio_path: str
    duration: float
    sentences: list[SentenceSegment]
    source: dict[str, Any]
    pipeline: dict[str, Any]
    raw_audio: np.ndarray | None = None


def compose_sessions(
    single_clips: list[dict[str, Any]],
    out_audio_dir: str | Path,
    gap_ms: int = 350,
    min_sec: float = 10.0,
    max_sec: float = 55.0,
    sample_rate: int = 24000,
) -> list[dict[str, Any]]:
    """Join consecutive clips of ONE speaker into 10-55 s sessions separated by digital silence.
    
    Produces exact sentence offsets (hi_start, hi_end). Never crossfades.
    """
    out_dir = Path(out_audio_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group clips by speaker preserving sequence
    speaker_groups: dict[str, list[dict[str, Any]]] = {}
    for clip in single_clips:
        sp = clip.get("speaker_id") or clip.get("source", {}).get("voice", "unknown").split("_")[0]
        speaker_groups.setdefault(sp, []).append(clip)

    gap_samples = int(sample_rate * (gap_ms / 1000.0))
    silence = np.zeros(gap_samples, dtype=np.float32)
    gap_sec = round(gap_ms / 1000.0, 3)

    final_records: list[dict[str, Any]] = []

    for sp_id, clips in speaker_groups.items():
        session_idx = 1
        current_batch: list[dict[str, Any]] = []
        current_dur = 0.0

        for clip in clips:
            c_dur = float(clip.get("duration", 0.0))
            projected = current_dur + (gap_sec if current_batch else 0.0) + c_dur
            if current_batch and projected > max_sec:
                # Flush current batch if adding this clip exceeds max_sec
                rec = _build_session(
                    current_batch,
                    sp_id,
                    session_idx,
                    out_dir,
                    silence,
                    gap_ms,
                    sample_rate,
                )
                final_records.append(rec)
                session_idx += 1
                current_batch = [clip]
                current_dur = c_dur
            else:
                current_batch.append(clip)
                current_dur = projected

        if current_batch:
            rec = _build_session(
                current_batch,
                sp_id,
                session_idx,
                out_dir,
                silence,
                gap_ms,
                sample_rate,
            )
            final_records.append(rec)

    return final_records


def _build_session(
    clips: list[dict[str, Any]],
    speaker_id: str,
    session_idx: int,
    out_dir: Path,
    silence: np.ndarray,
    gap_ms: int,
    sample_rate: int,
) -> dict[str, Any]:
    session_id = f"ses-{speaker_id}-{session_idx:04d}"
    rel_audio = f"audio/{session_id}.wav"
    out_path = out_dir / f"{session_id}.wav"

    audio_parts: list[np.ndarray] = []
    sentence_records: list[dict[str, Any]] = []
    pipeline_parts: list[dict[str, Any]] = []

    current_time_sec = 0.0

    for i, clip in enumerate(clips):
        raw_p = clip.get("audio_path") or clip.get("audio")
        if isinstance(raw_p, (str, Path)) and Path(raw_p).exists():
            y, sr = read_audio(raw_p)
            if sr != sample_rate:
                from .convert import resample
                y = resample(y, sr, sample_rate)
        elif "y" in clip:
            y = np.asarray(clip["y"], dtype=np.float32)
        else:
            raise FileNotFoundError(f"Cannot load audio for clip {clip.get('id')}")

        if i > 0:
            audio_parts.append(silence)
            current_time_sec = round(current_time_sec + (gap_ms / 1000.0), 3)

        start_t = round(current_time_sec, 3)
        clip_dur = len(y) / sample_rate
        end_t = round(start_t + clip_dur, 3)
        current_time_sec = end_t

        audio_parts.append(y)

        # Sentences metadata
        hi_text = clip.get("hi_text") or (clip.get("sentences", [{}])[0].get("hi_text", ""))
        sentence_records.append({
            "hi_text": hi_text,
            "hi_start": start_t,
            "hi_end": end_t,
            "en_text": "",
            "en_alt": [],
        })

        pipeline_parts.append({
            "id": clip.get("id"),
            "start": start_t,
            "end": end_t,
            "seed": clip.get("pipeline", {}).get("seed", 0),
        })

    full_audio = np.concatenate(audio_parts) if audio_parts else np.zeros(0, dtype=np.float32)
    write_wav16(out_path, full_audio, sr=sample_rate)
    total_dur = round(len(full_audio) / sample_rate, 3)

    first_clip_src = clips[0].get("source", {})
    return {
        "id": session_id,
        "audio": rel_audio,
        "duration": total_dur,
        "speaker_id": speaker_id,
        "source": {
            "corpus": first_clip_src.get("corpus", "synthetic-llm"),
            "source_file": rel_audio,
            "start": 0.0,
            "end": total_dur,
            "synthetic": True,
            "model": first_clip_src.get("model", "omnivoice:k2-fsa/OmniVoice"),
            "voice": first_clip_src.get("voice", clips[0].get("id")),
        },
        "sentences": sentence_records,
        "hi_words": [],
        "translation_method": "",
        "pipeline": {
            "gap_ms": gap_ms,
            "parts": pipeline_parts,
        },
    }
