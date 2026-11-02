"""Compose single-sentence audio clips into 10-55s clips with digital silence gaps."""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Sequence

import numpy as np

from .convert import read_audio, write_wav16


def compose_speaker_clips(
    records: Sequence[dict],
    audio_root: str | Path,
    out_dir: str | Path,
    min_sec: float = 10.0,
    max_sec: float = 55.0,
    silence_ms: int = 350,
    sr: int = 24000,
) -> tuple[list[dict], dict]:
    """Join single-sentence clips belonging to the same speaker into 10-55 second clips.

    Inserts exact digital silence (350 ms default) between sentences, never crossfading.
    Computes exact sentence-level timestamp boundaries (hi_start, hi_end) for each sentence.

    Args:
        records: List of single-sentence manifest records (from synth stage).
        audio_root: Root directory where single-sentence audio files reside.
        out_dir: Directory where composite audio and records will be written.
        min_sec: Minimum duration target for composed clips.
        max_sec: Hard upper limit for composed clips (headroom for 60s PS limit).
        silence_ms: Duration of true digital silence inserted between sentences.
        sr: Audio sampling rate in Hz.

    Returns:
        A tuple of (composed_records, summary_stats).
    """
    audio_base = Path(audio_root)
    out_p = Path(out_dir)
    comp_audio_dir = out_p / "audio"
    comp_audio_dir.mkdir(parents=True, exist_ok=True)

    # Group single-sentence records by speaker_id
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
            chunk_dur = 0.0

            # Accumulate sentences until reaching target window
            while idx < len(spk_records):
                cand = spk_records[idx]
                dur = cand.get("duration", 0.0)
                add_sec = dur + (gap_sec if chunk_records else 0.0)

                if chunk_records and (chunk_dur + add_sec > max_sec):
                    # Exceeds max duration, seal current chunk
                    break

                chunk_records.append(cand)
                chunk_dur += add_sec
                idx += 1

                if chunk_dur >= min_sec:
                    # Satisfies minimum window
                    break

            if not chunk_records:
                break

            comp_idx += 1
            comp_id = f"comp_{spk}_{comp_idx:04d}"
            rel_audio = f"audio/{comp_id}.wav"
            dest_wav = out_p / rel_audio

            # Read and concatenate waveforms with silence
            audio_pieces = []
            sentence_entries = []
            current_time = 0.0

            for i, rec in enumerate(chunk_records):
                wav_path = audio_base / rec["audio"]
                y, file_sr = read_audio(wav_path)
                s_dur = len(y) / sr

                if i > 0:
                    audio_pieces.append(gap_silence)
                    current_time += gap_sec

                hi_start = round(current_time, 3)
                hi_end = round(current_time + s_dur, 3)
                audio_pieces.append(y)
                current_time = hi_end

                # Extract first sentence metadata
                orig_sent = rec.get("sentences", [{}])[0]
                sentence_entries.append({
                    "hi_text": orig_sent.get("hi_text", ""),
                    "hi_start": hi_start,
                    "hi_end": hi_end,
                    "en_text": orig_sent.get("en_text", ""),
                    "en_alt": list(orig_sent.get("en_alt", [])),
                })

            final_y = np.concatenate(audio_pieces) if audio_pieces else np.array([], dtype=np.float32)
            write_wav16(dest_wav, final_y, sr=sr)
            final_dur = round(len(final_y) / sr, 3)

            comp_record = {
                "id": comp_id,
                "audio": rel_audio,
                "duration": final_dur,
                "speaker_id": spk,
                "source": {
                    "corpus": chunk_records[0]["source"]["corpus"],
                    "source_file": rel_audio,
                    "start": 0.0,
                    "end": final_dur,
                    "synthetic": True,
                    "model": chunk_records[0]["source"]["model"],
                    "voice": spk,
                },
                "sentences": sentence_entries,
                "hi_words": [],
                "translation_method": "",
                "pipeline": {
                    "composed_from": [r["id"] for r in chunk_records],
                    "silence_gap_ms": silence_ms,
                },
            }
            composed_records.append(comp_record)

    total_hours = sum(r["duration"] for r in composed_records) / 3600.0
    stats = {
        "speakers": len(by_speaker),
        "composed_clips": len(composed_records),
        "total_hours": round(total_hours, 4),
        "avg_duration_sec": round(np.mean([r["duration"] for r in composed_records]), 2) if composed_records else 0.0,
    }
    return composed_records, stats
