"""Builds the Hugging Face dataset folder in the layout the Sarvam Part A specification asks for."""
from __future__ import annotations

import csv
import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

from ..schema import read_jsonl, write_jsonl
from .audio_metrics import extract_audio_dsp_metrics
from .clip_details import (
    ClipSources,
    clip_category,
    clip_texts,
    quality_scores,
    reference_voice_id,
    seed_text_id,
    tts_model_name,
)
from .dataset_card import README_TEMPLATE

Row = dict[str, Any]

SEED_CORPUS_ID = "hindi_seed_text_corpus_v1"
MANIFEST_NAMES = ("manifest.jsonl", "synth_manifest.jsonl", "composed_manifest.jsonl")


def prepare_hf_dataset(
    source_dir: str | Path,
    out_dir: str | Path,
    prefix: str = "rec-vc-",
    digits: int = 6,
    refs_dir: str | Path | None = None,
    seed_texts_file: str | Path | None = None,
) -> Row:
    """Export the clips in source_dir as a dataset, renumbered rec-vc-000001, rec-vc-000002, ...

    Writes to out_dir:
    - audio/synthetic/             the clips
    - metadata.csv                 one row per clip with all quality scores
    - manifest.jsonl               the official Section 5.2 manifest, with nothing extra in it
    - seed_texts/                  the sentences the clips were generated from
    - reference_audio/             the voices that were cloned, where available
    - provenance/                  where each file came from, and file hashes
    - README.md                    dataset card
    """
    source, out = Path(source_dir), Path(out_dir)
    for folder in ("audio/synthetic", "seed_texts", "reference_audio/synthetic_voice_refs", "provenance"):
        (out / folder).mkdir(parents=True, exist_ok=True)

    records = read_jsonl(_find_manifest(source))
    if not records:
        return {"records": 0, "out_dir": str(out)}

    attempts = _load_logs_by_id(source, "attempts.jsonl")
    synths = _load_logs_by_id(source, "synth_manifest.jsonl")
    voice_dirs = _reference_voice_dirs(source, refs_dir)
    digits = max(digits, len(str(len(records))))

    manifest: list[Row] = []
    metadata: list[Row] = []
    sources: list[Row] = []
    generations: list[Row] = []
    hashes: list[Row] = []
    seed_texts: dict[str, str] = {}
    speaker_voices: dict[str, str] = {}

    for position, record in enumerate(records, start=1):
        clip_id = f"{prefix}{position:0{digits}d}"
        audio_path = f"audio/synthetic/{clip_id}.wav"
        audio_hash = _copy_clip(source, record.get("audio", ""), out / audio_path)
        if audio_hash:
            hashes.append(_hash_row(clip_id, "final_audio", audio_path, audio_hash, out / audio_path))

        audio = extract_audio_dsp_metrics(out / audio_path)
        duration = round(float(audio.get("duration") or record.get("duration") or 0.0), 3)
        src = ClipSources.collect(record, attempts, synths)
        hindi, english = clip_texts(record)
        speaker_id = str(record.get("speaker_id") or "unknown")
        seed_id = seed_text_id(src, position)
        voice_id = reference_voice_id(src, speaker_id, position)
        model = tts_model_name(src)
        scores = quality_scores(src, hindi, duration)

        seed_texts[seed_id] = hindi
        speaker_voices[speaker_id] = voice_id
        _copy_reference_voice(voice_id, voice_dirs, out / "reference_audio")

        entry = _manifest_entry(record, clip_id, audio_path, duration, speaker_id, model, voice_id, hindi, english)
        manifest.append(entry)
        metadata.append({
            "audio": audio_path,
            "file_name": audio_path,
            "id": clip_id,
            "seedid": seed_id,
            "reference_id": voice_id,
            "speaker_id": speaker_id,
            "text": hindi,
            "en_text": english,
            "category": clip_category(src),
            **_metadata_scores(scores, audio, duration),
            "tts_model": str(model),
            "seed": str(scores["seed"]),
        })
        sources.append(_source_row(clip_id, entry, audio_hash, audio))
        generations.append(_generation_row(clip_id, audio_path, seed_id, voice_id, model, scores, audio))

    if seed_texts_file and Path(seed_texts_file).exists():
        seed_texts.update(_read_seed_texts(Path(seed_texts_file)))

    _write_seed_texts(out / "seed_texts", seed_texts)
    _write_csv(out / "metadata.csv", metadata)
    write_jsonl(out / "manifest.jsonl", manifest)
    _write_provenance(out, sources, generations, speaker_voices, hashes)
    (out / "README.md").write_text(README_TEMPLATE, encoding="utf-8")

    return {
        "records": len(manifest),
        "total_hours": round(sum(entry["duration"] for entry in manifest) / 3600.0, 4),
        "out_dir": str(out),
        "first_id": manifest[0]["id"],
        "last_id": manifest[-1]["id"],
        "metadata_path": str(out / "metadata.csv"),
        "manifest_path": str(out / "manifest.jsonl"),
        "seed_texts_path": str(out / "seed_texts" / "seed_texts.csv"),
    }


# Reading what the pipeline produced


def _find_manifest(source: Path) -> Path:
    for name in MANIFEST_NAMES:
        if (source / name).exists():
            return source / name
    raise FileNotFoundError(f"No manifest.jsonl, synth_manifest.jsonl, or composed_manifest.jsonl found in {source}")


def _load_logs_by_id(source: Path, filename: str) -> dict[str, Row]:
    """Merge every copy of a log into one lookup; later folders win for the same id."""
    rows: dict[str, Row] = {}
    for folder in (source, source / "single_clips", source.parent / "single_clips", source.parent):
        if (folder / filename).exists():
            rows.update({row["id"]: row for row in read_jsonl(folder / filename) if row.get("id")})
    return rows


def _reference_voice_dirs(source: Path, refs_dir: str | Path | None) -> list[Path]:
    dirs = [Path(refs_dir)] if refs_dir else []
    return dirs + [
        source / "reference_audio" / "synthetic_voice_refs",
        source / "reference_audio",
        source / "data" / "bank",
        source / "data" / "refs",
        Path("data/bank"),
        Path("data/refs"),
    ]


def _read_seed_texts(path: Path) -> dict[str, str]:
    """Read extra {id: text} pairs from a .jsonl or .csv file; any other file type is ignored."""
    if path.suffix == ".jsonl":
        rows, id_columns = read_jsonl(path), ("id", "seedid")
    elif path.suffix == ".csv":
        with open(path, "r", encoding="utf-8") as f:
            rows, id_columns = list(csv.DictReader(f)), ("seedid", "id")
    else:
        return {}

    texts = {}
    for row in rows:
        seed_id = row.get(id_columns[0]) or row.get(id_columns[1])
        text = row.get("text") or row.get("hi_text")
        if seed_id and text:
            texts[str(seed_id)] = str(text).strip()
    return texts


# Copying audio


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hard links save disk space but do not work across drives."""
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def _copy_clip(source: Path, audio: str, dst: Path) -> str:
    """Copy a clip into the dataset and return its hash, or "" if the clip cannot be found."""
    name = Path(audio).name
    candidates = (source / audio, source / "audio" / name, source / "audio" / "synthetic" / name, source / name, Path(audio))
    clip = next((c for c in candidates if c.is_file()), None)
    if clip is None:
        return ""
    if dst.exists():
        dst.unlink()
    _link_or_copy(clip, dst)
    return _sha256(dst)


def _copy_reference_voice(voice_id: str, voice_dirs: list[Path], reference_root: Path) -> None:
    candidates = (path for folder in voice_dirs for path in (folder / f"{voice_id}.wav", folder / voice_id))
    voice = next((c for c in candidates if c.is_file()), None)
    if voice is None:
        return
    for folder in (reference_root / "synthetic_voice_refs", reference_root):
        if not (folder / f"{voice_id}.wav").exists():
            _link_or_copy(voice, folder / f"{voice_id}.wav")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# Building rows


def _format_metric(value: Any, decimals: int) -> str:
    """Fixed number of decimals; blank for a missing, infinite or NaN value."""
    if value is None or value == "":
        return ""
    try:
        number = float(value)
    except (ValueError, TypeError):
        return str(value)
    return f"{number:.{decimals}f}" if -1e9 < number < 1e9 else ""


def _metadata_scores(scores: Row, audio: Row, duration: float) -> Row:
    def count(key: str) -> str:
        return "" if scores[key] is None else str(scores[key])

    return {
        "cer": _format_metric(scores["cer"], 4),
        "wer": _format_metric(scores["wer"], 4),
        "asr_text": str(scores["asr_text"]),
        "keys_total": count("keys_total"),
        "keys_found": count("keys_found"),
        "key_accuracy": _format_metric(scores["key_accuracy"], 3),
        "speaker_similarity": _format_metric(scores["speaker_similarity"], 4),
        "speaking_rate_ratio": _format_metric(scores["speaking_rate_ratio"], 4),
        "gen_cps": _format_metric(scores["gen_cps"], 2),
        "ref_cps": _format_metric(scores["ref_cps"], 2),
        "duration": _format_metric(duration, 3),
        "snr_db": _format_metric(audio["snr_db"], 2),
        "rms_db": _format_metric(audio["rms_db"], 2),
        "peak_db": _format_metric(audio["peak_db"], 2),
        "clipping_ratio": _format_metric(audio["clipping_ratio"], 6),
        "sample_rate": str(audio["sample_rate"]),
        "channels": str(audio["channels"]),
        "bit_depth": str(audio["bit_depth"]),
        "gen_sec": _format_metric(scores["gen_sec"], 3),
        "rtf": _format_metric(scores["rtf"], 3),
        "attempts": str(scores["attempts"]),
        "first_try": scores["first_try"],
        "status": str(scores["status"]),
        "filter_reason": str(scores["filter_reason"]),
    }


def _manifest_entry(
    record: Row, clip_id: str, audio_path: str, duration: float, speaker_id: str,
    model: Any, voice_id: str, hindi: str, english: str,
) -> Row:
    source = record.get("source", {})
    return {
        "id": clip_id,
        "audio": audio_path,
        "duration": duration,
        "speaker_id": speaker_id,
        "source": {
            "corpus": source.get("corpus", SEED_CORPUS_ID),
            "source_file": audio_path,
            "start": float(source.get("start", 0.0)),
            "end": float(source.get("end", duration)),
            "synthetic": True,
            "model": model,
            "voice": voice_id,
        },
        "sentences": [_manifest_sentence(s, duration) for s in record.get("sentences", [])]
        or [{"hi_text": hindi, "hi_start": 0.0, "hi_end": duration, "en_text": english}],
        "hi_words": record.get("hi_words", []),
        "translation_method": record.get("translation_method", "human_translated_and_reviewed"),
    }


def _manifest_sentence(sentence: Row, duration: float) -> Row:
    entry = {
        "hi_text": sentence.get("hi_text", ""),
        "hi_start": sentence.get("hi_start", 0.0),
        "hi_end": sentence.get("hi_end", duration),
        "en_text": sentence.get("en_text", ""),
    }
    if "en_alt" in sentence:
        entry["en_alt"] = sentence["en_alt"]
    return entry


def _source_row(clip_id: str, entry: Row, audio_hash: str, audio: Row) -> Row:
    return {
        "source_id": clip_id,
        "corpus_id": entry["source"]["corpus"],
        "source_file": entry["audio"],
        "sha256": audio_hash,
        "duration": entry["duration"],
        "sample_rate": audio["sample_rate"],
        "channels": audio["channels"],
        "container": "wav",
        "sample_format": "s16",
        "speaker_id": entry["speaker_id"],
    }


def _generation_row(clip_id: str, audio_path: str, seed_id: str, voice_id: str, model: Any, scores: Row, audio: Row) -> Row:
    voice_scores = ("cer", "wer", "keys_total", "keys_found", "key_accuracy", "speaker_similarity", "speaking_rate_ratio", "gen_cps", "ref_cps")
    run_details = ("gen_sec", "rtf", "attempts", "first_try", "status", "filter_reason", "seed")
    return {
        "record_id": clip_id,
        "seed_corpus_id": SEED_CORPUS_ID,
        "seed_text_file": "seed_texts/seed_texts.csv",
        "seed_text_id": seed_id,
        "reference_audio_id": voice_id,
        "reference_audio_file": f"reference_audio/synthetic_voice_refs/{voice_id}.wav",
        "generated_audio_file": audio_path,
        "model": model,
        "voice": voice_id,
        **{key: scores[key] for key in voice_scores},
        **{key: audio[key] for key in ("snr_db", "rms_db", "peak_db", "clipping_ratio")},
        **{key: scores[key] for key in run_details},
    }


def _hash_row(record_id: str, kind: str, relative_path: str, sha256: str, path: Path) -> Row:
    return {
        "record_id": record_id,
        "artifact_type": kind,
        "relative_path": relative_path,
        "sha256": sha256,
        "size_bytes": path.stat().st_size,
    }


# Writing files


def _write_csv(path: Path, rows: list[Row]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_seed_texts(folder: Path, seed_texts: dict[str, str]) -> None:
    rows = [{"seedid": seed_id, "text": text} for seed_id, text in sorted(seed_texts.items())]
    for name in ("seed_texts.csv", "records_used.csv"):
        _write_csv(folder / name, rows)


def _write_provenance(
    out: Path, sources: list[Row], generations: list[Row], speaker_voices: dict[str, str], clip_hashes: list[Row],
) -> None:
    folder = out / "provenance"
    write_jsonl(folder / "corpus_registry.jsonl", [{
        "corpus_id": SEED_CORPUS_ID,
        "corpus_type": "seed_text",
        "description": "Curated Hindi seed texts used for voice-cloning generation",
        "version": "1.0.0",
        "origin": "internal_curated",
        "archive_path": "seed_texts/seed_texts.csv",
        "license_status": "internal_created",
    }])
    write_jsonl(folder / "source_registry.jsonl", sources)
    write_jsonl(folder / "speaker_registry.jsonl", [
        {
            "speaker_id": speaker,
            "speaker_type": "synthetic",
            "voice_profile_id": voice,
            "clone_reference_id": voice,
            "human_speaker_counted": False,
        }
        for speaker, voice in sorted(speaker_voices.items())
    ])
    write_jsonl(folder / "generation_registry.jsonl", generations)
    _write_csv(folder / "artifact_hashes.csv", clip_hashes + [
        _hash_row("ROOT", kind, name, _sha256(out / name), out / name)
        for kind, name in (
            ("official_manifest", "manifest.jsonl"),
            ("metadata_table", "metadata.csv"),
            ("seed_texts_archive", "seed_texts/seed_texts.csv"),
        )
    ])
