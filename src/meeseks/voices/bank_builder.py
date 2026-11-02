"""Large reference voice bank builder for Lahaja (ai4bharat/Lahaja)."""
from __future__ import annotations

import collections
import re
from pathlib import Path
from typing import Any

from ..audio.convert import write_wav16, resample
from .reference import Reference, save_bank

_TAGS = re.compile(r"\[.*?\]")
_DISALLOWED_CHARS = re.compile(r"[0-9A-Za-z\[\]]")


def clean_transcript(verbatim: str) -> str:
    """Strip bracketed acoustic/noise tags and extra whitespace."""
    t = _TAGS.sub(" ", str(verbatim or ""))
    return re.sub(r"\s+", " ", t).strip()


def is_valid_lahaja_clip(row: dict[str, Any]) -> tuple[bool, str]:
    """Validate whether a Lahaja clip qualifies for zero-shot voice cloning bank."""
    scenario = str(row.get("scenario", "")).lower()
    if scenario != "extempore":
        return False, f"scenario is '{scenario}', required 'extempore'"

    dur = float(row.get("duration", 0.0))
    if dur < 5.0 or dur > 10.0:
        return False, f"duration {dur:.1f}s outside [5.0, 10.0]s"

    raw_verbatim = str(row.get("verbatim", ""))
    clean_verb = clean_transcript(raw_verbatim)
    plain_text = re.sub(r"\s+", " ", str(row.get("text", ""))).strip()

    if _DISALLOWED_CHARS.search(clean_verb):
        return False, "contains Latin characters, digits, or unclosed brackets"

    # Ensure nothing was normalized away between verbatim and plain text
    if clean_verb != plain_text:
        return False, "verbatim differs from normalized text"

    return True, clean_verb


def select_diverse_speakers(
    candidates_by_speaker: dict[str, list[dict]],
    num_speakers: int = 100,
    clips_per_speaker: int = 2,
) -> list[dict]:
    """Select clips round-robin over (gender, state) groups to ensure demographic balance."""
    groups: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    speaker_meta: dict[str, dict] = {}

    for sp_id, clips in candidates_by_speaker.items():
        if not clips:
            continue
        first = clips[0]
        gender = str(first.get("gender") or "unknown").strip().title()
        state = str(first.get("native_state") or "unknown").strip().title()
        group_key = (gender, state)
        groups[group_key].append(sp_id)
        speaker_meta[sp_id] = first

    sorted_group_keys = sorted(groups.keys(), key=lambda k: (k[0], k[1]))
    # Sort speakers inside each group deterministically
    for k in sorted_group_keys:
        groups[k].sort()

    chosen_speakers: list[str] = []
    group_indices = {k: 0 for k in sorted_group_keys}
    exhausted = set()

    while len(chosen_speakers) < num_speakers and len(exhausted) < len(sorted_group_keys):
        for k in sorted_group_keys:
            if k in exhausted:
                continue
            idx = group_indices[k]
            spk_list = groups[k]
            if idx < len(spk_list):
                chosen_speakers.append(spk_list[idx])
                group_indices[k] += 1
                if len(chosen_speakers) >= num_speakers:
                    break
            else:
                exhausted.add(k)

    selected_clips = []
    for sp_id in chosen_speakers:
        clips = candidates_by_speaker[sp_id]
        # Choose clips with distinct text
        seen_texts = set()
        count = 0
        for c in clips:
            text = c["cleaned_text"]
            if text in seen_texts:
                continue
            seen_texts.add(text)
            selected_clips.append(c)
            count += 1
            if count >= clips_per_speaker:
                break

    return selected_clips


def build_lahaja_bank(
    out_dir: str | Path,
    bank_csv: str | Path,
    num_speakers: int = 100,
    clips_per_speaker: int = 2,
    split: str = "test",
    dry_run: bool = False,
    progress=print,
) -> list[Reference]:
    """Download or filter Lahaja dataset, select balanced bank, and write 24 kHz WAVs."""
    import datasets
    from datasets import load_dataset

    if progress:
        progress(f"Loading Lahaja dataset (ai4bharat/Lahaja, split='{split}')...")

    ds = load_dataset("ai4bharat/Lahaja", split=split)
    # Avoid torchcodec dependency by casting audio feature to raw binary struct
    if hasattr(ds, "features") and "audio_filepath" in ds.features:
        feats = ds.features.copy()
        feats["audio_filepath"] = {"bytes": datasets.Value("binary"), "path": datasets.Value("string")}
        ds = ds.cast(datasets.Features(feats))

    candidates_by_speaker = collections.defaultdict(list)

    if progress:
        progress(f"Filtering {len(ds)} raw clips for extempore 5-10s clips...")

    for row in ds:
        ok, res = is_valid_lahaja_clip(row)
        if ok:
            sp_id = str(row.get("sp_id") or row.get("speaker_id") or "spk")
            item = dict(row)
            item["cleaned_text"] = res
            item["sp_id"] = sp_id
            candidates_by_speaker[sp_id].append(item)

    selected = select_diverse_speakers(
        candidates_by_speaker,
        num_speakers=num_speakers,
        clips_per_speaker=clips_per_speaker,
    )

    # Calculate statistics
    speaker_set = {c["sp_id"] for c in selected}
    genders = collections.Counter(c.get("gender") for c in selected)
    states = collections.Counter(c.get("native_state") for c in selected)

    if progress:
        progress("=" * 60)
        progress(f"Bank Selection: {len(selected)} clips across {len(speaker_set)} speakers")
        progress(f"Genders: {dict(genders)}")
        progress(f"States ({len(states)}): {dict(states)}")
        progress("=" * 60)

    if dry_run:
        if progress:
            progress("[DRY-RUN] No audio files or bank CSV written.")
        # Return mock References for dry-run preview
        return [
            Reference(
                id=f"{c['sp_id']}_{i}",
                wav=str(c.get("audio_filepath", "")),
                text=c["cleaned_text"],
                speaker=c["sp_id"],
                gender=str(c.get("gender", "")),
                state=str(c.get("native_state", "")),
                duration=float(c.get("duration", 0.0)),
            )
            for i, c in enumerate(selected)
        ]

    out_p = Path(out_dir)
    wavs_dir = out_p / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    references = []
    for idx, c in enumerate(selected, 1):
        sp_id = c["sp_id"]
        ref_id = f"{sp_id}_{idx:03d}"
        dest_wav = wavs_dir / f"{ref_id}.wav"

        # Audio is provided by audio_filepath binary struct or array
        audio_info = c.get("audio_filepath", {})
        if isinstance(audio_info, dict) and "bytes" in audio_info and audio_info["bytes"]:
            import io
            import soundfile as sf
            audio_data, orig_sr = sf.read(io.BytesIO(audio_info["bytes"]))
        elif isinstance(audio_info, dict) and "array" in audio_info:
            audio_data = audio_info["array"]
            orig_sr = audio_info.get("sampling_rate", 24000)
        else:
            path_val = audio_info.get("path") if isinstance(audio_info, dict) else str(audio_info)
            from ..audio.convert import read_audio
            audio_data, orig_sr = read_audio(path_val)

        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        if orig_sr != 24000:
            audio_data = resample(audio_data, orig_sr, 24000)

        write_wav16(dest_wav, audio_data, 24000)
        dur = len(audio_data) / 24000.0

        ref = Reference(
            id=ref_id,
            wav=str(dest_wav.resolve()),
            text=c["cleaned_text"],
            speaker=sp_id,
            text_source="dataset",
            language="hi",
            gender=str(c.get("gender", "")),
            native_language=str(c.get("native_language", "")),
            state=str(c.get("native_state", "")),
            district=str(c.get("native_district", "")),
            source="ai4bharat/Lahaja",
            consent="CC-BY-NC-4.0 (Lahaja Research Redistribution)",
            duration=round(dur, 2),
            notes="Extempore reference clip from Lahaja",
        )
        references.append(ref)

    save_bank(bank_csv, references)
    if progress:
        progress(f"Bank CSV written to {bank_csv} ({len(references)} records)")

    return references
