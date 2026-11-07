"""Hugging Face Hub dataset preparation, sequential ordering, and synchronization."""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

from .schema import read_jsonl, write_jsonl


README_TEMPLATE = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: metadata.csv
dataset_info:
  features:
  - name: audio
    dtype: audio
  - name: file_name
    dtype: string
  - name: id
    dtype: string
  - name: transcription
    dtype: string
  - name: duration
    dtype: float32
  - name: speaker_id
    dtype: string
  - name: en_text
    dtype: string
  - name: category
    dtype: string
task_categories:
- text-to-speech
- automatic-speech-recognition
language:
- hi
tags:
- audio
- speech
- hindi
- voice-cloning
- speech-to-speech-translation
- sarvam-ai
- inter-iit
size_categories:
- 1K<n<100K
license: cc-by-4.0
---

# Hindi Voice-Cloned Speech Dataset (Mr. Meeseks)

This dataset contains verified, high-fidelity synthetic conversational Hindi speech created using zero-shot voice cloning.
All recordings adhere strictly to the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** Section 5.2 guidelines:
- **Audio Format**: Mono 16-bit PCM WAV at 24,000 Hz.
- **Transcript Format**: 100% Devanagari script (0 Latin characters, 0 Arabic digits, valid terminal punctuation).
- **Inter-Sentence Gaps**: Exactly 350 ms of digital silence without crossfade.

### Dataset Structure
- `audio/`: Contains the ordered WAV audio files (`vc_0001.wav`, `vc_0002.wav`, ...).
- `metadata.csv`: Audio viewer compatible metadata index.
- `manifest.jsonl`: Full Section 5.2 manifest containing sentence alignments, speaker metadata, and translation provenance.
"""


def prepare_hf_dataset(
    source_dir: str | Path,
    out_dir: str | Path,
    prefix: str = "vc_",
    digits: int = 4,
) -> dict[str, Any]:
    """Format and stage dataset with sequentially ordered IDs (vc_0001, vc_0002...).
    
    Generates:
    - out_dir/audio/vc_0001.wav ...
    - out_dir/metadata.csv (Hugging Face Audio viewer compatible)
    - out_dir/manifest.jsonl (Section 5.2 compliant)
    - out_dir/README.md (Dataset card with interactive audio viewer)
    """
    src_p = Path(source_dir)
    out_p = Path(out_dir)
    audio_out = out_p / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    manifest_p = src_p / "manifest.jsonl"
    if not manifest_p.exists():
        manifest_p = src_p / "synth_manifest.jsonl"
    if not manifest_p.exists():
        raise FileNotFoundError(f"No manifest.jsonl found in {src_p}")

    records = read_jsonl(manifest_p)
    if not records:
        return {"records": 0, "out_dir": str(out_p)}

    # Ensure padding accommodates total count (e.g. if > 9999 clips, expand digits)
    actual_digits = max(digits, len(str(len(records))))

    new_records: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(records, start=1):
        seq_id = f"{prefix}{idx:0{actual_digits}d}"
        new_filename = f"{seq_id}.wav"
        rel_audio_path = f"audio/{new_filename}"
        dst_audio = audio_out / new_filename

        # Locate source audio
        src_audio_rel = rec.get("audio", "")
        src_audio = src_p / src_audio_rel
        if not src_audio.exists():
            # Try audio subdir or direct stem
            src_audio = src_p / "audio" / Path(src_audio_rel).name

        if src_audio.exists():
            try:
                if dst_audio.exists():
                    dst_audio.unlink()
                os.link(src_audio, dst_audio)
            except Exception:
                shutil.copy2(src_audio, dst_audio)

        # Update record for manifest.jsonl
        rec_copy = json.loads(json.dumps(rec))
        rec_copy["id"] = seq_id
        rec_copy["audio"] = rel_audio_path
        if "source" in rec_copy:
            rec_copy["source"]["source_file"] = rel_audio_path

        new_records.append(rec_copy)

        # Build transcript and translation for metadata.csv
        sents = rec_copy.get("sentences", [])
        hi_text = " ".join(s.get("hi_text", "") for s in sents if s.get("hi_text"))
        if not hi_text:
            hi_text = rec_copy.get("hi_text", "")
        en_text = " ".join(s.get("en_text", "") for s in sents if s.get("en_text"))

        cat = rec_copy.get("pipeline", {}).get("category", "")
        cer = rec_copy.get("pipeline", {}).get("cer")

        metadata_rows.append(
            {
                "file_name": rel_audio_path,
                "id": seq_id,
                "transcription": hi_text,
                "duration": round(float(rec_copy.get("duration", 0.0)), 3),
                "speaker_id": rec_copy.get("speaker_id", "unknown"),
                "en_text": en_text,
                "category": cat,
                "cer": cer if cer is not None else "",
            }
        )

    # 1. Write manifest.jsonl
    write_jsonl(out_p / "manifest.jsonl", new_records)

    # 2. Write metadata.csv
    csv_path = out_p / "metadata.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        fields = ["file_name", "id", "transcription", "duration", "speaker_id", "en_text", "category", "cer"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metadata_rows)

    # 3. Write README.md
    readme_path = out_p / "README.md"
    readme_path.write_text(README_TEMPLATE, encoding="utf-8")

    total_dur = sum(float(r.get("duration", 0.0)) for r in new_records)
    return {
        "records": len(new_records),
        "total_hours": round(total_dur / 3600.0, 4),
        "out_dir": str(out_p),
        "first_id": new_records[0]["id"] if new_records else None,
        "last_id": new_records[-1]["id"] if new_records else None,
    }


def upload_to_hf_hub(
    dataset_dir: str | Path,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
) -> str:
    """Create Hugging Face dataset repository and upload formatted files."""
    from huggingface_hub import HfApi

    p = Path(dataset_dir)
    if not (p / "metadata.csv").exists() or not (p / "audio").exists():
        raise FileNotFoundError(f"Dataset directory {p} does not contain metadata.csv and audio/ folder.")

    api = HfApi(token=token)

    # Verify token permissions
    user_info = api.whoami()
    token_role = user_info.get("auth", {}).get("accessToken", {}).get("role")
    if token_role == "read":
        raise PermissionError(
            f"Your current Hugging Face token '{user_info.get('auth', {}).get('accessToken', {}).get('displayName')}' "
            "has 'read' permission only.\n"
            "To create repositories and upload datasets, a token with 'write' permission is required.\n"
            "Please visit https://huggingface.co/settings/tokens to generate a Write token,\n"
            "then pass it via --token <YOUR_TOKEN> or set the HF_TOKEN environment variable."
        )

    # Create repo if not existing
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    # Upload staged folder
    api.upload_folder(
        folder_path=str(p),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Sync voice-cloned dataset from Mr-Meeseks",
    )

    return f"https://huggingface.co/datasets/{repo_id}"
