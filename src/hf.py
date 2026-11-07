"""Hugging Face Hub dataset preparation, sequential ordering, and synchronization.

Strictly follows the Sarvam Inter-IIT Part A HF Repository & Metadata Implementation Specification
and the user-specified sequential naming and metadata layout:
- audio/synthetic/rec-vc-000001.wav ...
- metadata.csv (with audio path, id, seedid, reference_id, text, en_text, speaker_id, and voice-cloning metrics)
- seed_texts/seed_texts.csv (strictly seedid and text only)
- reference_audio/synthetic_voice_refs/ (reference voice audio clips)
- manifest.jsonl (official unpolluted Section 5.2 schema)
- provenance/ (traceability registries and artifact hashes)
"""
from __future__ import annotations

import csv
import hashlib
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
  - name: seedid
    dtype: string
  - name: reference_id
    dtype: string
  - name: text
    dtype: string
  - name: en_text
    dtype: string
  - name: speaker_id
    dtype: string
  - name: duration
    dtype: float32
  - name: cer
    dtype: float32
  - name: wer
    dtype: float32
  - name: speaking_rate_ratio
    dtype: float32
  - name: speaker_similarity
    dtype: float32
  - name: attempts
    dtype: int32
  - name: status
    dtype: string
  - name: gen_sec
    dtype: float32
  - name: seed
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
---

# Hindi Voice-Cloned Speech Dataset (Mr. Meeseks)

This repository contains verified, high-fidelity synthetic conversational Hindi speech created using zero-shot voice cloning.
All recordings adhere strictly to the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** Section 5.2 guidelines and Part A Repository Specification:
- **Audio Format**: Mono 16-bit PCM WAV at 24,000 Hz.
- **Transcript Format**: 100% Devanagari script (0 Latin characters, 0 Arabic digits, valid terminal punctuation).
- **Inter-Sentence Gaps**: Exactly 350 ms of digital silence without crossfade.

### Dataset Structure
- `audio/synthetic/`: Sequentially ordered WAV audio clips (`rec-vc-000001.wav`, `rec-vc-000002.wav`, ...).
- `metadata.csv`: Hugging Face Audio viewer compatible index including audio path, record ID, seed text ID, reference voice ID, text, and voice-cloning quality metrics.
- `seed_texts/`: Contains `seed_texts.csv` with strictly `seedid` and `text` columns.
- `reference_audio/`: Reference audio samples used for zero-shot voice cloning (`synthetic_voice_refs/`).
- `manifest.jsonl`: Clean official Section 5.2 JSON Lines training manifest.
- `provenance/`: Traceability registries (`corpus_registry.jsonl`, `source_registry.jsonl`, `speaker_registry.jsonl`, `generation_registry.jsonl`, `artifact_hashes.csv`).
"""


def _compute_sha256(path: Path) -> str:
    """Compute SHA256 hexadecimal hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _format_metric(val: Any, decimals: int = 4) -> str:
    """Format float metric or return empty string."""
    if val is None or val == "":
        return ""
    try:
        f = float(val)
        if not (-1e9 < f < 1e9):
            return ""
        return f"{f:.{decimals}f}"
    except (ValueError, TypeError):
        return str(val)


def prepare_hf_dataset(
    source_dir: str | Path,
    out_dir: str | Path,
    prefix: str = "rec-vc-",
    digits: int = 6,
    refs_dir: str | Path | None = None,
    seed_texts_file: str | Path | None = None,
) -> dict[str, Any]:
    """Format and stage dataset following the Sarvam Part A specification and user layout.

    Generates:
    - out_dir/audio/synthetic/rec-vc-000001.wav ...
    - out_dir/metadata.csv (audio, file_name, id, seedid, reference_id, text, en_text, speaker_id,
                            duration, cer, wer, speaking_rate_ratio, speaker_similarity, attempts,
                            status, gen_sec, seed)
    - out_dir/seed_texts/seed_texts.csv (strictly seedid and text only)
    - out_dir/seed_texts/records_used.csv (strictly seedid and text only)
    - out_dir/reference_audio/synthetic_voice_refs/<reference_id>.wav (if available)
    - out_dir/manifest.jsonl (Section 5.2 compliant, unpolluted by internal metadata)
    - out_dir/provenance/ (corpus_registry, source_registry, speaker_registry, generation_registry, artifact_hashes)
    - out_dir/README.md (Dataset card with interactive audio viewer)
    """
    src_p = Path(source_dir)
    out_p = Path(out_dir)

    # Directories
    audio_synthetic_out = out_p / "audio" / "synthetic"
    audio_synthetic_out.mkdir(parents=True, exist_ok=True)

    seed_texts_out = out_p / "seed_texts"
    seed_texts_out.mkdir(parents=True, exist_ok=True)

    ref_audio_sub = out_p / "reference_audio" / "synthetic_voice_refs"
    ref_audio_root = out_p / "reference_audio"
    ref_audio_sub.mkdir(parents=True, exist_ok=True)

    provenance_out = out_p / "provenance"
    provenance_out.mkdir(parents=True, exist_ok=True)

    # 1. Locate manifest
    manifest_p = src_p / "manifest.jsonl"
    if not manifest_p.exists():
        manifest_p = src_p / "synth_manifest.jsonl"
    if not manifest_p.exists():
        manifest_p = src_p / "composed_manifest.jsonl"
    if not manifest_p.exists():
        raise FileNotFoundError(f"No manifest.jsonl, synth_manifest.jsonl, or composed_manifest.jsonl found in {src_p}")

    records = read_jsonl(manifest_p)
    if not records:
        return {"records": 0, "out_dir": str(out_p)}

    # Check for optional attempts.jsonl to backfill metrics if missing
    attempts_map: dict[str, dict[str, Any]] = {}
    attempts_file = src_p / "attempts.jsonl"
    if attempts_file.exists():
        for att in read_jsonl(attempts_file):
            aid = att.get("id")
            if aid and att.get("kept"):
                attempts_map[aid] = att

    actual_digits = max(digits, len(str(len(records))))

    # Data collectors
    new_manifest_records: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    seed_text_dict: dict[str, str] = {}
    speakers_registry: dict[str, str] = {}
    source_reg_rows: list[dict[str, Any]] = []
    gen_reg_rows: list[dict[str, Any]] = []
    artifact_hashes: list[dict[str, Any]] = []

    # Optional references directory resolution
    resolved_refs_dirs: list[Path] = []
    if refs_dir:
        resolved_refs_dirs.append(Path(refs_dir))
    resolved_refs_dirs.extend([
        src_p / "reference_audio" / "synthetic_voice_refs",
        src_p / "reference_audio",
        src_p / "data" / "bank",
        src_p / "data" / "refs",
        Path("data/bank"),
        Path("data/refs"),
    ])

    for idx, rec in enumerate(records, start=1):
        seq_id = f"{prefix}{idx:0{actual_digits}d}"
        new_filename = f"{seq_id}.wav"
        rel_audio_path = f"audio/synthetic/{new_filename}"
        dst_audio = audio_synthetic_out / new_filename

        # Find source audio file
        src_audio_rel = rec.get("audio", "")
        src_candidates = [
            src_p / src_audio_rel,
            src_p / "audio" / Path(src_audio_rel).name,
            src_p / "audio" / "synthetic" / Path(src_audio_rel).name,
            src_p / Path(src_audio_rel).name,
            Path(src_audio_rel),
        ]
        src_audio: Path | None = None
        for cand in src_candidates:
            if cand.exists() and cand.is_file():
                src_audio = cand
                break

        audio_sha256 = ""
        audio_size_bytes = 0
        if src_audio and src_audio.exists():
            if dst_audio.exists():
                dst_audio.unlink()
            try:
                os.link(src_audio, dst_audio)
            except Exception:
                shutil.copy2(src_audio, dst_audio)
            audio_sha256 = _compute_sha256(dst_audio)
            audio_size_bytes = dst_audio.stat().st_size
            artifact_hashes.append({
                "record_id": seq_id,
                "artifact_type": "final_audio",
                "relative_path": rel_audio_path,
                "sha256": audio_sha256,
                "size_bytes": audio_size_bytes,
            })

        # Derive text & translation
        sents = rec.get("sentences", [])
        hi_text = " ".join(s.get("hi_text", "") for s in sents if s.get("hi_text")).strip()
        if not hi_text:
            hi_text = str(rec.get("hi_text") or rec.get("text") or "").strip()
        en_text = " ".join(s.get("en_text", "") for s in sents if s.get("en_text")).strip()
        if not en_text:
            en_text = str(rec.get("en_text") or "").strip()

        speaker_id = str(rec.get("speaker_id") or "unknown")
        dur = round(float(rec.get("duration", 0.0)), 3)

        # Derive seedid
        old_id = str(rec.get("id", ""))
        seedid = str(rec.get("seedid") or "")
        if not seedid and "pipeline" in rec and rec["pipeline"].get("sentence_id"):
            seedid = str(rec["pipeline"]["sentence_id"])
        if not seedid and sents and sents[0].get("id"):
            seedid = str(sents[0]["id"])
        if not seedid and "parts" in rec.get("pipeline", {}):
            parts = rec["pipeline"]["parts"]
            if parts and parts[0].get("id"):
                seedid = str(parts[0]["id"]).split("-")[1] if "-" in str(parts[0]["id"]) else str(parts[0]["id"])
        if not seedid and old_id.startswith("rec-") and "-" in old_id[4:]:
            seedid = old_id.split("-")[1]
        if not seedid:
            seedid = f"seed-{idx:06d}"

        seed_text_dict[seedid] = hi_text

        # Derive reference_id
        reference_id = str(rec.get("reference_id") or "")
        if not reference_id:
            reference_id = str(rec.get("source", {}).get("voice") or "")
        if not reference_id and "pipeline" in rec and rec["pipeline"].get("voice_id"):
            reference_id = str(rec["pipeline"]["voice_id"])
        if not reference_id:
            reference_id = speaker_id if speaker_id != "unknown" else f"ref-voice-{idx:03d}"

        speakers_registry[speaker_id] = reference_id

        # Copy reference audio if available
        for r_dir in resolved_refs_dirs:
            ref_candidates = [
                r_dir / f"{reference_id}.wav",
                r_dir / reference_id,
            ]
            found_ref = False
            for ref_cand in ref_candidates:
                if ref_cand.exists() and ref_cand.is_file():
                    target_ref1 = ref_audio_sub / f"{reference_id}.wav"
                    target_ref2 = ref_audio_root / f"{reference_id}.wav"
                    if not target_ref1.exists():
                        try:
                            os.link(ref_cand, target_ref1)
                        except Exception:
                            shutil.copy2(ref_cand, target_ref1)
                    if not target_ref2.exists():
                        try:
                            os.link(ref_cand, target_ref2)
                        except Exception:
                            shutil.copy2(ref_cand, target_ref2)
                    found_ref = True
                    break
            if found_ref:
                break

        # Extract voice-cloning metrics
        pipe = rec.get("pipeline", {})
        att_fallback = attempts_map.get(old_id, {})

        cer = pipe.get("cer", att_fallback.get("cer"))
        wer = pipe.get("wer")
        # Compute fallback WER if ASR transcription is available
        if wer is None and (pipe.get("asr_text") or att_fallback.get("hyp")) and hi_text:
            asr_hyp = pipe.get("asr_text") or att_fallback.get("hyp")
            try:
                import jiwer
                wer = jiwer.wer(hi_text, asr_hyp)
            except Exception:
                wer = None

        speaking_rate_ratio = pipe.get("speaking_rate_ratio")
        speaker_similarity = pipe.get("speaker_similarity")
        attempts = pipe.get("attempts") or pipe.get("attempt") or att_fallback.get("attempt", 0) + 1 or 1
        status = pipe.get("status", "PASS")
        gen_sec = pipe.get("gen_sec", att_fallback.get("gen_sec", ""))
        seed = pipe.get("seed", att_fallback.get("seed", ""))

        # Build row for metadata.csv
        metadata_rows.append({
            "audio": rel_audio_path,
            "file_name": rel_audio_path,
            "id": seq_id,
            "seedid": seedid,
            "reference_id": reference_id,
            "text": hi_text,
            "en_text": en_text,
            "speaker_id": speaker_id,
            "duration": _format_metric(dur, 3),
            "cer": _format_metric(cer, 4),
            "wer": _format_metric(wer, 4),
            "speaking_rate_ratio": _format_metric(speaking_rate_ratio, 4),
            "speaker_similarity": _format_metric(speaker_similarity, 4),
            "attempts": str(attempts),
            "status": str(status),
            "gen_sec": _format_metric(gen_sec, 3),
            "seed": str(seed),
        })

        # Build clean official manifest.jsonl record (Strict PS Section 5.2 / Spec Section 4.3)
        # Never add unapproved metrics as root keys to manifest.jsonl
        rec_sentences = []
        for s in sents:
            s_clean = {
                "hi_text": s.get("hi_text", ""),
                "hi_start": s.get("hi_start", 0.0),
                "hi_end": s.get("hi_end", dur),
                "en_text": s.get("en_text", ""),
            }
            if "en_alt" in s:
                s_clean["en_alt"] = s["en_alt"]
            rec_sentences.append(s_clean)
        if not rec_sentences:
            rec_sentences = [{
                "hi_text": hi_text,
                "hi_start": 0.0,
                "hi_end": dur,
                "en_text": en_text,
            }]

        clean_manifest_rec = {
            "id": seq_id,
            "audio": rel_audio_path,
            "duration": dur,
            "speaker_id": speaker_id,
            "source": {
                "corpus": rec.get("source", {}).get("corpus", "hindi_seed_text_corpus_v1"),
                "source_file": rel_audio_path,
                "start": float(rec.get("source", {}).get("start", 0.0)),
                "end": float(rec.get("source", {}).get("end", dur)),
                "synthetic": True,
                "model": rec.get("source", {}).get("model", "omnivoice:k2-fsa/OmniVoice"),
                "voice": reference_id,
            },
            "sentences": rec_sentences,
            "hi_words": rec.get("hi_words", []),
            "translation_method": rec.get("translation_method", "human_translated_and_reviewed"),
        }
        new_manifest_records.append(clean_manifest_rec)

        # Build provenance records
        source_reg_rows.append({
            "source_id": seq_id,
            "corpus_id": clean_manifest_rec["source"]["corpus"],
            "source_file": rel_audio_path,
            "sha256": audio_sha256,
            "duration": dur,
            "sample_rate": 24000,
            "channels": 1,
            "container": "wav",
            "sample_format": "s16",
            "speaker_id": speaker_id,
        })

        gen_reg_rows.append({
            "record_id": seq_id,
            "seed_corpus_id": "hindi_seed_text_corpus_v1",
            "seed_text_file": "seed_texts/seed_texts.csv",
            "seed_text_id": seedid,
            "reference_audio_id": reference_id,
            "reference_audio_file": f"reference_audio/synthetic_voice_refs/{reference_id}.wav",
            "generated_audio_file": rel_audio_path,
            "model": clean_manifest_rec["source"]["model"],
            "voice": reference_id,
            "cer": cer,
            "wer": wer,
            "speaker_similarity": speaker_similarity,
            "speaking_rate_ratio": speaking_rate_ratio,
            "attempts": attempts,
            "gen_sec": gen_sec,
            "status": status,
        })

    # Load additional seed texts if seed_texts_file was provided
    if seed_texts_file and Path(seed_texts_file).exists():
        st_p = Path(seed_texts_file)
        if st_p.suffix == ".jsonl":
            for r in read_jsonl(st_p):
                sid = r.get("id") or r.get("seedid")
                st = r.get("text") or r.get("hi_text")
                if sid and st:
                    seed_text_dict[str(sid)] = str(st).strip()
        elif st_p.suffix == ".csv":
            with open(st_p, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    sid = r.get("seedid") or r.get("id")
                    st = r.get("text") or r.get("hi_text")
                    if sid and st:
                        seed_text_dict[str(sid)] = str(st).strip()

    # 1. Write seed_texts/seed_texts.csv and seed_texts/records_used.csv (seedid,text only)
    for target_seed_name in ("seed_texts.csv", "records_used.csv"):
        seed_csv_path = seed_texts_out / target_seed_name
        with open(seed_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seedid", "text"])
            for sid, stext in sorted(seed_text_dict.items()):
                writer.writerow([sid, stext])

    # 2. Write metadata.csv
    csv_path = out_p / "metadata.csv"
    csv_fields = [
        "audio",
        "file_name",
        "id",
        "seedid",
        "reference_id",
        "text",
        "en_text",
        "speaker_id",
        "duration",
        "cer",
        "wer",
        "speaking_rate_ratio",
        "speaker_similarity",
        "attempts",
        "status",
        "gen_sec",
        "seed",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(metadata_rows)

    # 3. Write clean Section 5.2 manifest.jsonl
    manifest_out_p = out_p / "manifest.jsonl"
    write_jsonl(manifest_out_p, new_manifest_records)

    # 4. Write provenance registries
    corpus_reg = [
        {
            "corpus_id": "hindi_seed_text_corpus_v1",
            "corpus_type": "seed_text",
            "description": "Curated Hindi seed texts used for voice-cloning generation",
            "version": "1.0.0",
            "origin": "internal_curated",
            "archive_path": "seed_texts/seed_texts.csv",
            "license_status": "internal_created",
        }
    ]
    write_jsonl(provenance_out / "corpus_registry.jsonl", corpus_reg)
    write_jsonl(provenance_out / "source_registry.jsonl", source_reg_rows)

    speaker_reg_rows = [
        {
            "speaker_id": spk,
            "speaker_type": "synthetic",
            "voice_profile_id": ref,
            "clone_reference_id": ref,
            "human_speaker_counted": False,
        }
        for spk, ref in sorted(speakers_registry.items())
    ]
    write_jsonl(provenance_out / "speaker_registry.jsonl", speaker_reg_rows)
    write_jsonl(provenance_out / "generation_registry.jsonl", gen_reg_rows)

    # Add manifest and metadata to artifact hashes
    for art_file, art_type, art_rel in [
        (manifest_out_p, "official_manifest", "manifest.jsonl"),
        (csv_path, "metadata_table", "metadata.csv"),
        (seed_texts_out / "seed_texts.csv", "seed_texts_archive", "seed_texts/seed_texts.csv"),
    ]:
        if art_file.exists():
            artifact_hashes.append({
                "record_id": "ROOT",
                "artifact_type": art_type,
                "relative_path": art_rel,
                "sha256": _compute_sha256(art_file),
                "size_bytes": art_file.stat().st_size,
            })

    with open(provenance_out / "artifact_hashes.csv", "w", encoding="utf-8", newline="") as f:
        hash_writer = csv.DictWriter(
            f, fieldnames=["record_id", "artifact_type", "relative_path", "sha256", "size_bytes"]
        )
        hash_writer.writeheader()
        hash_writer.writerows(artifact_hashes)

    # 5. Write README.md
    readme_path = out_p / "README.md"
    readme_path.write_text(README_TEMPLATE, encoding="utf-8")

    total_dur = sum(float(r.get("duration", 0.0)) for r in new_manifest_records)
    return {
        "records": len(new_manifest_records),
        "total_hours": round(total_dur / 3600.0, 4),
        "out_dir": str(out_p),
        "first_id": new_manifest_records[0]["id"] if new_manifest_records else None,
        "last_id": new_manifest_records[-1]["id"] if new_manifest_records else None,
        "metadata_path": str(csv_path),
        "manifest_path": str(manifest_out_p),
        "seed_texts_path": str(seed_texts_out / "seed_texts.csv"),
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
