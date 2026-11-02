"""Pipeline orchestration: synthesis stage, composition stage, validation, and reporting."""
from __future__ import annotations

import collections
import json
import time
import zlib
from pathlib import Path
from typing import Sequence

from .audio import compose_speaker_clips, speaking_rate_ratio, trim_tails, write_wav16
from .quality import decide
from .schema import build_record, read_jsonl, validate_manifest, write_jsonl
from .text import check_clip, prepare_for_tts, text_issues
from .voices import Reference, assign_voices, load_bank


def stable_seed(*parts) -> int:
    """Generate a deterministic 31-bit seed integer from tokens."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) % (2**31)


# ---------------------------------------------------------------------------
# Synthesis Stage
# ---------------------------------------------------------------------------

def run_synthesis(
    cfg,
    sentences: Sequence[dict],
    refs: Sequence[Reference],
    synth,
    asr,
    out_dir: str | Path,
    per_sentence: int = 1,
    balance_by: str = "speaker",
    limit: int | None = None,
    progress=print,
) -> dict:
    """Execute synthesis, signal trimming, rate check, ASR validation, and keep decisions."""
    out = Path(out_dir)
    audio_dir = out / "audio"
    rej_dir = out / "rejected"
    manifest_p = out / "synth_manifest.jsonl"
    attempts_p = out / "attempts.jsonl"
    failed_p = out / "failed.jsonl"

    out.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_rejected:
        rej_dir.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already finished records
    done_ids = {r["id"] for r in read_jsonl(manifest_p)}
    accumulated_dur = sum(r.get("duration", 0.0) for r in read_jsonl(manifest_p))

    pairs = assign_voices(sentences, refs, per_sentence=per_sentence, balance_by=balance_by)
    if limit:
        pairs = pairs[:limit]

    stats = {
        "total_pairs": len(pairs),
        "kept": len(done_ids),
        "skipped": 0,
        "failed": 0,
        "total_attempts": 0,
        "total_synth_sec": accumulated_dur,
    }

    manifest_fh = open(manifest_p, "a", encoding="utf-8")
    attempts_fh = open(attempts_p, "a", encoding="utf-8")
    failed_fh = open(failed_p, "a", encoding="utf-8")

    try:
        for idx, (sent, ref) in enumerate(pairs):
            rec_id = f"syn_{sent.get('id', idx):}_{ref.id}"
            if rec_id in done_ids:
                stats["skipped"] += 1
                continue

            # Hard stop if hour cap reached
            if (stats["total_synth_sec"] / 3600.0) >= cfg.max_hours:
                progress(f"Hour cap reached ({cfg.max_hours} h). Stopping synthesis stage.")
                break

            text = sent.get("text", sent.get("hi_text", ""))
            keys = sent.get("keys", [])
            tts_text = prepare_for_tts(text)

            pair_kept = False

            for attempt in range(cfg.max_attempts):
                stats["total_attempts"] += 1
                seed = stable_seed(cfg.seed_base, rec_id, attempt)
                t0 = time.time()

                y = synth.synthesize(tts_text, ref_wav=ref.wav, ref_text=ref.text, seed=seed)
                synth_wall_sec = time.time() - t0

                # 1. Trim trailing low-level audio before ASR verification
                trimmed_y, trim_info = trim_tails(
                    y,
                    sr=cfg.sample_rate,
                    threshold_db=cfg.tail_trim_db,
                    margin_ms=cfg.tail_margin_ms,
                )
                dur = len(trimmed_y) / cfg.sample_rate

                # 2. Speaking rate pace check against reference clip
                rate_ratio = None
                if getattr(cfg, "check_speaking_rate", False):
                    rate_ratio = speaking_rate_ratio(
                        synth_text=text,
                        synth_dur=dur,
                        ref_text=ref.text,
                        ref_dur=ref.duration,
                    )

                # 3. Whisper ASR check
                hyp = asr.transcribe(trimmed_y, cfg.sample_rate)
                chk = check_clip(text, keys, hyp, fuzzy=cfg.fuzzy)

                # 4. Keep decision gate
                kept, reason = decide(
                    chk,
                    cer_limit=cfg.cer_limit,
                    cer_limit_no_keys=cfg.cer_limit_no_keys,
                    rate_ratio=rate_ratio,
                    min_rate_ratio=cfg.min_rate_ratio,
                    max_rate_ratio=cfg.max_rate_ratio,
                )

                attempt_record = {
                    "id": rec_id,
                    "attempt": attempt,
                    "seed": seed,
                    "kept": kept,
                    "reason": reason,
                    "cer": chk["cer"],
                    "wer": chk["wer"],
                    "keys_found": chk["keys_found"],
                    "keys_total": chk["keys_total"],
                    "hyp": hyp,
                    "synth_sec": dur,
                    "wall_sec": synth_wall_sec,
                    "trimmed_sec": trim_info.get("trimmed_sec", 0.0),
                    "rate_ratio": rate_ratio,
                    "speaker": ref.speaker or ref.id,
                }
                attempts_fh.write(json.dumps(attempt_record, ensure_ascii=False) + "\n")
                attempts_fh.flush()

                if kept:
                    dst_wav = audio_dir / f"{rec_id}.wav"
                    write_wav16(dst_wav, trimmed_y, sr=cfg.sample_rate)

                    rec = build_record(
                        record_id=rec_id,
                        audio_path=f"audio/{rec_id}.wav",
                        duration=dur,
                        speaker_id=ref.speaker or ref.id,
                        corpus=cfg.corpus_name,
                        source_file=f"{rec_id}.wav",
                        model=getattr(synth, "model_id", cfg.tts_model),
                        voice=ref.id,
                        hi_text=text,
                        hi_start=0.0,
                        hi_end=dur,
                        en_text=sent.get("en_text"),
                    )
                    manifest_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    manifest_fh.flush()

                    stats["kept"] += 1
                    stats["total_synth_sec"] += dur
                    done_ids.add(rec_id)
                    pair_kept = True
                    break
                else:
                    if cfg.save_rejected:
                        rej_wav = rej_dir / f"{rec_id}_att{attempt}.wav"
                        write_wav16(rej_wav, trimmed_y, sr=cfg.sample_rate)

            if not pair_kept:
                stats["failed"] += 1
                failed_fh.write(json.dumps({"id": rec_id, "sent": sent, "ref": ref.id}, ensure_ascii=False) + "\n")
                failed_fh.flush()

            if (idx + 1) % 10 == 0 or idx == len(pairs) - 1:
                progress(f"Synthesized {idx + 1}/{len(pairs)} pairs | Kept: {stats['kept']} | Failed: {stats['failed']}")

    finally:
        manifest_fh.close()
        attempts_fh.close()
        failed_fh.close()

    return stats


# ---------------------------------------------------------------------------
# Assemble Stage
# ---------------------------------------------------------------------------

def assemble_dataset(
    manifest_path: str | Path,
    audio_root: str | Path,
    out_dir: str | Path,
    compose: bool = True,
    min_sec: float = 10.0,
    max_sec: float = 55.0,
    silence_ms: int = 350,
    sr: int = 24000,
) -> dict:
    """Aggregate single-sentence clips into composite dataset."""
    records = read_jsonl(manifest_path)
    if not records:
        raise ValueError(f"No records found in manifest: {manifest_path}")

    out_p = Path(out_dir)
    final_manifest = out_p / "manifest.jsonl"
    out_p.mkdir(parents=True, exist_ok=True)

    if compose:
        comp_records, stats = compose_speaker_clips(
            records=records,
            audio_root=audio_root,
            out_dir=out_p,
            min_sec=min_sec,
            max_sec=max_sec,
            silence_ms=silence_ms,
            sr=sr,
        )
        write_jsonl(final_manifest, comp_records)
    else:
        write_jsonl(final_manifest, records)
        stats = {
            "input_single_clips": len(records),
            "composed_clips": len(records),
            "total_composed_hours": sum(r["duration"] for r in records) / 3600.0,
        }

    val = validate_manifest(final_manifest, audio_root=out_p, stage="synth")
    stats["validation"] = val
    return stats


# ---------------------------------------------------------------------------
# Downstream Contract Stubs (MMS Alignment & Translation)
# ---------------------------------------------------------------------------

def align_words(
    clip_wav: str | Path,
    hi_text: str,
    aligner_name: str = "ctc-forced-aligner",
) -> list[dict]:
    """Contract stub for word-level CTC forced alignment."""
    raise NotImplementedError(
        f"Alignment stage '{aligner_name}' is not yet implemented. "
        "Will populate 'hi_words' and exact word boundaries."
    )


def translate_sentences(
    sentences: Sequence[dict],
    model_name: str = "sarvam-translate",
) -> list[dict]:
    """Contract stub for English translation."""
    raise NotImplementedError(
        f"Translation stage '{model_name}' is not yet implemented. "
        "Will populate 'en_text' and optional 'en_alt'."
    )


# ---------------------------------------------------------------------------
# Run Report Generator
# ---------------------------------------------------------------------------

def generate_run_report(
    out_dir: str | Path,
    config,
    synth_stats: dict,
    assemble_stats: dict,
) -> tuple[str, dict]:
    """Produce comprehensive REPORT.md and report.json summary."""
    out_p = Path(out_dir)

    total_pairs = synth_stats.get("total_pairs", 0)
    kept_clips = synth_stats.get("kept", 0)
    failed_clips = synth_stats.get("failed", 0)
    pass_rate = (kept_clips / total_pairs * 100) if total_pairs > 0 else 0.0

    raw_hours = synth_stats.get("total_synth_sec", 0.0) / 3600.0
    composed_hours = assemble_stats.get("total_composed_hours", 0.0)

    report_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": config.to_dict(),
        "synthesis": {
            "total_pairs_requested": total_pairs,
            "clips_kept": kept_clips,
            "clips_failed": failed_clips,
            "pass_rate_percent": round(pass_rate, 2),
            "raw_audio_hours": round(raw_hours, 3),
        },
        "composition": {
            "composed_clips": assemble_stats.get("composed_clips", 0),
            "composed_audio_hours": round(composed_hours, 3),
            "silence_ms_gap": config.compose_silence_ms,
        },
        "validation": assemble_stats.get("validation", {}),
    }

    report_md = rf"""# Mr. Meeseks Pipeline Execution Report

Generated: {report_data['timestamp']}

## 1. Summary Statistics

| Metric | Value |
|---|---|
| **Total Requested Sentence-Voice Pairs** | {total_pairs} |
| **Clips Kept (Passed QA Gate)** | {kept_clips} |
| **Clips Failed (Exhausted Retries)** | {failed_clips} |
| **Synthesis Pass Rate** | {pass_rate:.1f}% |
| **Raw Synthetic Speech Audio** | {raw_hours:.2f} hours |
| **Final Composed Dataset Audio** | {composed_hours:.2f} hours |
| **Total Composed Clips** | {assemble_stats.get('composed_clips', 0)} |

## 2. Hard Rule Compliance (Problem Statement)

- **Audio Format:** 24 kHz mono 16-bit PCM WAV (Compliant).
- **Max Individual Clip Duration:** \le 60.0s (Composed target [{config.compose_min_sec}, {config.compose_max_sec}]s).
- **Silence Gaps:** {config.compose_silence_ms} ms true digital silence inserted between sentences.
- **Transcripts:** Checked against PS Devanagari rules (no numeric digits, no Latin script).
- **Hour Cap Limit:** {config.max_hours} hours maximum threshold.

## 3. Configuration

```json
{json.dumps(config.to_dict(), indent=2)}
```
"""
    (out_p / "REPORT.md").write_text(report_md, encoding="utf-8")
    (out_p / "report.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    return report_md, report_data


# ---------------------------------------------------------------------------
# Master Pipeline Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    cfg,
    sentences_source: str | Path,
    bank_path: str | Path,
    out_dir: str | Path,
    synth=None,
    asr=None,
    per_sentence: int = 1,
    balance_by: str = "speaker",
    limit: int | None = None,
    compose: bool = True,
    dry_run: bool = False,
    progress=print,
) -> dict:
    """Master coordinator executing full Mr. Meeseks pipeline."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    progress(f"Loading input sentences from: {sentences_source}")
    from .schema import read_sentences
    raw_sentences = read_sentences(sentences_source)
    progress(f"Loaded {len(raw_sentences)} raw sentences.")

    # 1. Text Rule Validation
    valid_sentences = []
    invalid_sentences = []
    for s in raw_sentences:
        issues = text_issues(s.get("text", s.get("hi_text", "")))
        if issues:
            invalid_sentences.append({"sentence": s, "issues": issues})
        else:
            valid_sentences.append(s)

    if invalid_sentences:
        progress(f"Warning: {len(invalid_sentences)} sentences violated PS text rules; skipped.")
        write_jsonl(out / "invalid_sentences.jsonl", invalid_sentences)

    progress(f"Valid sentences compliant with PS rules: {len(valid_sentences)}")
    if not valid_sentences:
        raise ValueError("No valid sentences available for synthesis.")

    # 2. Reference Voice Bank Loading
    progress(f"Loading reference voice bank from: {bank_path}")
    bank = load_bank(bank_path)
    progress(f"Loaded {len(bank)} reference clips across {len(set(r.speaker for r in bank))} speakers.")

    if dry_run:
        pairs = assign_voices(valid_sentences, bank, per_sentence=per_sentence, balance_by=balance_by)
        if limit:
            pairs = pairs[:limit]
        progress("=" * 60)
        progress(f"[DRY-RUN] Assigned {len(pairs)} sentence-voice pairs.")
        spk_counts = collections.defaultdict(int)
        for _, ref in pairs:
            spk_counts[ref.speaker or ref.id] += 1
        progress(f"Speaker distribution ({len(spk_counts)} speakers): {dict(spk_counts)}")
        progress("=" * 60)
        return {"dry_run": True, "pairs": len(pairs)}

    # 3. Model Initialization
    if synth is None:
        from .tts import OmniVoiceSynth
        synth = OmniVoiceSynth(model_id=cfg.tts_model, device=cfg.device)

    if asr is None:
        from .asr import WhisperASR
        asr = WhisperASR(model_id=cfg.asr_model, language=cfg.asr_language, device=cfg.asr_device or cfg.device)

    # 4. Synthesis Stage
    progress("Starting synthesis and QA verification stage...")
    synth_stats = run_synthesis(
        cfg=cfg,
        sentences=valid_sentences,
        refs=bank,
        synth=synth,
        asr=asr,
        out_dir=out,
        per_sentence=per_sentence,
        balance_by=balance_by,
        limit=limit,
        progress=progress,
    )

    # 5. Composition Stage
    dataset_dir = out / "dataset"
    synth_manifest = out / "synth_manifest.jsonl"
    progress("Starting session composition stage (10-55s clips)...")
    assemble_stats = assemble_dataset(
        manifest_path=synth_manifest,
        audio_root=out,
        out_dir=dataset_dir,
        compose=compose,
        min_sec=cfg.compose_min_sec,
        max_sec=cfg.compose_max_sec,
        silence_ms=cfg.compose_silence_ms,
        sr=cfg.sample_rate,
    )

    # 6. Report Generation
    progress("Generating execution report (REPORT.md & report.json)...")
    generate_run_report(out, cfg, synth_stats, assemble_stats)
    progress(f"Pipeline complete! Output dataset written to: {dataset_dir}")

    return {
        "synth_stats": synth_stats,
        "assemble_stats": assemble_stats,
    }
