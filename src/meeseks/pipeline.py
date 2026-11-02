"""Orchestrates end-to-end data pipeline from inputs to validated dataset."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .audio.compose import compose_speaker_clips
from .config import Config
from .io.inputs import read_sentences
from .io.manifest import read_jsonl, validate_manifest, write_jsonl
from .report import generate_run_report
from .stages.synth import run_synthesis
from .text.rules import text_issues
from .voices.reference import Reference, load_bank


def run_pipeline(
    cfg: Config,
    sentences_source: str | Path | Sequence[dict],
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
    """Execute complete Mr. Meeseks pipeline."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Read and validate input sentences
    if isinstance(sentences_source, (str, Path)):
        raw_sentences = read_sentences(sentences_source)
    else:
        raw_sentences = list(sentences_source)

    valid_sentences = []
    invalid_sentences = []

    for s in raw_sentences:
        issues = text_issues(s.get("text", ""))
        if issues:
            invalid_sentences.append({"id": s.get("id"), "text": s.get("text"), "issues": issues})
        else:
            valid_sentences.append(s)

    if invalid_sentences:
        write_jsonl(out / "invalid_sentences.jsonl", invalid_sentences)
        if progress:
            progress(f"Filtered out {len(invalid_sentences)} invalid sentences (written to invalid_sentences.jsonl)")

    if not valid_sentences:
        raise ValueError("No valid sentences available to synthesize after text rule checking.")

    # 2. Load reference bank
    refs = load_bank(bank_path)

    if dry_run:
        from .voices.assignment import assign_voices
        pairs = assign_voices(valid_sentences, refs, per_sentence=per_sentence, balance_by=balance_by, seed=cfg.seed_base)
        if limit:
            pairs = pairs[:limit]
        if progress:
            progress(f"[DRY-RUN] Assigned {len(pairs)} (sentence, voice) pairs across {len(refs)} reference voices:")
            for s, v in pairs[:15]:
                progress(f"  {s['id']} -> {v.id} ({v.speaker}) [{v.gender}/{v.native_language}] | {s['text'][:40]}...")
            if len(pairs) > 15:
                progress(f"  ...and {len(pairs) - 15} more pairs")
        return {"dry_run": True, "pairs": len(pairs), "valid_sentences": len(valid_sentences)}

    # 3. Instantiate models if not provided
    if synth is None:
        from .tts.omnivoice import OmniVoiceSynth
        synth = OmniVoiceSynth(model_name=cfg.tts_model, device=cfg.device)

    if asr is None:
        from .asr.whisper import WhisperASR
        asr = WhisperASR(model_name=cfg.asr_model, language=cfg.asr_language, device=cfg.asr_device or cfg.device)

    # 4. Run synthesis stage
    synth_dir = out / "single_sentences"
    stats = run_synthesis(
        cfg=cfg,
        sentences=valid_sentences,
        refs=refs,
        synth=synth,
        asr=asr,
        out_dir=synth_dir,
        per_sentence=per_sentence,
        balance_by=balance_by,
        limit=limit,
        progress=progress,
    )

    synth_manifest_p = synth_dir / "synth_manifest.jsonl"
    synth_records = read_jsonl(synth_manifest_p)

    # 5. Composition stage
    final_records = synth_records
    dataset_dir = out / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_final_p = dataset_dir / "manifest.jsonl"

    if compose and synth_records:
        if progress:
            progress("Composing single-sentence clips into 10-55s multi-sentence segments with 350 ms silence...")
        comp_records, comp_stats = compose_speaker_clips(
            records=synth_records,
            audio_root=synth_dir,
            out_dir=dataset_dir,
            min_sec=cfg.compose_min_sec,
            max_sec=cfg.compose_max_sec,
            silence_ms=cfg.compose_silence_ms,
            sr=cfg.sample_rate,
        )
        write_jsonl(manifest_final_p, comp_records)
        final_records = comp_records
        stats["composed_clips"] = len(comp_records)
        stats["composed_stats"] = comp_stats
    else:
        # Without compose, copy single-sentence records to dataset directory
        write_jsonl(manifest_final_p, synth_records)

    # 6. Validate manifest
    val_res = validate_manifest(manifest_final_p, audio_root=dataset_dir, stage="synth")

    # 7. Write run_info.json and reports
    tts_info = synth.info() if hasattr(synth, "info") else {}
    asr_info = asr.info() if hasattr(asr, "info") else {}

    run_info = {
        "config": cfg.to_dict(),
        "tts": tts_info,
        "asr": asr_info,
        "stats": stats,
        "validation": val_res,
        "bank_path": str(bank_path),
        "sentences_source": str(sentences_source) if isinstance(sentences_source, (str, Path)) else "in-memory",
    }
    (out / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    generate_run_report(
        out_dir=out,
        cfg=cfg,
        stats=stats,
        manifest_records=final_records,
        validation_results=val_res,
        tts_info=tts_info,
        asr_info=asr_info,
    )

    if progress:
        progress(f"Run completed. Manifest: {manifest_final_p} ({len(final_records)} records, {val_res['hours']} hours).")

    return run_info
