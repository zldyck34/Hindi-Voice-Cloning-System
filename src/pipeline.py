"""The main run: text rules -> voice assignment -> synth -> compose -> validate -> report."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .audio.compose import compose_sessions
from .config import Config, load_config
from .registry import get_asr, get_text_source, get_tts
from .schema import read_jsonl, validate_manifest, write_jsonl
from .synth import parse_shard, run_synthesis
from .text.rules import text_issues
from .text.sources.base import Sentence
from .voices.assign import assign_voices
from .voices.bank import Reference, load_bank


def get_library_versions() -> dict[str, str]:
    """Capture runtime environment versions for reproducibility (PS hard rule)."""
    versions = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "omnivoice", "soundfile", "numpy", "scipy", "jiwer", "rapidfuzz", "datasets"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def run_pipeline(
    cfg: Config | None = None,
    sentences_path: str | Path | None = None,
    bank_path: str | Path | None = None,
    out_dir: str | Path = "outputs",
    per_sentence: int = 1,
    limit: int | None = None,
    max_hours: float | None = None,
    shard: str | None = None,
    no_compose: bool = False,
    strict: bool = False,
    dry_run: bool = False,
    synth: Any = None,
    asr: Any = None,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Turn a file of sentences into a checked dataset of voice-cloned clips."""
    if cfg is None:
        cfg = load_config()
    if max_hours is not None:
        cfg.max_hours = float(max_hours)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _save_run_info(cfg, out)

    sentences = _load_valid_sentences(cfg, sentences_path or cfg.text_source.path, out, strict)
    refs = load_bank(bank_path or cfg.bank)
    if dry_run:
        return _preview_voices(cfg, sentences, refs, per_sentence, limit)

    if synth is None:
        synth = get_tts(cfg.tts.name)(model_name=cfg.tts.model, device=cfg.tts.device)
    if asr is None:
        asr = get_asr(cfg.asr.name)(model_name=cfg.asr.model, language=cfg.asr.language, device=cfg.asr.device)

    clips_dir = out / "single_clips"
    stats = run_synthesis(
        cfg=cfg,
        sentences=sentences,
        refs=refs,
        synth=synth,
        asr=asr,
        out_dir=clips_dir,
        per_sentence=per_sentence,
        balance_by="speaker",
        limit=limit,
        shard=shard,
        retry_failed=retry_failed,
    )

    dataset_dir = out / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    clips = read_jsonl(clips_dir / "synth_manifest.jsonl")
    if clips and not no_compose:
        records = _join_into_sessions(cfg, clips, clips_dir, dataset_dir, shard)
    else:
        records = _copy_single_clips(clips, clips_dir, dataset_dir)
    write_jsonl(dataset_dir / "manifest.jsonl", records)

    validation = validate_manifest(
        dataset_dir / "manifest.jsonl",
        audio_root=dataset_dir,
        stage="synth",
        sample_rate=cfg.sample_rate,
        min_sec=None if no_compose else cfg.session_sec[0],
        max_sec=cfg.max_clip_sec,
    )
    return _write_report(out, stats, validation)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _save_run_info(cfg: Config, out: Path) -> None:
    run_info = {
        "timestamp": _utc_now(),
        "config": asdict(cfg),
        "versions": get_library_versions(),
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")


def _load_valid_sentences(cfg: Config, path: str | Path, out: Path, strict: bool) -> list[Sentence]:
    """Load the sentences, setting aside any that break the problem statement's text rules."""
    source = get_text_source(cfg.text_source.name)(path, default_corpus=cfg.corpus_name)
    valid, invalid = [], []
    for s in source.sentences():
        issues = text_issues(s.text)
        if issues:
            invalid.append({"id": s.id, "text": s.text, "issues": issues})
        else:
            valid.append(s)

    if invalid:
        write_jsonl(out / "invalid_sentences.jsonl", invalid)
        print(f"Warning: {len(invalid)} sentences violated PS text rules (saved to invalid_sentences.jsonl).")
        if strict:
            raise ValueError(f"Strict mode enabled: aborting due to {len(invalid)} invalid sentences.")
    if not valid:
        raise ValueError("No valid sentences remaining to synthesize.")
    return valid


def _preview_voices(
    cfg: Config, sentences: list[Sentence], refs: list[Reference], per_sentence: int, limit: int | None,
) -> dict[str, Any]:
    """Dry run: show how voices would be shared out, without generating anything."""
    pairs = assign_voices(sentences, refs, per_sentence=per_sentence, balance_by="speaker", seed=cfg.seed_base)
    if limit is not None:
        pairs = pairs[:limit]
    clips_per_speaker = Counter(voice.speaker for _, voice in pairs)
    print("\n--- Voice Assignment Preview (Dry-Run) ---")
    print(f"Valid Sentences: {len(sentences)}")
    print(f"Bank Voices    : {len(refs)}")
    print(f"Total Pairs    : {len(pairs)}")
    print(f"Distinct Speakers in Run: {len(clips_per_speaker)}")
    print(f"Clips per speaker range : min {min(clips_per_speaker.values())}, max {max(clips_per_speaker.values())}")
    print("------------------------------------------\n")
    return {"dry_run": True, "pairs": len(pairs), "speakers": len(clips_per_speaker)}


def _join_into_sessions(cfg: Config, clips: list[dict], clips_dir: Path, dataset_dir: Path, shard: str | None) -> list[dict]:
    """Join clips of the same speaker into longer recordings, with silence in between."""
    for clip in clips:
        clip["audio_path"] = clips_dir / clip["audio"]
    return compose_sessions(
        single_clips=clips,
        out_audio_dir=dataset_dir / "audio",
        gap_ms=cfg.gap_ms,
        min_sec=cfg.session_sec[0],
        max_sec=cfg.session_sec[1],
        hard_max_sec=cfg.max_clip_sec,
        sample_rate=cfg.sample_rate,
        # Shards compose separately; tag ids so merged shards never collide (ses-<spk>-s1of4-0001)
        id_tag="s{}of{}".format(*parse_shard(shard)) if shard else "",
    )


def _copy_single_clips(clips: list[dict], clips_dir: Path, dataset_dir: Path) -> list[dict]:
    audio_dir = dataset_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for clip in clips:
        src = clips_dir / clip["audio"]
        dst = audio_dir / src.name
        if src.exists():
            try:
                if dst.exists():
                    dst.unlink()
                os.link(src, dst)  # no extra disk space, but fails across drives
            except Exception:
                shutil.copy2(src, dst)
        records.append({**clip, "audio": f"audio/{dst.name}"})
    return records


def _write_report(out: Path, stats: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    """Save report.json and REPORT.md, and return the report."""
    report = {
        "timestamp": _utc_now(),
        "synth_stats": stats,
        "dataset": {key: validation[key] for key in ("records", "hours", "issues")},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "REPORT.md").write_text(_report_markdown(report), encoding="utf-8")
    print(f"\nPipeline finished: {validation['records']} clips, {validation['hours']:.3f} hours.")
    print(f"Report written to {out / 'REPORT.md'}")
    return report


def _report_markdown(report: dict[str, Any]) -> str:
    stats, dataset = report["synth_stats"], report["dataset"]
    issues = dataset["issues"]
    reasons = "".join(f"| {reason} | {count} |\n" for reason, count in stats["rejection_reasons"].items())
    compliance = f"FAILED ({len(issues)} issues, listed below)" if issues else "Verified"
    text = f"""# Pipeline Run Report

- **Run Timestamp**: {report['timestamp']}
- **Total Dataset Hours**: {dataset['hours']:.4f} h (PS max 200 h)
- **Final Manifest Records**: {dataset['records']} clips
- **Validation Issues**: {len(issues)}

## Synthesis Quality & Efficiency
- **Pairs Attempted**: {stats['pairs']}
- **Clips Kept**: {stats['kept']}
- **Clips Failed**: {stats['failed']}
- **Pairs Skipped (Resumed)**: {stats['skipped']}
- **Pairs Skipped (Failed Earlier, use --retry-failed)**: {stats['skipped_failed']}
- **Total Attempts**: {stats['attempts']}
- **Attempts per Kept Clip**: {stats['attempts_per_kept']}
- **First-Try Pass Rate**: {round((stats['first_try_rate'] or 0.0) * 100, 1)}%

## Filter Rejection Reasons
| Reason | Count |
|---|---|
{reasons}
## Schema & Audio Compliance
- **Mono 16-bit 24 kHz WAV, duration <= 60s, sentence-final punctuation & script rules**: {compliance}
- **Issues Found**: {len(issues)}
"""
    if issues:
        text += "\n### Issues List:\n" + "".join(f"- {issue}\n" for issue in issues[:20])
    return text
