"""Assembly stage: compose single sentences into 10-55s clips and validate manifest."""
from __future__ import annotations

from pathlib import Path

from ..audio.compose import compose_speaker_clips
from ..io.manifest import read_jsonl, validate_manifest, write_jsonl


def assemble_dataset(
    synth_manifest_path: str | Path,
    synth_audio_root: str | Path,
    out_dir: str | Path,
    min_sec: float = 10.0,
    max_sec: float = 55.0,
    silence_ms: int = 350,
    stage: str = "synth",
    progress=print,
) -> dict:
    """Assemble final composed dataset from synthesized single-sentence clips."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    manifest_out = dest / "manifest.jsonl"

    if progress:
        progress(f"Reading single-sentence manifest from {synth_manifest_path}...")
    records = read_jsonl(synth_manifest_path)
    if not records:
        raise ValueError(f"No records found in {synth_manifest_path}")

    if progress:
        progress(f"Composing {len(records)} sentence clips into {min_sec}-{max_sec}s clips (silence={silence_ms}ms)...")

    composed_records, comp_stats = compose_speaker_clips(
        records,
        audio_root=synth_audio_root,
        out_dir=dest,
        min_sec=min_sec,
        max_sec=max_sec,
        silence_ms=silence_ms,
    )

    write_jsonl(manifest_out, composed_records)
    if progress:
        progress(f"Wrote {len(composed_records)} composed records to {manifest_out}")

    val = validate_manifest(manifest_out, audio_root=dest, stage=stage)
    return {
        "composed_records": len(composed_records),
        "total_hours": comp_stats["total_hours"],
        "avg_duration_sec": comp_stats["avg_duration_sec"],
        "validation": val,
    }
