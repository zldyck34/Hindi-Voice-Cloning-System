"""Part A manifest records (PS section 5.2) and manifest validation logic."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import soundfile as sf

from ..text.rules import text_issues


def write_jsonl(path: str | Path, records: Sequence[dict], append: bool = False) -> None:
    """Write or append records to a JSON Lines file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(p, mode, encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    """Read all records from a JSON Lines file."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_record(
    rec_id: str,
    audio_rel: str,
    duration: float,
    speaker_id: str,
    hi_text: str,
    corpus: str,
    source_file: str,
    model: str,
    voice: str,
    en_text: str = "",
    en_alt: list[str] | None = None,
    translation_method: str = "",
    extra: dict | None = None,
) -> dict:
    """Build a manifest record complying with Sarvam Problem Statement Section 5.2."""
    dur = round(float(duration), 3)
    rec = {
        "id": rec_id,
        "audio": audio_rel,
        "duration": dur,
        "speaker_id": speaker_id,
        "source": {
            "corpus": corpus,
            "source_file": source_file,
            "start": 0.0,
            "end": dur,
            "synthetic": True,
            "model": model,
            "voice": voice,
        },
        "sentences": [
            {
                "hi_text": hi_text,
                "hi_start": None,
                "hi_end": None,
                "en_text": en_text,
                "en_alt": list(en_alt or []),
            }
        ],
        "hi_words": [],
        "translation_method": translation_method,
    }
    if extra:
        rec["pipeline"] = extra
    return rec


def validate_record(
    rec: dict,
    audio_root: str | Path = ".",
    stage: str = "synth",
    sample_rate: int = 24000,
    max_sec: float = 60.0,
) -> list[str]:
    """Validate a single record against Problem Statement criteria.

    stage='synth' allows pending word alignment and translation fields.
    stage='final' enforces populated word alignment and English translations.
    """
    issues = []
    rid = rec.get("id", "?")

    def err(msg: str) -> None:
        issues.append(f"{rid}: {msg}")

    # Top-level required fields
    for field in ("id", "audio", "duration", "speaker_id", "source", "sentences", "hi_words", "translation_method"):
        if field not in rec:
            err(f"missing field '{field}'")
    if issues:
        return issues

    # Source block validation
    src = rec["source"]
    for k in ("corpus", "source_file", "start", "end", "synthetic"):
        if k not in src or src[k] in (None, ""):
            if not (k in ("start", "synthetic") and src.get(k) in (0, 0.0, False)):
                err(f"source.{k} is empty")

    if src.get("synthetic"):
        for k in ("model", "voice"):
            if not src.get(k):
                err(f"synthetic record needs source.{k}")

    # Audio file physical checks
    ap = Path(audio_root) / rec["audio"]
    if not ap.exists():
        err(f"audio file not found: {ap}")
    else:
        try:
            info = sf.info(str(ap))
            if info.channels != 1:
                err(f"audio must be mono, has {info.channels} channels")
            if info.samplerate != sample_rate:
                err(f"audio must be {sample_rate} Hz, is {info.samplerate}")
            if info.subtype != "PCM_16":
                err(f"audio must be 16-bit PCM, is {info.subtype}")
            dur = info.frames / info.samplerate
            if abs(dur - rec["duration"]) > 0.05:
                err(f"duration field {rec['duration']} differs from file ({dur:.3f}s)")
            if dur > max_sec:
                err(f"clip duration is {dur:.1f}s, limit is {max_sec}s")
        except Exception as e:
            err(f"failed reading audio file {ap}: {e}")

    # Sentence checks
    if not rec["sentences"]:
        err("no sentences")
    for s in rec["sentences"]:
        for t_err in text_issues(s.get("hi_text", "")):
            err(t_err)
        if stage == "final":
            if s.get("hi_start") is None or s.get("hi_end") is None:
                err("sentence timing missing (run alignment stage)")
            if not s.get("en_text", "").strip():
                err("en_text missing (run translation stage)")

    # Word-level alignment checks
    last_start, last_end = -1.0, 0.0
    for w in rec["hi_words"]:
        w_text = w.get("w", "")
        start = w.get("start", 0.0)
        end = w.get("end", 0.0)
        if start < 0 or end < start or start < last_start - 1e-6:
            err(f"word times not ordered or negative at '{w_text}'")
            break
        if start < last_end - 0.05:
            err(f"word '{w_text}' overlaps previous word by more than 50 ms")
            break
        if rec.get("duration") and end > rec["duration"] + 0.05:
            err(f"word '{w_text}' ends after clip duration")
            break
        last_start, last_end = start, end

    if stage == "final" and not rec["hi_words"]:
        err("hi_words missing (run alignment stage)")

    return issues


def validate_manifest(
    path: str | Path,
    audio_root: str | Path = ".",
    stage: str = "synth",
    **kw,
) -> dict:
    """Validate all records in a manifest JSONL file against PS rules."""
    records = read_jsonl(path)
    issues = []
    seen_ids = set()

    for r in records:
        rid = r.get("id")
        if rid in seen_ids:
            issues.append(f"{rid}: duplicate id")
        seen_ids.add(rid)
        issues += validate_record(r, audio_root, stage, **kw)

    hours = sum(r.get("duration", 0.0) for r in records) / 3600.0
    return {
        "records": len(records),
        "hours": round(hours, 4),
        "issues": issues,
    }
