"""Pydantic schemas and PS 5.2 manifest validation and I/O."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Pydantic v2 Models for PS 5.2 Compliance
# ---------------------------------------------------------------------------

class SourceInfo(BaseModel):
    """Source provenance tracking required by Problem Statement Section 5.2."""

    corpus: str = Field(..., description="Corpus identifier")
    source_file: str = Field(..., description="Source file name or identifier")
    start: float = Field(0.0, ge=0.0, description="Start timestamp in source file")
    end: float = Field(..., gt=0.0, description="End timestamp in source file")
    synthetic: bool = Field(True, description="True for synthetic speech output")
    model: str = Field(..., description="TTS generation model ID")
    voice: str = Field(..., description="Reference voice identifier")

    @model_validator(mode="after")
    def check_non_empty(self) -> SourceInfo:
        for field in ("corpus", "source_file", "model", "voice"):
            if not getattr(self, field):
                raise ValueError(f"Source field '{field}' must not be empty")
        return self


class SentenceRecord(BaseModel):
    """Sentence-level translation and alignment record."""

    hi_text: str = Field(..., description="Verbatim Devanagari Hindi text")
    hi_start: float | None = Field(None, ge=0.0, description="Sentence start time in seconds")
    hi_end: float | None = Field(None, gt=0.0, description="Sentence end time in seconds")
    en_text: str | None = Field(None, description="English translation")
    en_alt: list[str] | None = Field(default_factory=list, description="Alternative English translations")

    @model_validator(mode="after")
    def check_time_ordering(self) -> SentenceRecord:
        if self.hi_start is not None and self.hi_end is not None:
            if self.hi_end <= self.hi_start:
                raise ValueError(f"hi_end ({self.hi_end}) must be greater than hi_start ({self.hi_start})")
        return self


class WordRecord(BaseModel):
    """Word-level alignment timestamp record."""

    w: str = Field(..., description="Word token")
    start: float = Field(..., ge=0.0, description="Word start time in seconds")
    end: float = Field(..., gt=0.0, description="Word end time in seconds")

    @model_validator(mode="after")
    def check_bounds(self) -> WordRecord:
        if self.end < self.start:
            raise ValueError(f"Word '{self.w}' end time ({self.end}) must be >= start time ({self.start})")
        return self


class ManifestRecord(BaseModel):
    """Complete Problem Statement Section 5.2 JSONL manifest record."""

    id: str = Field(..., description="Unique clip identifier")
    audio: str = Field(..., description="Relative or absolute path to 24 kHz WAV audio")
    duration: float = Field(..., gt=0.0, le=60.0, description="Audio duration in seconds (max 60s)")
    speaker_id: str = Field(..., description="Speaker identifier")
    source: SourceInfo = Field(..., description="Provenance information")
    sentences: list[SentenceRecord] = Field(..., min_length=1, description="Sentence segments")
    hi_words: list[WordRecord] = Field(default_factory=list, description="Word-level alignments")
    translation_method: str | None = Field(None, description="Translation engine/method")


class ReferenceVoice(BaseModel):
    """Reference speaker entry from the Lahaja reference bank."""

    id: str
    speaker: str
    file: str
    text: str
    text_source: str = "lahaja_verbatim"
    language: str = "hi"
    gender: str = "Female"
    native_language: str = "Hindi"
    state: str = "Unknown"
    district: str = "Unknown"
    source: str = "ai4bharat/Lahaja"
    consent: str = "CC-BY-4.0"
    duration: float = 0.0
    notes: str = ""


class QualityCheckResult(BaseModel):
    """Result of quality gate (ASR check + CER + speaking rate)."""

    passed: bool
    cer: float
    wer: float
    matched_keys: list[str] = Field(default_factory=list)
    missing_keys: list[str] = Field(default_factory=list)
    rate_ratio: float | None = None
    reason: str = ""


# ---------------------------------------------------------------------------
# JSONL & Manifest Helpers
# ---------------------------------------------------------------------------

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


def read_sentences(path: str | Path) -> list[dict]:
    """Read sentences from a .jsonl, .csv, or .txt file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sentence file not found: {path}")

    ext = p.suffix.lower()
    items = []

    if ext == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" not in obj and "hi_text" not in obj:
                    raise ValueError(f"{path} line {line_no}: missing 'text'")
                if "text" not in obj:
                    obj["text"] = obj["hi_text"]
                obj["id"] = str(obj.get("id") or f"s{line_no:05d}")
                items.append(obj)

    elif ext == ".csv":
        with open(p, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_no, row in enumerate(reader, 1):
                if "text" not in row and "hi_text" not in row:
                    raise ValueError(f"{path} row {row_no}: missing 'text'")
                if "text" not in row:
                    row["text"] = row["hi_text"]
                row["id"] = str(row.get("id") or f"s{row_no:05d}")
                if "keys" in row and isinstance(row["keys"], str):
                    row["keys"] = [k.strip() for k in row["keys"].split(";") if k.strip()]
                items.append(row)

    else:
        with open(p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                items.append({
                    "id": f"s{line_no:05d}",
                    "text": line,
                    "keys": [],
                    "category": "plain",
                })

    seen = set()
    for it in items:
        if it["id"] in seen:
            raise ValueError(f"Duplicate sentence id: {it['id']}")
        seen.add(it["id"])

    return items


def build_record(
    rec_id: str | None = None,
    audio_rel: str | None = None,
    duration: float = 0.0,
    speaker_id: str = "",
    hi_text: str = "",
    corpus: str = "synthetic-llm",
    source_file: str = "",
    model: str = "k2-fsa/OmniVoice",
    voice: str = "",
    hi_start: float | None = None,
    hi_end: float | None = None,
    en_text: str | None = None,
    en_alt: list[str] | None = None,
    translation_method: str = "",
    record_id: str | None = None,
    audio_path: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Build a manifest record complying with Sarvam Problem Statement Section 5.2."""
    rid = rec_id or record_id or "rec_001"
    apath = audio_rel or audio_path or f"{rid}.wav"
    dur = round(float(duration), 3)

    rec = {
        "id": rid,
        "audio": apath,
        "duration": dur,
        "speaker_id": speaker_id,
        "source": {
            "corpus": corpus,
            "source_file": source_file or Path(apath).name,
            "start": 0.0,
            "end": dur,
            "synthetic": True,
            "model": model,
            "voice": voice or speaker_id,
        },
        "sentences": [
            {
                "hi_text": hi_text,
                "hi_start": hi_start,
                "hi_end": hi_end,
                "en_text": en_text,
                "en_alt": list(en_alt or []),
            }
        ],
        "hi_words": [],
        "translation_method": translation_method,
    }
    if extra:
        rec.update(extra)
    return rec


def validate_record(
    rec: dict,
    audio_root: str | Path | None = None,
    stage: str = "synth",
    max_sec: float = 60.0,
) -> list[str]:
    """Validate a single record against PS rules."""
    from .text import text_issues
    issues = []
    rid = rec.get("id", "<no id>")

    for req in ("id", "audio", "duration", "speaker_id", "source", "sentences"):
        if req not in rec or rec[req] is None or rec[req] == "":
            issues.append(f"{rid}: missing required field '{req}'")

    dur = float(rec.get("duration", 0.0) or 0.0)
    if dur <= 0.0:
        issues.append(f"{rid}: duration {dur} must be > 0")
    if dur > max_sec:
        issues.append(f"{rid}: clip duration is {dur:.1f}s, limit is {max_sec}s")

    src = rec.get("source") or {}
    if not isinstance(src, dict):
        issues.append(f"{rid}: 'source' must be a JSON object")
    else:
        for k in ("corpus", "source_file", "model", "voice"):
            if not src.get(k):
                issues.append(f"{rid}: source.{k} must not be empty")

    sents = rec.get("sentences") or []
    if not sents:
        issues.append(f"{rid}: 'sentences' list must not be empty")

    for idx, s in enumerate(sents):
        ht = s.get("hi_text")
        for err in text_issues(ht):
            issues.append(f"{rid} sentences[{idx}]: {err}")

        if stage == "final":
            if not s.get("en_text"):
                issues.append(f"{rid} sentences[{idx}]: en_text is required in final stage")
            s_start = s.get("hi_start")
            s_end = s.get("hi_end")
            if s_start is None or s_end is None:
                issues.append(f"{rid} sentences[{idx}]: hi_start and hi_end are required in final stage")
            elif s_end <= s_start:
                issues.append(f"{rid} sentences[{idx}]: hi_end ({s_end}) must be > hi_start ({s_start})")

    if stage == "final":
        words = rec.get("hi_words") or []
        if not words:
            issues.append(f"{rid}: hi_words must not be empty in final stage")

    if audio_root:
        import soundfile as sf
        p = Path(audio_root) / rec.get("audio", "")
        if not p.exists():
            issues.append(f"{rid}: audio file does not exist: {p}")
        else:
            try:
                info = sf.info(str(p))
                if info.samplerate != 24000:
                    issues.append(f"{rid}: audio sample rate {info.samplerate} != 24000 Hz")
                if info.channels != 1:
                    issues.append(f"{rid}: audio channels {info.channels} != 1 (mono required)")
                if info.subtype != "PCM_16":
                    issues.append(f"{rid}: audio subtype {info.subtype} != PCM_16")
                if abs(info.duration - dur) > 0.2:
                    issues.append(f"{rid}: probed duration {info.duration:.2f}s != manifest {dur:.2f}s")
            except Exception as e:
                issues.append(f"{rid}: failed to read audio {p}: {e}")

    return issues


def validate_manifest(
    manifest_path: str | Path,
    audio_root: str | Path | None = None,
    stage: str = "synth",
    max_sec: float = 60.0,
) -> dict:
    """Validate full manifest.jsonl and compute summary statistics."""
    records = read_jsonl(manifest_path)
    issues = []
    total_dur = 0.0
    speakers = set()

    for r in records:
        issues.extend(validate_record(r, audio_root=audio_root, stage=stage, max_sec=max_sec))
        total_dur += float(r.get("duration", 0.0) or 0.0)
        speakers.add(r.get("speaker_id"))

    return {
        "records": len(records),
        "hours": round(total_dur / 3600.0, 3),
        "speakers": len(speakers),
        "issues": issues,
        "valid": len(issues) == 0,
    }
