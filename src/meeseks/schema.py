"""Consolidated Pydantic v2 schemas for Mr. Meeseks pipeline and PS 5.2 compliance."""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, model_validator


class SourceInfo(BaseModel):
    """Source provenance tracking required by Problem Statement Section 5.2."""

    corpus: str = Field(..., description="Corpus identifier (e.g. synthetic-llm)")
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
    hi_start: float = Field(..., ge=0.0, description="Sentence start time in seconds")
    hi_end: float = Field(..., gt=0.0, description="Sentence end time in seconds")
    en_text: str | None = Field(None, description="English translation")
    en_alt: str | None = Field(None, description="Alternative English translation")

    @model_validator(mode="after")
    def check_time_ordering(self) -> SentenceRecord:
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

    @model_validator(mode="after")
    def validate_clip_consistency(self) -> ManifestRecord:
        if not self.sentences:
            raise ValueError("Manifest record must contain at least one sentence")
        for s in self.sentences:
            if s.hi_end > self.duration + 0.15:  # 150ms tolerance
                raise ValueError(f"Sentence end {s.hi_end} exceeds clip duration {self.duration}")
        return self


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
