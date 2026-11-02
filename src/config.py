"""Configuration loader and typed dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class TextSourceConfig:
    name: str = "file"
    path: str = "data/sentences.jsonl"


@dataclass
class TTSConfig:
    name: str = "omnivoice"
    model: str = "k2-fsa/OmniVoice"
    device: str | None = None


@dataclass
class ASRConfig:
    name: str = "whisper"
    model: str = "openai/whisper-large-v3"
    language: str = "hindi"
    device: str | None = None


@dataclass
class Config:
    """Full pipeline configuration matching config.yaml specification."""

    text_source: TextSourceConfig = field(default_factory=TextSourceConfig)
    bank: str = "data/bank/bank.csv"
    tts: TTSConfig = field(default_factory=TTSConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)

    max_attempts: int = 4
    seed_base: int = 0
    cer_limit: float = 0.20
    cer_limit_no_keys: float = 0.25
    fuzzy: int = 75

    trim_speech_db: float = -22.0
    trim_margin_ms: int = 80
    rate_ratio_bounds: tuple[float, float] = (0.5, 1.8)
    min_speaker_similarity: float | None = None
    digit_chunk: int = 0

    gap_ms: int = 350
    session_sec: tuple[float, float] = (10.0, 55.0)
    max_hours: float = 200.0

    sample_rate: int = 24000
    save_rejected: bool = True
    corpus_name: str = "synthetic-llm"
    max_clip_sec: float = 60.0


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load configuration from a YAML file into a typed Config dataclass."""
    p = Path(path)
    if not p.exists():
        return Config()

    with open(p, "r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}

    ts_data = data.get("text_source", {})
    if isinstance(ts_data, dict):
        text_source = TextSourceConfig(
            name=ts_data.get("name", "file"),
            path=ts_data.get("path", "data/sentences.jsonl"),
        )
    else:
        text_source = TextSourceConfig(path=str(ts_data))

    tts_data = data.get("tts", {})
    if isinstance(tts_data, dict):
        tts = TTSConfig(
            name=tts_data.get("name", "omnivoice"),
            model=tts_data.get("model", "k2-fsa/OmniVoice"),
            device=tts_data.get("device"),
        )
    else:
        tts = TTSConfig(model=str(tts_data))

    asr_data = data.get("asr", {})
    if isinstance(asr_data, dict):
        asr = ASRConfig(
            name=asr_data.get("name", "whisper"),
            model=asr_data.get("model", "openai/whisper-large-v3"),
            language=asr_data.get("language", "hindi"),
            device=asr_data.get("device"),
        )
    else:
        asr = ASRConfig(model=str(asr_data))

    bounds = data.get("rate_ratio_bounds", (0.5, 1.8))
    if isinstance(bounds, list):
        bounds = tuple(bounds)

    session_sec = data.get("session_sec", (10.0, 55.0))
    if isinstance(session_sec, list):
        session_sec = tuple(session_sec)

    return Config(
        text_source=text_source,
        bank=str(data.get("bank", "data/bank/bank.csv")),
        tts=tts,
        asr=asr,
        max_attempts=int(data.get("max_attempts", 4)),
        seed_base=int(data.get("seed_base", 0)),
        cer_limit=float(data.get("cer_limit", 0.20)),
        cer_limit_no_keys=float(data.get("cer_limit_no_keys", 0.25)),
        fuzzy=int(data.get("fuzzy", 75)),
        trim_speech_db=float(data.get("trim_speech_db", -22.0)),
        trim_margin_ms=int(data.get("trim_margin_ms", 80)),
        rate_ratio_bounds=bounds,
        min_speaker_similarity=data.get("min_speaker_similarity"),
        digit_chunk=int(data.get("digit_chunk", 0)),
        gap_ms=int(data.get("gap_ms", 350)),
        session_sec=session_sec,
        max_hours=float(data.get("max_hours", 200.0)),
        sample_rate=int(data.get("sample_rate", 24000)),
        save_rejected=bool(data.get("save_rejected", True)),
        corpus_name=str(data.get("corpus_name", "synthetic-llm")),
        max_clip_sec=float(data.get("max_clip_sec", 60.0)),
    )
