"""Configuration schema and loader for Mr. Meeseks pipeline."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    """Pipeline configuration parameters with defaults calibrated for OmniVoice & Whisper."""

    sample_rate: int = 24000                    # PS requirement: mono 16-bit 24 kHz
    ref_target_sec: tuple = (4.0, 8.0)          # Sweet spot for reference audio clips
    ref_hard_sec: tuple = (3.0, 10.0)           # OmniVoice documented supported reference range
    tts_model: str = "k2-fsa/OmniVoice"
    asr_model: str = "openai/whisper-large-v3"
    asr_language: str = "hindi"
    asr_device: str | None = None               # None = inherit device; "cpu" to save VRAM
    device: str | None = None                   # None = "cuda:0" if available, else "cpu"
    max_attempts: int = 4                       # Retries with distinct seeds before flagging failure
    seed_base: int = 0
    cer_limit: float = 0.20                     # Keep if all keys found OR CER <= limit
    cer_limit_no_keys: float = 0.25             # Sentences without key spans judged on CER alone
    fuzzy: int = 75                             # Tolerant matching for names/brands (0 = exact only)
    max_clip_sec: float = 60.0                  # PS limit: clips <= 60 seconds
    save_rejected: bool = True                  # Retain rejected clips in rejected/ for inspection
    corpus_name: str = "synthetic-llm"          # Manifest source.corpus label
    compose_silence_ms: int = 350               # Digital silence between composed sentence audio
    compose_min_sec: float = 10.0               # Minimum duration for composed clips
    compose_max_sec: float = 55.0               # Maximum duration for composed clips (headroom for 60s)
    tail_trim_db: float = -22.0                 # Tail trim threshold relative to speech peak
    tail_margin_ms: int = 80                    # Margin retained after detected speech boundary
    min_rate_ratio: float = 0.5                 # Lower bound on speaking rate relative to reference
    max_rate_ratio: float = 1.8                 # Upper bound on speaking rate relative to reference
    check_speaking_rate: bool = False           # Speaking rate guard (off by default for unit tests)
    max_hours: float = 96.0                     # Total synthetic audio hour cap (for 100h with silence)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides) -> Config:
        """Load configuration from a JSON file and apply keyword overrides."""
        data = {}
        if path:
            p = Path(path)
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(f"Config file not found: {path}")

        # Filter out None overrides
        active_overrides = {k: v for k, v in overrides.items() if v is not None}
        data.update(active_overrides)

        valid_names = {f.name for f in fields(cls)}
        unknown = set(data) - valid_names
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")

        for tuple_key in ("ref_target_sec", "ref_hard_sec"):
            if tuple_key in data:
                data[tuple_key] = tuple(data[tuple_key])

        return cls(**data)

    def to_dict(self) -> dict:
        """Serialize configuration to a standard dictionary."""
        d = asdict(self)
        d["ref_target_sec"] = list(self.ref_target_sec)
        d["ref_hard_sec"] = list(self.ref_hard_sec)
        return d
