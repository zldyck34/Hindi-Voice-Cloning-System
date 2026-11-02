"""Mr. Meeseks 🥒: Production-Grade Hindi voice-cloning data engine."""
from __future__ import annotations

from meeseks.config import Config
from meeseks.pipeline import run_pipeline, run_synthesis
from meeseks import audio
from meeseks import quality
from meeseks import schema
from meeseks import text
from meeseks import voices

__version__ = "0.1.0"

__all__ = [
    "Config",
    "run_pipeline",
    "run_synthesis",
    "schema",
    "audio",
    "text",
    "voices",
    "quality",
    "__version__",
]
