"""Mr. Meeseks 🥒: Production-Grade Hindi voice-cloning data pipeline."""
from __future__ import annotations

from meeseks.config import Config
from meeseks.pipeline import run_pipeline
from meeseks import schema

__version__ = "0.1.0"

__all__ = [
    "Config",
    "run_pipeline",
    "schema",
    "__version__",
]
