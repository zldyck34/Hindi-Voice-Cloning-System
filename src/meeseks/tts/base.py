"""Synthesizer protocol definition."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Synthesizer(Protocol):
    """Protocol for zero-shot text-to-speech synthesis engines."""

    name: str

    def synthesize(
        self,
        text: str,
        ref_wav: str | Path,
        ref_text: str,
        seed: int = 0,
    ) -> np.ndarray:
        """Synthesize text in the voice timbre of ref_wav/ref_text.

        Args:
            text: Text to synthesize in Hindi.
            ref_wav: Path to 24 kHz reference WAV audio clip.
            ref_text: Exact transcript of the reference audio clip.
            seed: Deterministic random seed.

        Returns:
            Mono float32 1D numpy array sampled at 24,000 Hz.
        """
        ...

    def info(self) -> dict:
        """Return library and model version metadata for auditability."""
        ...
