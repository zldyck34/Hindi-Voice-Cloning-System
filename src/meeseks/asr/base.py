"""Automatic Speech Recognition protocol definition."""
from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class ASR(Protocol):
    """Protocol for speech-to-text verification models."""

    name: str

    def transcribe(self, y: np.ndarray, sr: int = 24000) -> str:
        """Transcribe audio into text.

        Args:
            y: Audio waveform array (mono float32).
            sr: Sample rate in Hz (default 24,000 Hz).

        Returns:
            Verbatim transcription string.
        """
        ...

    def info(self) -> dict:
        """Return model metadata for reproducibility."""
        ...
