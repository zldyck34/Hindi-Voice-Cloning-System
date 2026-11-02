"""Automatic Speech Recognition wrappers and protocols."""

from .base import ASR
from .whisper import WhisperASR

__all__ = ["ASR", "WhisperASR"]
