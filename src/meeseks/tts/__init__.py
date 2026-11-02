"""Text-to-speech synthesis modules and protocols."""

from .base import Synthesizer
from .omnivoice import OmniVoiceSynth

__all__ = ["Synthesizer", "OmniVoiceSynth"]
