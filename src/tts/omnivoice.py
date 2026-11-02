"""OmniVoice synthesizer implementation using k2-fsa/OmniVoice."""
from __future__ import annotations

from typing import Any
import numpy as np

from .base import Synthesizer


class OmniVoiceSynthesizer(Synthesizer):
    """Voice cloning synthesizer wrapper for OmniVoice."""

    name = "omnivoice"

    def __init__(self, model_name: str = "k2-fsa/OmniVoice", device: str | None = None):
        import torch

        self.model_name = model_name
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.dtype = torch.float16 if "cuda" in self.device else torch.float32

        from omnivoice import OmniVoice

        self.model = OmniVoice.from_pretrained(
            self.model_name,
            device_map=self.device,
            dtype=self.dtype,
        )

    def synthesize(self, text: str, ref_wav: str, ref_text: str, seed: int = 0) -> np.ndarray:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            outputs = self.model.generate(
                text=text,
                ref_audio=ref_wav,
                ref_text=ref_text,
            )

        if isinstance(outputs, list):
            audio = outputs[0]
        else:
            audio = outputs

        if hasattr(audio, "cpu"):
            audio = audio.cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        return audio

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model_name,
            "device": self.device,
        }
