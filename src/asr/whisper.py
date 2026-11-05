"""Whisper ASR implementation using Hugging Face transformers pipeline."""
from __future__ import annotations

from typing import Any
import numpy as np

from .base import ASR


class WhisperASR(ASR):
    """ASR transcription verification using Whisper large-v3."""

    name = "whisper"

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3",
        language: str = "hindi",
        device: str | None = None,
    ):
        import torch
        from transformers import pipeline

        self.model_name = model_name
        self.language = language

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        torch_dtype = torch.float16 if "cuda" in self.device else torch.float32

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=self.device,
            torch_dtype=torch_dtype,
        )

    def transcribe(self, audio: np.ndarray, sr: int = 24000) -> str:
        import torch

        audio_float = np.asarray(audio, dtype=np.float32)
        if audio_float.ndim > 1:
            audio_float = audio_float.mean(axis=1)

        input_data = {"raw": audio_float, "sampling_rate": sr}
        generate_kwargs = {
            "language": self.language,
            "task": "transcribe",
            "temperature": 0.0,
        }

        with torch.inference_mode():
            result = self.pipe(input_data, generate_kwargs=generate_kwargs)

        if isinstance(result, dict):
            return str(result.get("text", "")).strip()
        return str(result).strip()
