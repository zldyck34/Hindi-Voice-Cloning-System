"""Whisper ASR implementation using Hugging Face transformers pipeline."""
from __future__ import annotations

from typing import Any, Sequence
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

        is_cuda = "cuda" in str(self.device)
        torch_dtype = torch.float16 if is_cuda else torch.float32

        # Hardware optimizations for Ampere / Ada Lovelace / Hopper (L4, A100, RTX 4090)
        if torch.cuda.is_available() and is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        model_kwargs: dict[str, Any] = {}
        if is_cuda:
            model_kwargs["attn_implementation"] = "sdpa"

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=self.device,
            torch_dtype=torch_dtype,
            model_kwargs=model_kwargs,
        )

        # Precompute Devanagari numerals prompt IDs once to prevent Latin transliterations
        try:
            tokenizer = getattr(self.pipe, "tokenizer", None)
            if tokenizer is not None:
                self.prompt_ids = tokenizer.get_prompt_ids("देवनागरी अंकों और शब्दों का उपयोग करें।")
            else:
                self.prompt_ids = None
        except Exception:
            self.prompt_ids = None

    def transcribe(self, audio: np.ndarray, sr: int = 24000) -> str:
        import torch

        audio_float = np.asarray(audio, dtype=np.float32)
        if audio_float.ndim > 1:
            audio_float = audio_float.mean(axis=1)

        input_data = {"raw": audio_float, "sampling_rate": sr}
        generate_kwargs: dict[str, Any] = {
            "language": self.language,
            "task": "transcribe",
            "temperature": 0.0,
        }
        if self.prompt_ids is not None:
            generate_kwargs["prompt_ids"] = self.prompt_ids

        with torch.inference_mode():
            result = self.pipe(input_data, generate_kwargs=generate_kwargs)

        if isinstance(result, dict):
            return str(result.get("text", "")).strip()
        return str(result).strip()

    def transcribe_batch(
        self,
        audios: Sequence[np.ndarray],
        sr: int = 24000,
        batch_size: int = 8,
    ) -> list[str]:
        """Transcribe multiple audio clips in parallel with batched GPU forward passes."""
        import torch

        inputs = []
        for a in audios:
            af = np.asarray(a, dtype=np.float32)
            if af.ndim > 1:
                af = af.mean(axis=1)
            inputs.append({"raw": af, "sampling_rate": sr})

        generate_kwargs: dict[str, Any] = {
            "language": self.language,
            "task": "transcribe",
            "temperature": 0.0,
        }
        if self.prompt_ids is not None:
            generate_kwargs["prompt_ids"] = self.prompt_ids

        with torch.inference_mode():
            results = self.pipe(inputs, batch_size=batch_size, generate_kwargs=generate_kwargs)

        out = []
        for r in results:
            if isinstance(r, dict):
                out.append(str(r.get("text", "")).strip())
            else:
                out.append(str(r).strip())
        return out
