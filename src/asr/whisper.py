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

        is_cuda = (
            "cuda" in str(self.device)
            or isinstance(self.device, int)
            or (hasattr(torch, "device") and isinstance(self.device, torch.device) and self.device.type == "cuda")
        )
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

    def transcribe(self, audio: np.ndarray, sr: int = 24000) -> str:
        import torch

        if audio is None or len(audio) == 0:
            return ""

        audio_float = np.asarray(audio, dtype=np.float32)
        if not np.isfinite(audio_float).all():
            return ""

        if audio_float.ndim > 1:
            audio_float = audio_float.mean(axis=1)

        # Skip ultra-short or near-silent clips that can crash Whisper feature extractor
        if len(audio_float) < int(sr * 0.1) or np.max(np.abs(audio_float)) < 1e-5:
            return ""

        input_data = {"raw": audio_float, "sampling_rate": sr}
        generate_kwargs: dict[str, Any] = {
            "language": self.language,
            "task": "transcribe",
            "temperature": 0.0,
            "no_repeat_ngram_size": 4,
            "max_new_tokens": 440,
            "condition_on_previous_text": False,
            "compression_ratio_threshold": 2.4,
            "logprob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }

        try:
            with torch.inference_mode():
                result = self.pipe(input_data, generate_kwargs=generate_kwargs)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                with torch.inference_mode():
                    result = self.pipe(input_data, generate_kwargs=generate_kwargs)
            except Exception:
                return ""
        except Exception:
            return ""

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

        if not audios:
            return []

        # Validate and prepare inputs
        valid_indices = []
        inputs = []
        for idx, a in enumerate(audios):
            if a is None or len(a) == 0:
                continue
            af = np.asarray(a, dtype=np.float32)
            if not np.isfinite(af).all():
                continue
            if af.ndim > 1:
                af = af.mean(axis=1)
            if len(af) < int(sr * 0.1) or np.max(np.abs(af)) < 1e-5:
                continue
            inputs.append({"raw": af, "sampling_rate": sr})
            valid_indices.append(idx)

        out = [""] * len(audios)
        if not inputs:
            return out

        generate_kwargs: dict[str, Any] = {
            "language": self.language,
            "task": "transcribe",
            "temperature": 0.0,
            "no_repeat_ngram_size": 4,
            "max_new_tokens": 440,
            "condition_on_previous_text": False,
            "compression_ratio_threshold": 2.4,
            "logprob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }

        try:
            with torch.inference_mode():
                results = self.pipe(inputs, batch_size=batch_size, generate_kwargs=generate_kwargs)
            for orig_idx, r in zip(valid_indices, results):
                if isinstance(r, dict):
                    out[orig_idx] = str(r.get("text", "")).strip()
                else:
                    out[orig_idx] = str(r).strip()
        except torch.cuda.OutOfMemoryError:
            # On batch OOM, clear cache and fall back to sequential item-by-item processing
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for orig_idx, inp in zip(valid_indices, inputs):
                try:
                    with torch.inference_mode():
                        res = self.pipe(inp, generate_kwargs=generate_kwargs)
                    out[orig_idx] = str(res.get("text", "") if isinstance(res, dict) else res).strip()
                except Exception:
                    out[orig_idx] = ""
        except Exception:
            for orig_idx, inp in zip(valid_indices, inputs):
                try:
                    with torch.inference_mode():
                        res = self.pipe(inp, generate_kwargs=generate_kwargs)
                    out[orig_idx] = str(res.get("text", "") if isinstance(res, dict) else res).strip()
                except Exception:
                    out[orig_idx] = ""

        return out
