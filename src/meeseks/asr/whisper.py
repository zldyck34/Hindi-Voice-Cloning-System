"""Whisper large-v3 ASR wrapper for Hindi speech verification (lazy loaded)."""
from __future__ import annotations

import importlib.metadata as md
import numpy as np

from ..audio import resample


class WhisperASR:
    """ASR implementation wrapping Whisper large-v3."""

    name = "whisper"

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3",
        language: str = "hindi",
        device: str | None = None,
        model_id: str | None = None,
    ):
        self.model_name = model_id or model_name
        self.model_id = self.model_name
        self.language = language
        self.device = device
        self._pipe = None

    def _load(self):
        if self._pipe is not None:
            return
        import torch
        from transformers import pipeline

        cuda = torch.cuda.is_available() if self.device is None else str(self.device).startswith("cuda")
        dt = torch.float16 if cuda else torch.float32
        kw = dict(model=self.model_name, device=0 if cuda else -1)
        try:
            self._pipe = pipeline("automatic-speech-recognition", dtype=dt, **kw)
        except TypeError:
            self._pipe = pipeline("automatic-speech-recognition", torch_dtype=dt, **kw)

    def transcribe(self, y: np.ndarray, sr: int = 24000) -> str:
        """Transcribe audio into Hindi text."""
        self._load()
        y16 = resample(np.asarray(y, dtype=np.float32), sr, 16000)
        out = self._pipe(
            {"raw": y16, "sampling_rate": 16000},
            chunk_length_s=30,
            generate_kwargs={"language": self.language, "task": "transcribe"},
        )
        return out["text"].strip()

    def info(self) -> dict:
        try:
            tv = md.version("transformers")
        except md.PackageNotFoundError:
            tv = None
        return {"model": self.model_name, "language": self.language, "transformers": tv}
