"""Optional WavLM speaker-similarity check (lazy loaded)."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from ..audio.convert import read_audio, resample


class WavLMSpeakerSimilarity:
    """Evaluates speaker acoustic similarity using WavLM x-vector embeddings."""

    def __init__(self, model_name: str = "microsoft/wavlm-base-plus-sv", device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._fe = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        dev = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._fe = AutoFeatureExtractor.from_pretrained(self.model_name)
        self._model = WavLMForXVector.from_pretrained(self.model_name).to(dev).eval()
        self.device = dev

    def embedding(self, y: np.ndarray, sr: int = 24000):
        """Extract normalised L2 speaker embedding tensor at 16 kHz."""
        self._load()
        import torch

        y16 = resample(np.asarray(y, dtype=np.float32), sr, 16000)
        inp = self._fe(y16, sampling_rate=16000, return_tensors="pt", padding=True)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            emb = self._model(**inp).embeddings
        return torch.nn.functional.normalize(emb, dim=-1)[0]

    def similarity(self, wav1: str | Path | np.ndarray, wav2: str | Path | np.ndarray, sr: int = 24000) -> float:
        """Compute cosine similarity between two audio clips (range -1.0 to 1.0)."""
        self._load()
        import torch

        if isinstance(wav1, (str, Path)):
            y1, s1 = read_audio(wav1)
        else:
            y1, s1 = wav1, sr

        if isinstance(wav2, (str, Path)):
            y2, s2 = read_audio(wav2)
        else:
            y2, s2 = wav2, sr

        e1 = self.embedding(y1, s1)
        e2 = self.embedding(y2, s2)
        sim = float(torch.dot(e1, e2).cpu().item())
        return round(sim, 4)
