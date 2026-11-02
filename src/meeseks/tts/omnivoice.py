"""OmniVoice zero-shot voice cloning engine (lazy loaded)."""
from __future__ import annotations

import importlib.metadata as md
import random
from pathlib import Path

import numpy as np


class OmniVoiceSynth:
    """OmniVoice zero-shot cloning synthesizer conforming to Synthesizer protocol."""

    name = "omnivoice"

    def __init__(self, model_name: str = "k2-fsa/OmniVoice", device: str | None = None, model_id: str | None = None):
        self.model_name = model_id or model_name
        self.model_id = self.model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from omnivoice import OmniVoice

        dev = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        dt = torch.float16 if str(dev).startswith("cuda") else torch.float32
        self._model = OmniVoice.from_pretrained(self.model_name, device_map=dev, dtype=dt)
        self.device = dev

    def synthesize(
        self,
        text: str,
        ref_wav: str | Path,
        ref_text: str,
        seed: int = 0,
    ) -> np.ndarray:
        """Return mono float32 audio sampled at 24,000 Hz."""
        self._load()
        import torch

        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        out = self._model.generate(text=text, ref_audio=str(ref_wav), ref_text=ref_text)
        a = out[0]
        if hasattr(a, "detach"):
            a = a.detach().float().cpu().numpy()
        return np.asarray(a, dtype=np.float32).reshape(-1)

    def info(self) -> dict:
        """Version metadata for dataset provenance."""

        def v(pkg):
            try:
                return md.version(pkg)
            except md.PackageNotFoundError:
                return None

        return {
            "model": self.model_name,
            "omnivoice": v("omnivoice"),
            "torch": v("torch"),
            "transformers": v("transformers"),
            "device": str(self.device),
        }
