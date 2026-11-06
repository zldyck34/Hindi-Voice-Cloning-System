"""Optional WavLM speaker-similarity verification check."""
from __future__ import annotations

import numpy as np


_CACHED_EXTRACTOR = None
_CACHED_MODEL = None
_CACHED_DEVICE = None


def get_wavlm(device: str | None = None):
    """Retrieve or initialize cached WavLM model and feature extractor."""
    global _CACHED_EXTRACTOR, _CACHED_MODEL, _CACHED_DEVICE
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if _CACHED_MODEL is None or _CACHED_DEVICE != device:
        _CACHED_EXTRACTOR = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        _CACHED_MODEL = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
        _CACHED_MODEL.to(device)
        _CACHED_MODEL.eval()
        _CACHED_DEVICE = device

    return _CACHED_EXTRACTOR, _CACHED_MODEL, _CACHED_DEVICE


def check_speaker_similarity(
    audio1: np.ndarray,
    audio2: np.ndarray,
    sr: int = 24000,
    threshold: float | None = None,
    device: str | None = None,
) -> tuple[bool, float]:
    """Compare speaker similarity using WavLM embeddings if threshold is configured.
    
    If threshold is None, the check is skipped and returns (True, 1.0).
    """
    if threshold is None or threshold <= 0.0:
        return True, 1.0

    import torch

    feature_extractor, model, dev = get_wavlm(device)

    # Resample to 16 kHz if needed
    if sr != 16000:
        from ..audio.convert import resample
        a1 = resample(audio1, sr, 16000)
        a2 = resample(audio2, sr, 16000)
    else:
        a1, a2 = audio1, audio2

    inputs1 = feature_extractor(a1, sampling_rate=16000, return_tensors="pt")
    inputs2 = feature_extractor(a2, sampling_rate=16000, return_tensors="pt")
    inputs1 = {k: v.to(dev) for k, v in inputs1.items()}
    inputs2 = {k: v.to(dev) for k, v in inputs2.items()}

    with torch.inference_mode():
        emb1 = model(**inputs1).embeddings
        emb2 = model(**inputs2).embeddings
        sim = torch.cosine_similarity(emb1, emb2).item()

    keep = sim >= threshold
    return keep, float(sim)
