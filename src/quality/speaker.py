"""Optional WavLM speaker-similarity verification check."""
from __future__ import annotations

import numpy as np


def check_speaker_similarity(
    audio1: np.ndarray,
    audio2: np.ndarray,
    sr: int = 24000,
    threshold: float | None = None,
) -> tuple[bool, float]:
    """Compare speaker similarity using WavLM embeddings if threshold is configured.
    
    If threshold is None, the check is skipped and returns (True, 1.0).
    """
    if threshold is None or threshold <= 0.0:
        return True, 1.0

    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
    model.eval()

    # Resample to 16 kHz if needed
    if sr != 16000:
        from ..audio.convert import resample
        a1 = resample(audio1, sr, 16000)
        a2 = resample(audio2, sr, 16000)
    else:
        a1, a2 = audio1, audio2

    inputs1 = feature_extractor(a1, sampling_rate=16000, return_tensors="pt")
    inputs2 = feature_extractor(a2, sampling_rate=16000, return_tensors="pt")

    with torch.inference_mode():
        emb1 = model(**inputs1).embeddings
        emb2 = model(**inputs2).embeddings
        sim = torch.cosine_similarity(emb1, emb2).item()

    keep = sim >= threshold
    return keep, float(sim)
