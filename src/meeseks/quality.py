"""Quality assurance filtering, keep decisions, speaker similarity, and statistical bounds."""
from __future__ import annotations

import collections
import csv
from pathlib import Path
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Keep Decision Gate
# ---------------------------------------------------------------------------

def decide(
    clip_result: dict,
    cer_limit: float = 0.20,
    cer_limit_no_keys: float = 0.25,
    rate_ratio: float | None = None,
    min_rate_ratio: float = 0.5,
    max_rate_ratio: float = 1.8,
) -> tuple[bool, str]:
    """Decide whether to KEEP or REJECT a synthesized audio clip.

    Calibrated keep rule:
    1. If sentence has key spans: keep if ALL key spans found OR CER <= cer_limit (0.20).
    2. If sentence has NO key spans: keep if CER <= cer_limit_no_keys (0.25).
    3. Speaking rate guard: if rate_ratio is provided, must be within [min_rate_ratio, max_rate_ratio].
    """
    if rate_ratio is not None:
        if rate_ratio < min_rate_ratio or rate_ratio > max_rate_ratio:
            return False, f"Speaking rate ratio {rate_ratio:.2f} out of bounds [{min_rate_ratio}, {max_rate_ratio}]"

    keys_total = clip_result.get("keys_total", 0)
    all_keys = clip_result.get("all_keys", False)
    cer = clip_result.get("cer", 1.0)

    if np.isnan(cer):
        cer = 1.0

    if keys_total > 0:
        if all_keys or cer <= cer_limit:
            return True, "Passed (all keys matched or CER within threshold)"
        return False, f"Failed (keys missing and CER {cer:.3f} > {cer_limit})"
    else:
        if cer <= cer_limit_no_keys:
            return True, f"Passed (no keys, CER {cer:.3f} <= {cer_limit_no_keys})"
        return False, f"Failed (no keys, CER {cer:.3f} > {cer_limit_no_keys})"


# ---------------------------------------------------------------------------
# WavLM Speaker Similarity
# ---------------------------------------------------------------------------

class WavLMSpeakerSimilarity:
    """Computes cosine similarity between reference and synthesized speech embeddings using WavLM."""

    def __init__(self, model_name: str = "microsoft/wavlm-base-plus-sv", device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoFeatureExtractor.from_pretrained(self.model_name)
        self._model = AutoModelForAudioXVector.from_pretrained(self.model_name).to(dev)
        self._model.eval()

    def embed(self, y: np.ndarray, sr: int = 24000) -> np.ndarray:
        """Extract speaker embedding vector for an audio waveform."""
        self._load()
        import torch
        from .audio import resample

        if sr != 16000:
            y = resample(y, sr, 16000)

        inputs = self._processor(y, sampling_rate=16000, return_tensors="pt")
        dev = next(self._model.parameters()).device
        inputs = {k: v.to(dev) for k, v in inputs.items()}

        with torch.no_grad():
            emb = self._model(**inputs).embeddings
            emb = torch.nn.functional.normalize(emb, dim=-1)
            return emb.cpu().numpy()[0]

    def similarity(self, y1: np.ndarray, y2: np.ndarray, sr: int = 24000) -> float:
        """Compute cosine similarity between two speech waveforms."""
        e1 = self.embed(y1, sr)
        e2 = self.embed(y2, sr)
        cos_sim = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-9))
        return cos_sim


# ---------------------------------------------------------------------------
# QA Sampling, Clopper-Pearson Bounds & Tally
# ---------------------------------------------------------------------------

def sample_for_listening(
    manifest_path: str | Path,
    sample_size: int = 60,
    seed: int = 0,
    out_csv: str | Path | None = None,
) -> list[dict]:
    """Draw a balanced stratified sample of clips for human auditory review."""
    import json

    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return []

    by_speaker = collections.defaultdict(list)
    for r in records:
        spk = r.get("speaker_id", "unknown")
        by_speaker[spk].append(r)

    rng = np.random.default_rng(seed)
    sorted_speakers = sorted(by_speaker.keys())

    sampled = []
    spk_cycle = 0
    while len(sampled) < min(sample_size, len(records)):
        spk = sorted_speakers[spk_cycle % len(sorted_speakers)]
        pool = by_speaker[spk]
        if pool:
            idx = rng.integers(0, len(pool))
            sampled.append(pool.pop(idx))
        spk_cycle += 1

    if out_csv:
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["id", "audio", "duration", "speaker_id", "hi_text", "auditor_status", "auditor_notes"],
            )
            writer.writeheader()
            for r in sampled:
                s_text = " ".join(s.get("hi_text", "") for s in r.get("sentences", []))
                writer.writerow({
                    "id": r.get("id"),
                    "audio": r.get("audio"),
                    "duration": f"{r.get('duration', 0.0):.2f}",
                    "speaker_id": r.get("speaker_id"),
                    "hi_text": s_text,
                    "auditor_status": "UNREVIEWED",
                    "auditor_notes": "",
                })

    return sampled


def error_rate_bound(k_errors: int, n_samples: int, confidence: float = 0.95) -> float:
    """Compute Clopper-Pearson exact upper confidence limit for binomial error rate.

    With k=0 errors: bound = 1 - (1 - confidence)^(1 / n).
    """
    if n_samples <= 0:
        return 1.0

    if k_errors == 0:
        return float(1.0 - (1.0 - confidence) ** (1.0 / n_samples))

    from scipy.stats import beta
    return float(beta.ppf(confidence, k_errors + 1, n_samples - k_errors))


def tally_audit(audited_csv: str | Path, confidence: float = 0.95) -> dict:
    """Tally listening audit results and compute statistical upper bound on error rate."""
    total = 0
    passed = 0
    failed = 0
    unreviewed = 0

    with open(audited_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            status = row.get("auditor_status", "").strip().upper()
            if status in ("PASS", "GOOD", "KEEP", "1"):
                passed += 1
                total += 1
            elif status in ("FAIL", "BAD", "REJECT", "0"):
                failed += 1
                total += 1
            else:
                unreviewed += 1

    upper_bound = error_rate_bound(failed, total, confidence=confidence) if total > 0 else 1.0
    rate = (failed / total) if total > 0 else 0.0

    return {
        "total_reviewed": total,
        "passed": passed,
        "failed": failed,
        "unreviewed": unreviewed,
        "observed_failure_rate": rate,
        "upper_bound_failure_rate": upper_bound,
        "confidence": confidence,
    }
