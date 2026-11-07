"""Unit tests for Hugging Face Hub dataset preparation, ordering, and sync."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from meeseks.hf import prepare_hf_dataset, upload_to_hf_hub
from meeseks.schema import read_jsonl, write_jsonl


def make_dummy_source(tmp_path: Path, count: int = 5) -> Path:
    src_dir = tmp_path / "source"
    audio_dir = src_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    records = []
    sr = 24000
    for i in range(1, count + 1):
        rel_audio = f"audio/raw_{i}.wav"
        y = np.zeros(int(sr * 1.5), dtype=np.float32)
        sf.write(str(src_dir / rel_audio), y, sr, subtype="PCM_16")

        records.append({
            "id": f"raw_{i}",
            "audio": rel_audio,
            "duration": 1.5,
            "speaker_id": f"spk_{i % 2}",
            "source": {
                "corpus": "test",
                "source_file": rel_audio,
                "start": 0.0,
                "end": 1.5,
                "synthetic": True,
                "model": "test",
                "voice": "voice_1",
            },
            "sentences": [
                {
                    "hi_text": f"यह वाक्य संख्या {i} है।",
                    "hi_start": 0.05,
                    "hi_end": 1.45,
                    "en_text": f"This is sentence number {i}.",
                    "en_alt": [],
                }
            ],
            "hi_words": [],
            "translation_method": "manual",
            "pipeline": {
                "category": "banking",
                "cer": 0.02,
            },
        })

    write_jsonl(src_dir / "manifest.jsonl", records)
    return src_dir


def test_prepare_hf_dataset_sequential_order(tmp_path: Path):
    src = make_dummy_source(tmp_path, count=12)
    hf_dir = tmp_path / "hf_dataset"

    stats = prepare_hf_dataset(source_dir=src, out_dir=hf_dir, prefix="vc_", digits=4)
    assert stats["records"] == 12
    assert stats["first_id"] == "vc_0001"
    assert stats["last_id"] == "vc_0012"
    assert stats["total_hours"] == round((12 * 1.5) / 3600.0, 4)

    # Check files created
    assert (hf_dir / "metadata.csv").exists()
    assert (hf_dir / "manifest.jsonl").exists()
    assert (hf_dir / "README.md").exists()
    assert (hf_dir / "audio" / "vc_0001.wav").exists()
    assert (hf_dir / "audio" / "vc_0012.wav").exists()

    # Check metadata.csv contents
    with open(hf_dir / "metadata.csv", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 12
        assert reader[0]["file_name"] == "audio/vc_0001.wav"
        assert reader[0]["id"] == "vc_0001"
        assert reader[0]["transcription"] == "यह वाक्य संख्या 1 है।"
        assert float(reader[0]["duration"]) == 1.5
        assert reader[0]["en_text"] == "This is sentence number 1."

    # Check manifest.jsonl contents
    manifest_recs = read_jsonl(hf_dir / "manifest.jsonl")
    assert len(manifest_recs) == 12
    assert manifest_recs[0]["id"] == "vc_0001"
    assert manifest_recs[0]["audio"] == "audio/vc_0001.wav"
    assert manifest_recs[11]["id"] == "vc_0012"
    assert manifest_recs[11]["audio"] == "audio/vc_0012.wav"

    # Check README.md frontmatter
    readme = (hf_dir / "README.md").read_text(encoding="utf-8")
    assert "metadata.csv" in readme
    assert "dtype: audio" in readme
    assert "language:\n- hi" in readme


def test_upload_to_hf_hub_checks_permissions(tmp_path: Path, monkeypatch):
    hf_dir = tmp_path / "staged"
    hf_dir.mkdir()

    # Missing metadata.csv raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        upload_to_hf_hub(hf_dir, repo_id="namang34/test-dataset")

    # Staged with metadata.csv and audio/
    (hf_dir / "metadata.csv").write_text("file_name,transcription\n", encoding="utf-8")
    (hf_dir / "audio").mkdir()

    # Mock HfApi returning read-only token
    class MockHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self):
            return {
                "name": "namang34",
                "auth": {"accessToken": {"displayName": "Test-Token", "role": "read"}},
            }

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", MockHfApi)

    with pytest.raises(PermissionError) as exc_info:
        upload_to_hf_hub(hf_dir, repo_id="namang34/test-dataset")
    assert "read" in str(exc_info.value)
    assert "write" in str(exc_info.value)
