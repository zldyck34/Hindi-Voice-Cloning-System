import numpy as np
import soundfile as sf

from meeseks.audio.compose import compose_speaker_clips


def test_compose_clips_with_digital_silence(tmp_path):
    sr = 24000
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()

    # Create 3 clips for speaker A (each 4.0s)
    records = []
    for i in range(3):
        rec_id = f"s_a_{i}"
        w_path = audio_dir / f"{rec_id}.wav"
        t = np.arange(int(sr * 4.0)) / sr
        sf.write(str(w_path), 0.3 * np.sin(2 * np.pi * 300 * t), sr, subtype="PCM_16")

        records.append({
            "id": rec_id,
            "audio": f"audio/{rec_id}.wav",
            "duration": 4.0,
            "speaker_id": "spk_A",
            "source": {"corpus": "test", "model": "mock", "voice": "spk_A"},
            "sentences": [{"hi_text": f"वाक्य {i}।", "hi_start": None, "hi_end": None, "en_text": "", "en_alt": []}],
        })

    out_dir = tmp_path / "composed"
    composed_recs, stats = compose_speaker_clips(
        records=records,
        audio_root=tmp_path,
        out_dir=out_dir,
        min_sec=10.0,
        max_sec=55.0,
        silence_ms=350,
        sr=sr,
    )

    assert len(composed_recs) == 1
    c = composed_recs[0]
    assert c["speaker_id"] == "spk_A"

    # Expected duration: 4.0 + 0.350 + 4.0 + 0.350 + 4.0 = 12.700s
    assert abs(c["duration"] - 12.700) < 0.05
    assert len(c["sentences"]) == 3

    # Check sentence boundaries
    s0, s1, s2 = c["sentences"]
    assert s0["hi_start"] == 0.0
    assert abs(s0["hi_end"] - 4.0) < 0.05

    assert abs(s1["hi_start"] - 4.35) < 0.05
    assert abs(s1["hi_end"] - 8.35) < 0.05

    assert abs(s2["hi_start"] - 8.70) < 0.05
    assert abs(s2["hi_end"] - 12.70) < 0.05

    # Check physical audio
    y, read_sr = sf.read(str(out_dir / c["audio"]))
    assert read_sr == 24000
    assert abs(len(y) / sr - 12.700) < 0.05

    # Verify digital silence in the 350ms gap between s0 and s1
    gap_samples = y[int(sr * 4.05): int(sr * 4.30)]
    assert np.all(gap_samples == 0.0)
