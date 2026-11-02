from meeseks.io.manifest import write_jsonl
from meeseks.quality.qa import error_rate_bound, sample_for_listening, tally_audit


def test_error_rate_bound_statistical_properties():
    # 0 errors in 60 samples proves failure rate <= ~4.87% at 95% confidence
    bound_60 = error_rate_bound(sample_size=60, errors=0, confidence=0.95)
    assert 0.045 < bound_60 < 0.052

    # 0 errors in 300 samples proves failure rate < 1% at 95% confidence
    bound_300 = error_rate_bound(sample_size=300, errors=0, confidence=0.95)
    assert bound_300 < 0.010


def test_sample_for_listening_and_tally_audit(tmp_path):
    manifest_p = tmp_path / "manifest.jsonl"
    recs = []
    for i in range(10):
        recs.append({
            "id": f"rec_{i}",
            "audio": f"audio/rec_{i}.wav",
            "duration": 5.0,
            "speaker_id": f"spk_{i % 3}",
            "sentences": [{"hi_text": f"परीक्षण वाक्य {i}।"}],
        })
    write_jsonl(manifest_p, recs)

    sheet_p = tmp_path / "audit.csv"
    sampled = sample_for_listening(manifest_p, sample_size=5, out_csv=sheet_p)
    assert len(sampled) == 5
    assert sheet_p.exists()

    # Fill in auditor responses in sheet
    sheet_p.write_text(
        "id,audio,duration,speaker_id,hi_text,auditor_status,auditor_notes\n"
        "rec_0,audio/rec_0.wav,5.0,spk_0,परीक्षण वाक्य 0।,PASS,क्लियर\n"
        "rec_1,audio/rec_1.wav,5.0,spk_1,परीक्षण वाक्य 1।,PASS,अच्छा\n"
        "rec_2,audio/rec_2.wav,5.0,spk_2,परीक्षण वाक्य 2।,FAIL,शब्द छूटा\n",
        encoding="utf-8",
    )

    tally = tally_audit(sheet_p)
    assert tally["total_reviewed"] == 3
    assert tally["passed"] == 2
    assert tally["failed"] == 1
