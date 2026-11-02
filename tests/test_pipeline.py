from conftest import FakeASR
from meeseks.config import Config
from meeseks.io.manifest import read_jsonl
from meeseks.pipeline import run_pipeline
from meeseks.voices.reference import save_bank


def test_pipeline_end_to_end_with_compose_and_reports(tmp_path, synth, refs, sentences):
    bank_path = tmp_path / "refs.csv"
    save_bank(bank_path, refs)

    # Add an invalid sentence to verify filtering
    all_sentences = list(sentences) + [
        {"id": "BAD_1", "text": "बिना विराम चिह्न वाला वाक्य", "keys": []},
        {"id": "BAD_2", "text": "इसमें 123 अंक हैं।", "keys": []},
    ]

    cfg = Config(max_attempts=2, compose_min_sec=2.0, compose_max_sec=15.0)
    asr = FakeASR(synth)

    out_dir = tmp_path / "pipeline_run"
    run_info = run_pipeline(
        cfg=cfg,
        sentences_source=all_sentences,
        bank_path=bank_path,
        out_dir=out_dir,
        synth=synth,
        asr=asr,
        compose=True,
        progress=None,
    )

    # 1. Invalid sentences were filtered out
    invalid = read_jsonl(out_dir / "invalid_sentences.jsonl")
    assert len(invalid) == 2
    assert {x["id"] for x in invalid} == {"BAD_1", "BAD_2"}

    # 2. Output manifest and report files exist
    assert (out_dir / "dataset" / "manifest.jsonl").exists()
    assert (out_dir / "report.json").exists()
    assert (out_dir / "REPORT.md").exists()
    assert (out_dir / "run_info.json").exists()

    # 3. Validation passed
    val = run_info["validation"]
    assert val["issues"] == []
    assert val["records"] > 0
