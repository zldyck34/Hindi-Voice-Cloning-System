import numpy as np
import pytest
from meeseks.pipeline import (
    assemble_dataset,
    run_pipeline,
    run_synthesis,
    stable_seed,
)
from meeseks.schema import read_jsonl, write_jsonl
from meeseks.voices import Reference, save_bank


def test_stable_seed():
    s1 = stable_seed(0, "clip_1", 1)
    s2 = stable_seed(0, "clip_1", 1)
    s3 = stable_seed(0, "clip_1", 2)
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < 2**31


def test_run_synthesis_and_resume(tmp_path, cfg, synth, sentences, refs):
    out_dir = tmp_path / "synth_run"
    from conftest import FakeASR
    asr = FakeASR(synth)

    stats = run_synthesis(
        cfg=cfg,
        sentences=sentences,
        refs=refs,
        synth=synth,
        asr=asr,
        out_dir=out_dir,
        limit=2,
    )
    assert stats["kept"] == 2
    manifest_p = out_dir / "synth_manifest.jsonl"
    assert manifest_p.exists()
    assert len(read_jsonl(manifest_p)) == 2

    # Second run should skip already generated items
    stats2 = run_synthesis(
        cfg=cfg,
        sentences=sentences,
        refs=refs,
        synth=synth,
        asr=asr,
        out_dir=out_dir,
        limit=2,
    )
    assert stats2["skipped"] == 2


def test_pipeline_dry_run(tmp_path, cfg, sentences, refs):
    s_p = tmp_path / "sentences.jsonl"
    b_p = tmp_path / "refs.csv"
    write_jsonl(s_p, sentences)
    save_bank(b_p, refs)

    res = run_pipeline(
        cfg=cfg,
        sentences_source=s_p,
        bank_path=b_p,
        out_dir=tmp_path / "pipe_out",
        dry_run=True,
    )
    assert res["dry_run"] is True
    assert res["pairs"] == len(sentences)
