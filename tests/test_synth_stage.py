from conftest import FakeASR
from meeseks.config import Config
from meeseks.io.manifest import read_jsonl, validate_manifest
from meeseks.stages.synth import run_synthesis
from meeseks.voices.assignment import assign_voices


def test_assignment_is_deterministic_balanced_and_unique(sentences, refs):
    a = assign_voices(sentences * 3, refs, per_sentence=2, seed=1)
    b = assign_voices(sentences * 3, refs, per_sentence=2, seed=1)
    assert [(s["id"], v.id) for s, v in a] == [(s["id"], v.id) for s, v in b]
    for i in range(0, len(a), 2):
        assert a[i][1].id != a[i + 1][1].id  # two different voices per sentence


def test_retry_keeps_a_good_clip_and_manifest_is_valid(tmp_path, synth, refs, sentences):
    cfg = Config(max_attempts=3)
    asr = FakeASR(synth, garble_first=[sentences[0]["text"]])  # S1 fails once, then passes
    stats = run_synthesis(cfg, sentences, refs, synth, asr, tmp_path, progress=None)
    assert stats["kept"] == 4 and stats["failed"] == 0
    assert stats["attempts"] == 5  # S1 needed a second attempt
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    s1 = [a for a in attempts if a["sentence_id"] == "S1"]
    assert [a["kept"] for a in s1] == [False, True] and s1[0]["seed"] != s1[1]["seed"]
    assert len(list((tmp_path / "rejected").glob("*.wav"))) == 1  # rejected audio is archived outside dataset
    res = validate_manifest(tmp_path / "synth_manifest.jsonl", tmp_path)
    assert res["issues"] == [] and res["records"] == 4
    rec = read_jsonl(tmp_path / "synth_manifest.jsonl")[0]
    assert rec["source"]["synthetic"] is True and rec["pipeline"]["seed"] >= 0


def test_sentence_that_never_passes_is_recorded_as_failed_and_left_out(tmp_path, synth, refs, sentences):
    cfg = Config(max_attempts=2)
    asr = FakeASR(synth, always_garble=[sentences[1]["text"]])
    stats = run_synthesis(cfg, sentences, refs, synth, asr, tmp_path, progress=None)
    assert stats["kept"] == 3 and stats["failed"] == 1
    assert read_jsonl(tmp_path / "failed.jsonl")[0]["sentence_id"] == "S2"
    assert all(r["id"] != "rec-S2-" for r in read_jsonl(tmp_path / "synth_manifest.jsonl"))


def test_resume_skips_finished_pairs(tmp_path, synth, refs, sentences):
    cfg = Config()
    run_synthesis(cfg, sentences[:2], refs, synth, FakeASR(synth), tmp_path, progress=None)
    n_calls = len(synth.calls)
    stats = run_synthesis(cfg, sentences, refs, synth, FakeASR(synth), tmp_path, progress=None)
    assert stats["skipped"] == 2 and stats["kept"] == 2
    assert len(synth.calls) == n_calls + 2
    assert len(read_jsonl(tmp_path / "synth_manifest.jsonl")) == 4
