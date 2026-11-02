import numpy as np
import pytest
import soundfile as sf

from meeseks.cli import main
from meeseks.io.manifest import write_jsonl
from meeseks.voices.reference import save_bank


def test_cli_doctor(capsys):
    rc = main(["doctor"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Doctor: Environment Check" in captured.out


def test_cli_check_sentences(tmp_path, capsys):
    sent_p = tmp_path / "sentences.jsonl"
    sent_p.write_text('{"id": "s1", "text": "यह सही वाक्य है।"}\n', encoding="utf-8")
    rc = main(["check-sentences", "--sentences", str(sent_p)])
    assert rc == 0

    bad_p = tmp_path / "bad.jsonl"
    bad_p.write_text('{"id": "b1", "text": "अवैध वाक्य 123"}\n', encoding="utf-8")
    rc_bad = main(["check-sentences", "--sentences", str(bad_p)])
    assert rc_bad == 1


def test_cli_synth_dry_run(tmp_path, capsys, refs, sentences):
    sent_p = tmp_path / "sentences.jsonl"
    write_jsonl(sent_p, sentences)
    bank_p = tmp_path / "refs.csv"
    save_bank(bank_p, refs)

    rc = main(["synth", "--sentences", str(sent_p), "--bank", str(bank_p), "--out-dir", str(tmp_path / "synth_out"), "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "[DRY-RUN]" in captured.out


def test_cli_validate(tmp_path):
    wav_p = tmp_path / "a.wav"
    sf.write(str(wav_p), np.zeros(24000 * 2, dtype=np.float32), 24000, subtype="PCM_16")

    manifest_p = tmp_path / "manifest.jsonl"
    rec = {
        "id": "rec-1",
        "audio": "a.wav",
        "duration": 2.0,
        "speaker_id": "spk01",
        "source": {"corpus": "test", "source_file": "a.wav", "start": 0.0, "end": 2.0, "synthetic": True, "model": "m", "voice": "v"},
        "sentences": [{"hi_text": "यह एक वाक्य है।"}],
        "hi_words": [],
        "translation_method": "",
    }
    write_jsonl(manifest_p, [rec])

    rc = main(["validate", "--manifest", str(manifest_p), "--audio-root", str(tmp_path)])
    assert rc == 0


def test_cli_qa_sample_and_tally(tmp_path):
    manifest_p = tmp_path / "manifest.jsonl"
    write_jsonl(manifest_p, [
        {"id": "r1", "audio": "a.wav", "duration": 2.0, "speaker_id": "spk01", "sentences": [{"hi_text": "नमस्ते।"}]}
    ])
    sheet_p = tmp_path / "sheet.csv"
    rc_sample = main(["qa-sample", "--manifest", str(manifest_p), "--out", str(sheet_p), "--sample-size", "1"])
    assert rc_sample == 0
    assert sheet_p.exists()

    sheet_p.write_text("id,audio,duration,speaker_id,hi_text,auditor_status,auditor_notes\nr1,a.wav,2.0,spk01,नमस्ते।,PASS,ok\n", encoding="utf-8")
    rc_tally = main(["qa-tally", "--audited", str(sheet_p)])
    assert rc_tally == 0
