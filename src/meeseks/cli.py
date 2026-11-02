"""Unified command-line interface for Mr. Meeseks pipeline."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .config import Config


def _cfg(args) -> Config:
    return Config.load(
        getattr(args, "config", None),
        max_attempts=getattr(args, "max_attempts", None),
        cer_limit=getattr(args, "cer_limit", None),
        device=getattr(args, "device", None),
    )


def cmd_doctor(args):
    print("=" * 50)
    print(" Mr. Meeseks Doctor: Environment Check")
    print("=" * 50)
    print("Python:", sys.version.split()[0])
    for tool in ("ffmpeg", "ffprobe"):
        print(f"{tool}:", "FOUND" if shutil.which(tool) else "MISSING (install ffmpeg)")

    modules = ("numpy", "scipy", "soundfile", "jiwer", "rapidfuzz", "pydantic", "yaml", "datasets", "torch", "transformers", "omnivoice")
    for mod in modules:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            print(f"{mod}: {ver}")
        except Exception as e:
            print(f"{mod}: NOT INSTALLED ({type(e).__name__})")

    try:
        import torch

        cuda = torch.cuda.is_available()
        print("CUDA available:", cuda)
        if cuda:
            print("GPU Device:", torch.cuda.get_device_name(0))
            print("Compute Capability:", torch.cuda.get_device_capability(0))
    except Exception:
        pass
    print("=" * 50)
    return 0


def cmd_check_sentences(args):
    from .schema import read_sentences
    from .text import text_issues

    items = read_sentences(args.sentences)
    bad = 0
    for it in items:
        issues = text_issues(it["text"])
        if issues:
            bad += 1
            print(f"[{it['id']}] {it['text']}")
            for iss in issues:
                print(f"    - {iss}")
    print(f"Checked {len(items)} sentences: {bad} problem(s) found.")
    return 1 if bad else 0


def cmd_build_bank(args):
    from .voices import build_lahaja_bank

    build_lahaja_bank(
        out_dir=args.out_dir,
        bank_csv=args.bank,
        target_speakers=args.speakers,
        clips_per_speaker=args.clips_per_speaker,
        dry_run=args.dry_run,
        progress=print,
    )
    return 0


def cmd_prep_ref(args):
    from .voices import append_to_bank, prepare_reference

    asr_m = None
    if args.auto_transcribe:
        from .asr import WhisperASR
        asr_m = WhisperASR()

    ref = prepare_reference(
        src_audio=args.audio,
        out_wav=args.out,
        text=args.text or "",
        consent=args.consent,
        source=args.source or "own_recording",
        speaker=args.speaker or "",
        gender=args.gender or "",
        language=args.lang or "hi",
        asr_model=asr_m,
        trim=not args.no_trim,
        loudnorm=not args.no_loudnorm,
        pad_end=args.pad_end,
    )
    print(f"Reference prepared: {ref.id} ({ref.duration:.2f}s) -> {ref.wav}")
    if args.bank:
        append_to_bank(args.bank, ref)
        print(f"Appended to {args.bank}")
    return 0


def cmd_prep_refs(args):
    from .voices import prepare_references_from_table

    asr_m = None
    if args.auto_transcribe:
        from .asr import WhisperASR
        asr_m = WhisperASR()

    bank_csv = args.bank or Path(args.out_dir) / "refs.csv"
    refs = prepare_references_from_table(
        manifest_csv=args.manifest,
        out_dir=args.out_dir,
        bank_csv=bank_csv,
        asr_model=asr_m,
        trim=not args.no_trim,
        loudnorm=not args.no_loudnorm,
    )
    print(f"Processed {len(refs)} reference recordings into {bank_csv}")
    return 0


def cmd_clone(args):
    from .audio import probe_duration, write_wav16
    from .text import check_clip
    from .tts import OmniVoiceSynth
    from .voices import load_bank

    cfg = _cfg(args)
    synth = OmniVoiceSynth(model_id=cfg.tts_model, device=cfg.device)

    ref_wav = args.ref_wav
    ref_text = args.ref_text

    if args.bank and args.ref_id:
        bank = load_bank(args.bank)
        match = [r for r in bank if r.id == args.ref_id]
        if not match:
            raise SystemExit(f"Ref id {args.ref_id} not found in {args.bank}")
        ref_wav = match[0].wav
        ref_text = match[0].text

    if not ref_wav or not ref_text:
        raise SystemExit("Must provide (--ref-wav and --ref-text) OR (--bank and --ref-id)")

    texts = list(args.text or [])
    if args.text_file:
        from .schema import read_sentences
        sents = read_sentences(args.text_file)
        texts.extend(s.get("text", s.get("hi_text", "")) for s in sents)

    if not texts:
        raise SystemExit("No texts to clone (use --text or --text-file)")

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    asr_m = None
    if args.check:
        from .asr import WhisperASR
        asr_m = WhisperASR(model_id=cfg.asr_model, device=cfg.asr_device or cfg.device)

    for idx, t in enumerate(texts):
        seed = idx
        y = synth.synthesize(t, ref_wav=ref_wav, ref_text=ref_text, seed=seed)
        dst = out_p / f"clone_{idx:03d}.wav"
        write_wav16(dst, y, cfg.sample_rate)
        dur = probe_duration(dst)
        print(f"Generated: {dst} ({dur:.2f}s)")
        if asr_m:
            hyp = asr_m.transcribe(y, cfg.sample_rate)
            res = check_clip(t, None, hyp, fuzzy=cfg.fuzzy)
            print(f" Whisper ASR: {hyp} (CER: {res['cer']:.3f})")

    return 0


def cmd_synth(args):
    from .asr import WhisperASR
    from .pipeline import run_synthesis
    from .schema import read_sentences, validate_manifest
    from .tts import OmniVoiceSynth
    from .voices import load_bank

    cfg = _cfg(args)
    sents = read_sentences(args.sentences)
    bank = load_bank(args.bank)

    if args.dry_run:
        from .voices import assign_voices
        pairs = assign_voices(sents, bank, per_sentence=args.per_sentence, balance_by=args.balance_by)
        print(f"[DRY-RUN] Would synthesize {len(pairs)} pairs (showing first 15):")
        for s, v in pairs[: args.limit or 15]:
            print(f"  {s['id']:>8} -> {v.id:<10} ({v.speaker}) {s['text'][:40]}")
        return 0

    synth = OmniVoiceSynth(model_id=cfg.tts_model, device=cfg.device)
    asr = WhisperASR(model_id=cfg.asr_model, language=cfg.asr_language, device=cfg.asr_device or cfg.device)

    stats = run_synthesis(
        cfg=cfg,
        sentences=sents,
        refs=bank,
        synth=synth,
        asr=asr,
        out_dir=args.out_dir,
        per_sentence=args.per_sentence,
        balance_by=args.balance_by,
        limit=args.limit,
        progress=print,
    )
    print("Synthesis Stage Completed:", stats)
    return 0


def cmd_compose(args):
    from .audio import compose_speaker_clips
    from .schema import read_jsonl, validate_manifest, write_jsonl

    cfg = _cfg(args)
    records = read_jsonl(args.manifest)
    root = args.audio_root or str(Path(args.manifest).parent)

    comp_records, stats = compose_speaker_clips(
        records=records,
        audio_root=root,
        out_dir=args.out_dir,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        silence_ms=args.silence_ms,
        sr=cfg.sample_rate,
    )
    out_manifest = Path(args.out_dir) / "manifest.jsonl"
    write_jsonl(out_manifest, comp_records)
    print(f"Composed {stats['composed_clips']} clips ({stats['total_composed_hours']:.2f} hours) -> {out_manifest}")

    val = validate_manifest(out_manifest, audio_root=args.out_dir, stage="synth")
    print(f"Validation: {len(val['issues'])} issues found.")
    return 0


def cmd_run(args):
    from .pipeline import run_pipeline

    cfg = _cfg(args)
    if getattr(args, "corpus", None):
        cfg.corpus_name = args.corpus

    sentences_path = args.sentences or "data/sentences.example.jsonl"
    bank_path = args.bank or "data/refs/refs.csv"
    out_dir = args.out_dir or "outputs"

    run_pipeline(
        cfg=cfg,
        sentences_source=sentences_path,
        bank_path=bank_path,
        out_dir=out_dir,
        per_sentence=args.per_sentence,
        balance_by=args.balance_by,
        limit=args.limit,
        compose=not args.no_compose,
        dry_run=args.dry_run,
        progress=print,
    )
    return 0


def cmd_validate(args):
    from .schema import validate_manifest

    p = Path(args.manifest)
    if not p.exists():
        raise SystemExit(f"Manifest not found: {args.manifest}")
    root = args.audio_root or str(p.parent)
    res = validate_manifest(args.manifest, root, stage=args.stage)
    print(f"Validated {res['records']} records, {res['hours']} hours.")
    for i in res["issues"][:50]:
        print(" -", i)
    if len(res["issues"]) > 50:
        print(f" ...and {len(res['issues']) - 50} more")
    print(f"{len(res['issues'])} issue(s) detected.")
    return 1 if res["issues"] else 0


def cmd_qa_sample(args):
    from .quality import sample_for_listening

    sheet = sample_for_listening(
        manifest_path=args.manifest,
        sample_size=args.sample_size,
        seed=args.seed or 0,
        out_csv=args.out,
    )
    print(f"Sampled {len(sheet)} clips for listening audit. Sheet written to: {args.out}")
    return 0


def cmd_qa_tally(args):
    from .quality import tally_audit

    res = tally_audit(args.audited, confidence=args.confidence)
    print("=" * 50)
    print(" Quality Assurance Audit Tally")
    print("=" * 50)
    print(f"Total Reviewed:            {res['total_reviewed']}")
    print(f"Passed:                    {res['passed']}")
    print(f"Failed:                    {res['failed']}")
    print(f"Unreviewed:                {res['unreviewed']}")
    print(f"Observed Defect Rate:      {res['observed_failure_rate'] * 100:.2f}%")
    print(f"Statistical Upper Bound:   {res['upper_bound_failure_rate'] * 100:.2f}% (at {int(res['confidence'] * 100)}% confidence)")
    print("=" * 50)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="meeseks", description="Mr. Meeseks Hindi voice-cloning data pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--config", help="Path to config YAML or JSON")
        sp.add_argument("--device", help="Computation device (e.g. cuda:0 or cpu)")

    # doctor
    sp = sub.add_parser("doctor", help="Check python environment, tools, and cuda")
    sp.set_defaults(fn=cmd_doctor)

    # check-sentences
    sp = sub.add_parser("check-sentences", help="Verify input sentences pass PS text rules")
    sp.add_argument("--sentences", required=True, help="Path to sentences file")
    sp.set_defaults(fn=cmd_check_sentences)

    # build-bank
    sp = sub.add_parser("build-bank", help="Extract large diverse reference bank from Lahaja")
    add_common(sp)
    sp.add_argument("--speakers", type=int, default=100, help="Target number of distinct speakers")
    sp.add_argument("--clips-per-speaker", type=int, default=2, help="Clips per speaker")
    sp.add_argument("--out-dir", default="data/refs", help="Directory where WAVs are stored")
    sp.add_argument("--bank", default="data/refs/refs.csv", help="Output bank CSV path")
    sp.add_argument("--dry-run", action="store_true", help="Print demographic selection without writing files")
    sp.set_defaults(fn=cmd_build_bank)

    # prep-ref
    sp = sub.add_parser("prep-ref", help="Prepare a single reference recording")
    add_common(sp)
    sp.add_argument("--audio", required=True, help="Input recording path")
    sp.add_argument("--out", required=True, help="Output 24 kHz WAV path")
    sp.add_argument("--text", help="Exact transcript of the audio")
    sp.add_argument("--consent", required=True, help="Explicit consent text/identifier")
    sp.add_argument("--source", default="own_recording", help="Source provenance")
    sp.add_argument("--speaker", help="Speaker name or ID")
    sp.add_argument("--gender", help="Speaker gender (Female / Male)")
    sp.add_argument("--lang", default="hi", help="Language code")
    sp.add_argument("--bank", help="Optional CSV to append this reference to")
    sp.add_argument("--auto-transcribe", action="store_true", help="Transcribe audio with Whisper")
    sp.add_argument("--no-trim", action="store_true")
    sp.add_argument("--no-loudnorm", action="store_true")
    sp.add_argument("--pad-end", type=float, default=0.0)
    sp.set_defaults(fn=cmd_prep_ref)

    # prep-refs
    sp = sub.add_parser("prep-refs", help="Batch prepare reference recordings from CSV table")
    add_common(sp)
    sp.add_argument("--manifest", required=True, help="Input CSV table")
    sp.add_argument("--out-dir", default="data/refs", help="Output directory for 24 kHz WAVs")
    sp.add_argument("--bank", help="Path to refs.csv bank")
    sp.add_argument("--auto-transcribe", action="store_true")
    sp.add_argument("--no-trim", action="store_true")
    sp.add_argument("--no-loudnorm", action="store_true")
    sp.add_argument("--pad-end", type=float, default=0.0)
    sp.set_defaults(fn=cmd_prep_refs)

    # clone
    sp = sub.add_parser("clone", help="Quick listening clone test")
    add_common(sp)
    sp.add_argument("--bank", help="Path to refs.csv bank")
    sp.add_argument("--ref-id", help="Reference id in bank")
    sp.add_argument("--ref-wav", help="Direct path to reference WAV")
    sp.add_argument("--ref-text", help="Exact text of reference WAV")
    sp.add_argument("--text", action="append", help="Sentence text to synthesize")
    sp.add_argument("--text-file", help="File of sentences to synthesize")
    sp.add_argument("--out-dir", default="runs/clone_test", help="Output directory")
    sp.add_argument("--check", action="store_true", help="Transcribe generated audio with Whisper")
    sp.set_defaults(fn=cmd_clone)

    # synth
    sp = sub.add_parser("synth", help="Synthesize and check single-sentence audio clips")
    add_common(sp)
    sp.add_argument("--sentences", required=True, help="Input sentences file")
    sp.add_argument("--bank", required=True, help="Reference voice bank CSV")
    sp.add_argument("--out-dir", required=True, help="Output directory")
    sp.add_argument("--per-sentence", type=int, default=1, help="Voices per sentence")
    sp.add_argument("--balance-by", default="speaker", help="Grouping attribute ('speaker', 'native_language')")
    sp.add_argument("--limit", type=int, help="Limit number of pairs")
    sp.add_argument("--max-attempts", type=int, help="Maximum retry attempts")
    sp.add_argument("--cer-limit", type=float, help="CER threshold limit")
    sp.add_argument("--dry-run", action="store_true", help="Preview assignment without generating audio")
    sp.set_defaults(fn=cmd_synth)

    # compose
    sp = sub.add_parser("compose", help="Join single-sentence clips into 10-55s clips with 350 ms silence")
    add_common(sp)
    sp.add_argument("--manifest", required=True, help="Path to synth_manifest.jsonl")
    sp.add_argument("--audio-root", help="Root directory for audio clips")
    sp.add_argument("--out-dir", default="dataset", help="Output dataset directory")
    sp.add_argument("--min-sec", type=float, default=10.0)
    sp.add_argument("--max-sec", type=float, default=55.0)
    sp.add_argument("--silence-ms", type=int, default=350)
    sp.set_defaults(fn=cmd_compose)

    # run
    sp = sub.add_parser("run", help="Execute complete end-to-end data pipeline")
    add_common(sp)
    sp.add_argument("--sentences", help="Input sentences file (default: data/sentences.example.jsonl)")
    sp.add_argument("--bank", help="Reference voice bank CSV (default: data/refs/refs.csv)")
    sp.add_argument("--out-dir", help="Output directory (default: outputs)")
    sp.add_argument("--per-sentence", type=int, default=1, help="Voices per sentence")
    sp.add_argument("--balance-by", default="speaker", help="Balancing grouping ('speaker', 'state')")
    sp.add_argument("--limit", type=int, help="Limit pairs")
    sp.add_argument("--no-compose", action="store_true", help="Skip session composition")
    sp.add_argument("--corpus", help="Corpus identifier")
    sp.add_argument("--dry-run", action="store_true", help="Dry run assignment only")
    sp.set_defaults(fn=cmd_run)

    # validate
    sp = sub.add_parser("validate", help="Validate manifest against PS Section 5.2 rules")
    sp.add_argument("--manifest", required=True, help="Path to manifest.jsonl")
    sp.add_argument("--audio-root", help="Audio root directory")
    sp.add_argument("--stage", choices=["synth", "final"], default="synth")
    sp.set_defaults(fn=cmd_validate)

    # qa-sample
    sp = sub.add_parser("qa-sample", help="Sample clips for human auditory review")
    sp.add_argument("--manifest", required=True, help="Path to dataset manifest.jsonl")
    sp.add_argument("--sample-size", type=int, default=60, help="Number of clips to audit")
    sp.add_argument("--out", default="qa_sheet.csv", help="Output audit CSV sheet")
    sp.add_argument("--seed", type=int, default=0, help="Sampling seed")
    sp.set_defaults(fn=cmd_qa_sample)

    # qa-tally
    sp = sub.add_parser("qa-tally", help="Calculate observed defect rate and statistical confidence bound")
    sp.add_argument("--audited", required=True, help="Path to audited CSV sheet")
    sp.add_argument("--confidence", type=float, default=0.95, help="Statistical confidence level")
    sp.set_defaults(fn=cmd_qa_tally)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
