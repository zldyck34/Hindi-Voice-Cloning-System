"""Command line interface for Mr. Meeseks pipeline."""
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
        seed_base=getattr(args, "seed", None),
        max_hours=getattr(args, "max_hours", None),
    )


def cmd_doctor(args):
    print("=" * 50)
    print(" Mr. Meeseks Doctor: Environment Check")
    print("=" * 50)
    print("Python:", sys.version.split()[0])
    for tool in ("ffmpeg", "ffprobe"):
        print(f"{tool}:", "FOUND" if shutil.which(tool) else "MISSING (install ffmpeg)")

    modules = ("numpy", "scipy", "soundfile", "jiwer", "rapidfuzz", "datasets", "torch", "transformers", "omnivoice")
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
    from .io.inputs import read_sentences
    from .text.rules import text_issues

    items = read_sentences(args.sentences)
    bad = 0
    for it in items:
        issues = text_issues(it.get("text", ""))
        for msg in issues:
            bad += 1
            print(f"{it.get('id', '?')}: {msg}")

    print(f"Checked {len(items)} sentences: {bad} problem(s) found.")
    return 1 if bad else 0


def cmd_build_bank(args):
    from .voices.bank_builder import build_lahaja_bank

    out_dir = Path(args.out_dir)
    bank_csv = Path(args.bank or (out_dir / "refs.csv"))
    build_lahaja_bank(
        out_dir=out_dir,
        bank_csv=bank_csv,
        num_speakers=args.speakers,
        clips_per_speaker=args.clips_per_speaker,
        split=args.split,
        dry_run=args.dry_run,
        progress=print,
    )
    return 0


def cmd_prep_ref(args):
    from .voices.prepare import prepare_reference
    from .voices.reference import append_to_bank

    cfg = _cfg(args)
    asr = None
    if not (args.text and args.text.strip()):
        if not args.auto_transcribe:
            raise SystemExit("Provide exact transcript with --text, or pass --auto-transcribe.")
        from .asr.whisper import WhisperASR
        asr = WhisperASR(cfg.asr_model, cfg.asr_language, cfg.asr_device or cfg.device)

    meta = {
        "speaker": args.speaker or args.id,
        "language": args.language,
        "gender": args.gender,
        "native_language": args.native_language,
        "state": args.state,
        "district": args.district,
        "source": args.source,
        "consent": args.consent,
    }

    ref = prepare_reference(
        audio_path=args.audio,
        out_dir=args.out_dir,
        ref_id=args.id,
        text=args.text,
        cfg=cfg,
        asr=asr,
        trim=not args.no_trim,
        loudnorm=not args.no_loudnorm,
        pad_end=args.pad_end,
        **meta,
    )
    bank_path = args.bank or str(Path(args.out_dir) / "refs.csv")
    append_to_bank(bank_path, ref)

    print(f"Reference voice '{ref.id}' saved: {ref.wav} ({ref.duration:.1f}s)")
    print(f"Transcript ({ref.text_source}): {ref.text}")
    if ref.notes:
        print("Notes:", ref.notes)
    print(f"Bank updated at: {bank_path}")
    return 0


def cmd_prep_refs(args):
    from .voices.prepare import prepare_references_from_table

    cfg = _cfg(args)
    asr = None
    if args.auto_transcribe:
        from .asr.whisper import WhisperASR
        asr = WhisperASR(cfg.asr_model, cfg.asr_language, cfg.asr_device or cfg.device)

    bank_path = args.bank or str(Path(args.out_dir) / "refs.csv")
    refs = prepare_references_from_table(
        table_path=args.table,
        audio_dir=args.audio_dir,
        out_dir=args.out_dir,
        bank_path=bank_path,
        cfg=cfg,
        asr=asr,
        trim=not args.no_trim,
        loudnorm=not args.no_loudnorm,
        pad_end=args.pad_end,
    )
    print(f"Prepared {len(refs)} reference voices in bank {bank_path}.")
    return 0


def cmd_clone(args):
    from .audio.convert import write_wav16
    from .tts.omnivoice import OmniVoiceSynth
    from .voices.reference import load_bank

    cfg = _cfg(args)
    if args.ref_wav:
        if not args.ref_text:
            raise SystemExit("--ref-wav requires --ref-text (exact words spoken).")
        wav, text = args.ref_wav, args.ref_text
    else:
        bank = {r.id: r for r in load_bank(args.bank)}
        if args.ref_id not in bank:
            raise SystemExit(f"Reference id '{args.ref_id}' not in bank. Available: {sorted(bank.keys())[:10]}")
        wav, text = bank[args.ref_id].wav, bank[args.ref_id].text

    texts = list(args.text or [])
    if args.text_file:
        texts += [t.strip() for t in Path(args.text_file).read_text(encoding="utf-8").splitlines() if t.strip()]
    if not texts:
        raise SystemExit("Pass sentences via --text (repeatable) or --text-file.")

    synth = OmniVoiceSynth(cfg.tts_model, cfg.device)
    asr = None
    if args.check:
        from .asr.whisper import WhisperASR
        from .text.match import wer_cer

        asr = WhisperASR(cfg.asr_model, cfg.asr_language, cfg.asr_device or cfg.device)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for i, t in enumerate(texts, 1):
        y = synth.synthesize(t, wav, text, args.seed or 0)
        p = out / f"clone_{i:02d}.wav"
        write_wav16(p, y, cfg.sample_rate)
        dur = len(y) / cfg.sample_rate
        line = f"{p} ({dur:.1f}s) | {t}"
        if asr:
            hyp = asr.transcribe(y, cfg.sample_rate)
            _, cer = wer_cer(t, hyp)
            line += f"\n  ASR heard: {hyp}\n  CER: {cer:.2f}"
        print(line)
    return 0


def cmd_synth(args):
    from .asr.whisper import WhisperASR
    from .io.inputs import read_sentences
    from .stages.synth import run_synthesis
    from .tts.omnivoice import OmniVoiceSynth
    from .voices.assignment import assign_voices
    from .voices.reference import load_bank

    cfg = _cfg(args)
    sentences = read_sentences(args.sentences)
    refs = load_bank(args.bank)

    if args.dry_run:
        pairs = assign_voices(sentences, refs, args.per_sentence, args.balance_by, cfg.seed_base)
        print(f"[DRY-RUN] Would synthesize {len(pairs)} pairs (showing first 15):")
        for s, v in pairs[: args.limit or 15]:
            print(f"  {s['id']:>8} -> {v.id:<10} ({v.speaker}) [{v.gender}/{v.native_language}] {s['text'][:40]}")
        return 0

    synth = OmniVoiceSynth(cfg.tts_model, cfg.device)
    asr = WhisperASR(cfg.asr_model, cfg.asr_language, cfg.asr_device or cfg.device)

    stats = run_synthesis(
        cfg=cfg,
        sentences=sentences,
        refs=refs,
        synth=synth,
        asr=asr,
        out_dir=args.out_dir,
        per_sentence=args.per_sentence,
        balance_by=args.balance_by,
        limit=args.limit,
        progress=print,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_compose(args):
    from .audio.compose import compose_speaker_clips
    from .io.manifest import read_jsonl, validate_manifest, write_jsonl

    cfg = _cfg(args)
    records = read_jsonl(args.manifest)
    if not records:
        raise SystemExit(f"No records found in {args.manifest}")

    root = args.audio_root or str(Path(args.manifest).parent)
    comp_records, stats = compose_speaker_clips(
        records=records,
        audio_root=root,
        out_dir=args.out_dir,
        min_sec=args.min_sec or cfg.compose_min_sec,
        max_sec=args.max_sec or cfg.compose_max_sec,
        silence_ms=args.silence_ms or cfg.compose_silence_ms,
        sr=cfg.sample_rate,
    )

    out_manifest = Path(args.out_dir) / "manifest.jsonl"
    write_jsonl(out_manifest, comp_records)
    print(f"Composed {len(records)} single-sentence clips into {len(comp_records)} multi-sentence clips.")
    print(f"Total audio: {stats['total_hours']} hours (average duration {stats['avg_duration_sec']}s).")
    print(f"Manifest written to: {out_manifest}")

    val = validate_manifest(out_manifest, audio_root=args.out_dir, stage="synth")
    print(f"Validation: {len(val['issues'])} issues found.")
    return 0


def cmd_run(args):
    from .pipeline import run_pipeline

    cfg = _cfg(args)
    if args.corpus:
        cfg.corpus_name = args.corpus

    run_pipeline(
        cfg=cfg,
        sentences_source=args.sentences,
        bank_path=args.bank,
        out_dir=args.out_dir,
        per_sentence=args.per_sentence,
        balance_by=args.balance_by,
        limit=args.limit,
        compose=not args.no_compose,
        dry_run=args.dry_run,
        progress=print,
    )
    return 0


def cmd_validate(args):
    from .io.manifest import validate_manifest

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
    from .quality.qa import sample_for_listening

    sheet = sample_for_listening(
        manifest_path=args.manifest,
        sample_size=args.sample_size,
        seed=args.seed or 0,
        out_csv=args.out,
    )
    print(f"Sampled {len(sheet)} clips for listening audit. Sheet written to: {args.out}")
    return 0


def cmd_qa_tally(args):
    from .quality.qa import tally_audit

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
        sp.add_argument("--config", help="Path to config JSON")
        sp.add_argument("--device", help="Computation device (e.g. cuda:0 or cpu)")
        sp.add_argument("--seed", type=int, help="Deterministic base seed")
        sp.add_argument("--max-hours", type=float, help="Audio volume hour cap")

    # doctor
    sp = sub.add_parser("doctor", help="Verify dependencies, ffmpeg, and GPU availability")
    sp.set_defaults(fn=cmd_doctor)

    # check-sentences
    sp = sub.add_parser("check-sentences", help="Verify sentence text compliance with PS text rules")
    sp.add_argument("--sentences", required=True, help="Path to sentence file (.jsonl, .csv, .txt)")
    sp.set_defaults(fn=cmd_check_sentences)

    # build-bank
    sp = sub.add_parser("build-bank", help="Build 100+ speaker reference bank from Lahaja dataset")
    sp.add_argument("--speakers", type=int, default=100, help="Target number of distinct speakers")
    sp.add_argument("--clips-per-speaker", type=int, default=2, help="Clips per speaker")
    sp.add_argument("--split", default="test", help="Lahaja dataset split")
    sp.add_argument("--out-dir", default="data/refs", help="Directory where WAVs will be written")
    sp.add_argument("--bank", help="Path to output refs.csv bank")
    sp.add_argument("--dry-run", action="store_true", help="Preview selected speakers without downloading audio")
    sp.set_defaults(fn=cmd_build_bank)

    # prep-ref
    sp = sub.add_parser("prep-ref", help="Prepare a single reference voice from an audio recording")
    add_common(sp)
    sp.add_argument("--audio", required=True, help="Input recording (wav, m4a, mp3)")
    sp.add_argument("--id", required=True, help="Unique reference id")
    sp.add_argument("--text", help="Exact transcript")
    sp.add_argument("--auto-transcribe", action="store_true", help="Auto-transcribe using Whisper")
    sp.add_argument("--out-dir", default="data/refs", help="Output directory")
    sp.add_argument("--bank", help="Path to refs.csv bank")
    sp.add_argument("--consent", required=True, help="Consent statement (e.g. 'self')")
    sp.add_argument("--speaker", help="Speaker / person identifier")
    sp.add_argument("--language", default="hi")
    sp.add_argument("--gender", default="")
    sp.add_argument("--native-language", default="")
    sp.add_argument("--state", default="")
    sp.add_argument("--district", default="")
    sp.add_argument("--source", default="own recording")
    sp.add_argument("--no-trim", action="store_true")
    sp.add_argument("--no-loudnorm", action="store_true")
    sp.add_argument("--pad-end", type=float, default=0.0)
    sp.set_defaults(fn=cmd_prep_ref)

    # prep-refs
    sp = sub.add_parser("prep-refs", help="Batch prepare reference voices from a CSV table")
    add_common(sp)
    sp.add_argument("--table", required=True, help="CSV table containing recording file paths and metadata")
    sp.add_argument("--audio-dir", default=".", help="Root directory containing input recordings")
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
    sp.add_argument("--sentences", required=True, help="Input sentences file")
    sp.add_argument("--bank", required=True, help="Reference voice bank CSV")
    sp.add_argument("--out-dir", required=True, help="Output run directory")
    sp.add_argument("--per-sentence", type=int, default=1, help="Voices per sentence")
    sp.add_argument("--balance-by", default="speaker", help="Balance assignment by ('speaker', 'native_language')")
    sp.add_argument("--limit", type=int, help="Limit number of pairs")
    sp.add_argument("--corpus", default="synthetic-llm", help="Manifest source.corpus label")
    sp.add_argument("--no-compose", action="store_true", help="Skip composition into longer clips")
    sp.add_argument("--dry-run", action="store_true", help="Dry run preview")
    sp.set_defaults(fn=cmd_run)

    # validate
    sp = sub.add_parser("validate", help="Validate dataset manifest against Sarvam PS rules")
    sp.add_argument("--manifest", required=True, help="Path to manifest.jsonl")
    sp.add_argument("--audio-root", help="Audio root directory")
    sp.add_argument("--stage", choices=["synth", "final"], default="synth")
    sp.set_defaults(fn=cmd_validate)

    # qa-sample
    sp = sub.add_parser("qa-sample", help="Sample clips for human listening quality assurance")
    sp.add_argument("--manifest", required=True, help="Path to dataset manifest.jsonl")
    sp.add_argument("--sample-size", type=int, default=60, help="Number of clips to audit")
    sp.add_argument("--out", default="qa_audit_sheet.csv", help="Output audit CSV sheet")
    sp.add_argument("--seed", type=int, default=0, help="Sampling seed")
    sp.set_defaults(fn=cmd_qa_sample)

    # qa-tally
    sp = sub.add_parser("qa-tally", help="Tally human listening audit and compute statistical error bound")
    sp.add_argument("--audited", required=True, help="Path to audited CSV sheet")
    sp.add_argument("--confidence", type=float, default=0.95, help="Statistical confidence level")
    sp.set_defaults(fn=cmd_qa_tally)

    args = p.parse_args(argv)
    if args.cmd == "clone" and not (args.ref_wav or (args.bank and args.ref_id)):
        p.error("clone requires either (--ref-wav and --ref-text) or (--bank and --ref-id).")

    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
