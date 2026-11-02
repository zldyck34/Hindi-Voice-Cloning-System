"""Audit reference voice bank with Whisper to flag potential transcript errors."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from meeseks.asr.whisper import WhisperASR
from meeseks.audio.convert import read_audio
from meeseks.text.match import wer_cer
from meeseks.voices.reference import load_bank


def main():
    p = argparse.ArgumentParser(description="Audit reference voice bank with Whisper")
    p.add_argument("--bank", required=True, help="Path to refs.csv")
    p.add_argument("--cer-threshold", type=float, default=0.30, help="CER threshold above which to flag")
    p.add_argument("--out", default="bank_audit_report.csv", help="Output report CSV")
    args = p.parse_args()

    refs = load_bank(args.bank)
    asr = WhisperASR()

    flagged = 0
    results = []

    for i, r in enumerate(refs, 1):
        if not Path(r.wav).exists():
            print(f"[{i}/{len(refs)}] Audio missing: {r.wav}")
            continue

        y, sr = read_audio(r.wav)
        hyp = asr.transcribe(y, sr)
        wer, cer = wer_cer(r.text, hyp)

        is_flagged = cer > args.cer_threshold
        if is_flagged:
            flagged += 1

        results.append({
            "id": r.id,
            "speaker": r.speaker,
            "file": r.wav,
            "text": r.text,
            "hyp": hyp,
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "flagged": is_flagged,
        })
        print(f"[{i}/{len(refs)}] {r.id}: CER={cer:.2f} {'[FLAGGED]' if is_flagged else '[OK]'}")

    out_p = Path(args.out)
    with open(out_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "speaker", "file", "text", "hyp", "cer", "wer", "flagged"])
        writer.writeheader()
        writer.writerows(results)

    print(f"Audit completed: {flagged} / {len(results)} references flagged (CER > {args.cer_threshold}). Report written to {out_p}")


if __name__ == "__main__":
    main()
