"""Synthesis stage: sentences x reference voices with retries, checks, and attempt logging."""
from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Sequence

from ..audio.checks import speaking_rate_ratio, trim_tails
from ..audio.convert import write_wav16
from ..io.manifest import build_record, read_jsonl, write_jsonl
from ..quality.keep_rule import decide
from ..text.match import check_clip
from ..text.tts_prep import prepare_for_tts
from ..voices.assignment import assign_voices
from ..voices.reference import Reference


def stable_seed(*parts) -> int:
    """Generate a deterministic 31-bit seed integer from string/int tokens."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) % (2**31)


def run_synthesis(
    cfg,
    sentences: Sequence[dict],
    refs: Sequence[Reference],
    synth,
    asr,
    out_dir: str | Path,
    per_sentence: int = 1,
    balance_by: str = "speaker",
    limit: int | None = None,
    progress=print,
) -> dict:
    """Execute synthesis, signal trimming, rate check, ASR validation, and keep decisions.

    Outputs in out_dir:
    - audio/*.wav: kept clips
    - synth_manifest.jsonl: single-sentence manifest records
    - attempts.jsonl: diagnostic log of every generation attempt
    - failed.jsonl: sentences that failed all retry attempts
    - rejected/: waveforms of rejected attempts (if cfg.save_rejected is True)
    """
    out = Path(out_dir)
    audio_dir = out / "audio"
    rej_dir = out / "rejected"
    manifest_p = out / "synth_manifest.jsonl"
    attempts_p = out / "attempts.jsonl"
    failed_p = out / "failed.jsonl"

    out.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_rejected:
        rej_dir.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already finished records
    done_ids = {r["id"] for r in read_jsonl(manifest_p)}
    accumulated_dur = sum(r.get("duration", 0.0) for r in read_jsonl(manifest_p))

    pairs = assign_voices(sentences, refs, per_sentence=per_sentence, balance_by=balance_by, seed=cfg.seed_base)
    if limit:
        pairs = pairs[:limit]

    stats = {
        "pairs": len(pairs),
        "kept": 0,
        "failed": 0,
        "skipped": 0,
        "attempts": 0,
        "first_try": 0,
        "total_audio_sec": accumulated_dur,
    }

    tts_info = synth.info() if hasattr(synth, "info") else {}
    ref_by_id = {r.id: r for r in refs}

    max_seconds = getattr(cfg, "max_hours", 96.0) * 3600.0

    for n, (s, voice) in enumerate(pairs, 1):
        if accumulated_dur >= max_seconds:
            if progress:
                progress(f"Reached audio limit ({cfg.max_hours} hours). Halting generation.")
            break

        rec_id = f"rec-{s['id']}-{voice.id}"
        if rec_id in done_ids:
            stats["skipped"] += 1
            continue

        kept = False
        target_text = s["text"]
        tts_text = prepare_for_tts(target_text)

        for attempt in range(cfg.max_attempts):
            seed = stable_seed(cfg.seed_base, s["id"], voice.id, attempt)
            t0 = time.time()
            y_raw = synth.synthesize(tts_text, voice.wav, voice.text, seed)
            gen_sec = time.time() - t0
            stats["attempts"] += 1

            raw_dur = len(y_raw) / cfg.sample_rate

            # 1. Low-level tail trimming BEFORE ASR checking (decision 6)
            y = trim_tails(
                y_raw,
                sr=cfg.sample_rate,
                threshold_db=getattr(cfg, "tail_trim_db", -22.0),
                margin_ms=getattr(cfg, "tail_margin_ms", 80),
            )
            dur = len(y) / cfg.sample_rate

            chk = None
            rate_ratio = None

            if dur < 0.3 or dur > cfg.max_clip_sec:
                keep = False
                reason = f"duration {dur:.1f}s outside [0.3, {cfg.max_clip_sec}]s"
            else:
                # 2. Speaking rate check relative to reference voice (if enabled)
                ref_obj = ref_by_id.get(voice.id, voice)
                if getattr(cfg, "check_speaking_rate", False) and getattr(ref_obj, "duration", 0) > 0:
                    rate_ratio = speaking_rate_ratio(target_text, dur, ref_obj.text, ref_obj.duration)

                # 3. Whisper ASR transcription & text checking
                hyp = asr.transcribe(y, cfg.sample_rate)
                chk = check_clip(target_text, s.get("keys", []), hyp, fuzzy=cfg.fuzzy)

                # 4. Calibrated keep rule
                keep, reason = decide(
                    chk,
                    cer_limit=cfg.cer_limit,
                    cer_limit_no_keys=cfg.cer_limit_no_keys,
                    rate_ratio=rate_ratio,
                    min_rate_ratio=getattr(cfg, "min_rate_ratio", 0.5),
                    max_rate_ratio=getattr(cfg, "max_rate_ratio", 1.8),
                )

            # Log attempt
            write_jsonl(
                attempts_p,
                [
                    {
                        "id": rec_id,
                        "sentence_id": s["id"],
                        "voice_id": voice.id,
                        "attempt": attempt,
                        "seed": seed,
                        "kept": keep,
                        "reason": reason,
                        "audio_sec": round(dur, 3),
                        "raw_audio_sec": round(raw_dur, 3),
                        "gen_sec": round(gen_sec, 3),
                        "rate_ratio": round(rate_ratio, 3) if rate_ratio is not None else None,
                        "cer": None if chk is None else round(chk["cer"], 4),
                        "keys_found": None if chk is None else chk["keys_found"],
                        "keys_total": None if chk is None else chk["keys_total"],
                        "hyp": None if chk is None else chk["hyp"],
                    }
                ],
                append=True,
            )

            if keep:
                rel = f"audio/{rec_id}.wav"
                write_wav16(out / rel, y, cfg.sample_rate)
                rec = build_record(
                    rec_id,
                    rel,
                    dur,
                    voice.speaker or voice.id,
                    target_text,
                    s.get("corpus", cfg.corpus_name),
                    source_file=rel,
                    model=f"{synth.name}:{getattr(synth, 'model_name', '')}",
                    voice=voice.id,
                    extra={
                        "seed": seed,
                        "attempt": attempt,
                        "category": s.get("category"),
                        "asr_text": chk["hyp"] if chk else None,
                        "cer": None if chk is None else round(chk["cer"], 4),
                        "rate_ratio": round(rate_ratio, 3) if rate_ratio is not None else None,
                        "filter_reason": reason,
                        "tts": tts_info,
                        "ref_text_source": voice.text_source,
                    },
                )
                write_jsonl(manifest_p, [rec], append=True)
                done_ids.add(rec_id)
                kept = True
                stats["kept"] += 1
                stats["first_try"] += attempt == 0
                accumulated_dur += dur
                stats["total_audio_sec"] = accumulated_dur
                break

            if cfg.save_rejected:
                write_wav16(rej_dir / f"{rec_id}_a{attempt}.wav", y, cfg.sample_rate)

        if not kept:
            write_jsonl(
                failed_p,
                [{"id": rec_id, "sentence_id": s["id"], "voice_id": voice.id, "text": target_text}],
                append=True,
            )
            stats["failed"] += 1

        if progress and n % 10 == 0:
            progress(f"{n}/{len(pairs)} pairs | kept {stats['kept']} | failed {stats['failed']}")

    done_n = stats["kept"] + stats["failed"]
    stats["first_try_rate"] = round(stats["first_try"] / done_n, 3) if done_n else None
    stats["attempts_per_kept"] = round(stats["attempts"] / stats["kept"], 3) if stats["kept"] else None
    stats["total_hours"] = round(accumulated_dur / 3600.0, 4)
    return stats
