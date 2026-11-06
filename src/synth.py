"""Synthesis engine: generates, trims, verifies, filters, and logs clips."""
from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .audio.checks import check_speaking_rate, is_silent_or_invalid_len, trim_silence_and_tails
from .audio.convert import read_audio, write_wav16
from .quality.keep_rule import decide
from .quality.speaker import check_speaker_similarity
from .schema import build_record, read_jsonl, write_jsonl
from .text.match import check_clip
from .text.normalize import chunk_digit_words
from .voices.assign import assign_voices
from .voices.bank import Reference


def stable_seed(*parts: Any) -> int:
    """Deterministic 31-bit integer seed computed via crc32."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) % (2**31)


def parse_shard(shard_str: str | None) -> tuple[int, int] | None:
    """Parse 'i/n' sharding string into (i, n) tuple (1-indexed)."""
    if not shard_str:
        return None
    parts = shard_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard format: '{shard_str}' (expected 'i/n', e.g. '1/4')")
    i, n = int(parts[0]), int(parts[1])
    if i < 1 or i > n:
        raise ValueError(f"Shard index {i} out of bounds for total shards {n}")
    return i, n


def run_synthesis(
    cfg: Any,
    sentences: Sequence[Any],
    refs: Sequence[Reference],
    synth: Any,
    asr: Any,
    out_dir: str | Path,
    per_sentence: int = 1,
    balance_by: str = "speaker",
    limit: int | None = None,
    shard: str | None = None,
    progress: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Execute synthesis loop with retries, ASR verification, and attempt logging.
    
    Resumable: clips already in synth_manifest.jsonl are skipped.
    """
    out = Path(out_dir)
    audio_dir = out / "audio"
    rej_dir = out / "rejected"
    manifest_p = out / "synth_manifest.jsonl"
    attempts_p = out / "attempts.jsonl"
    failed_p = out / "failed.jsonl"

    out.mkdir(parents=True, exist_ok=True)
    if cfg.save_rejected:
        rej_dir.mkdir(parents=True, exist_ok=True)

    done_ids = {r["id"] for r in read_jsonl(manifest_p)}

    pairs = assign_voices(sentences, refs, per_sentence=per_sentence, balance_by=balance_by, seed=cfg.seed_base)

    shard_info = parse_shard(shard)
    if shard_info:
        shard_idx, num_shards = shard_info
        pairs = [p for idx, p in enumerate(pairs) if idx % num_shards == (shard_idx - 1)]

    if limit:
        pairs = pairs[:limit]

    stats: dict[str, Any] = {
        "pairs": len(pairs),
        "kept": 0,
        "failed": 0,
        "skipped": 0,
        "attempts": 0,
        "first_try": 0,
        "rejection_reasons": {},
        "total_audio_sec": 0.0,
    }

    max_hours_sec = cfg.max_hours * 3600.0 * 0.98  # Stop at 98% of max_hours
    existing_records = read_jsonl(manifest_p)
    accumulated_dur = sum(float(r.get("duration", 0.0)) for r in existing_records)

    tts_info = synth.info() if hasattr(synth, "info") else {"name": getattr(synth, "name", "unknown")}

    # Pre-cache reference voice clone prompts if supported (massive GPU time saver)
    if hasattr(synth, "precache_prompts"):
        unique_refs = list({v.id: v for _, v in pairs}.values())
        if progress:
            progress(f"Pre-caching voice clone prompts for {len(unique_refs)} distinct references...")
        synth.precache_prompts(unique_refs)

    # Attempt log buffer to minimize filesystem open/close thrashing
    attempt_buffer: list[dict[str, Any]] = []

    def flush_attempts() -> None:
        if attempt_buffer:
            write_jsonl(attempts_p, attempt_buffer, append=True)
            attempt_buffer.clear()

    for n, (s_item, voice) in enumerate(pairs, 1):
        if accumulated_dur >= max_hours_sec:
            if progress:
                progress(f"Reached 98% of max hours limit ({cfg.max_hours}h). Stopping generation.")
            break

        # Handle sentence object or dict
        s_id = s_item.id if hasattr(s_item, "id") else s_item["id"]
        s_text = s_item.text if hasattr(s_item, "text") else s_item["text"]
        s_keys = s_item.keys if hasattr(s_item, "keys") else s_item.get("keys", [])
        s_category = s_item.category if hasattr(s_item, "category") else s_item.get("category", "plain")
        s_corpus = s_item.corpus if hasattr(s_item, "corpus") else s_item.get("corpus", cfg.corpus_name)

        rec_id = f"rec-{s_id}-{voice.id}"
        if rec_id in done_ids:
            stats["skipped"] += 1
            continue

        # Optional digit chunking for TTS input only
        tts_text = chunk_digit_words(s_text, cfg.digit_chunk) if cfg.digit_chunk > 0 else s_text

        kept = False
        for attempt in range(cfg.max_attempts):
            seed = stable_seed(cfg.seed_base, s_id, voice.id, attempt)
            stats["attempts"] += 1
            t0 = time.time()

            # 1. Synthesize audio with OOM resilience
            synth_err = None
            try:
                y_raw = synth.synthesize(tts_text, voice.file, voice.text, seed=seed)
            except Exception as e:
                synth_err = e
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                time.sleep(0.5)
                y_raw = None

            gen_sec = time.time() - t0

            if y_raw is None or len(y_raw) == 0 or not np.isfinite(y_raw).all():
                silent_or_bad = True
                len_reason = f"synthesis error: {synth_err}" if synth_err else "synthesized audio is empty or non-finite"
                dur = 0.0
                y = np.zeros(0, dtype=np.float32)
            else:
                # 2. Trim low-level tails and lead-ins BEFORE ASR check
                y = trim_silence_and_tails(
                    y_raw,
                    sr=cfg.sample_rate,
                    db_thresh=cfg.trim_speech_db,
                    margin_ms=cfg.trim_margin_ms,
                    max_sec=cfg.max_clip_sec,
                )
                dur = len(y) / cfg.sample_rate
                # 3. Audio sanity and rate checks
                silent_or_bad, len_reason = is_silent_or_invalid_len(y, cfg.sample_rate, min_sec=0.3, max_sec=cfg.max_clip_sec)
            rate_ok = True
            rate_reason = "ok"
            is_fake = getattr(synth, "name", "") == "fake"
            if not silent_or_bad and voice.duration > 0 and not is_fake:
                rate_ok, _, rate_reason = check_speaking_rate(
                    s_text, dur, voice.text, voice.duration, bounds=cfg.rate_ratio_bounds
                )

            chk = None
            if silent_or_bad:
                keep, reason = False, len_reason
            elif not rate_ok:
                keep, reason = False, rate_reason
            else:
                # 4. ASR verification check
                hyp = asr.transcribe(y, cfg.sample_rate)
                chk = check_clip(s_text, s_keys, hyp, fuzzy=cfg.fuzzy)
                # 5. Keep rule decision
                keep, reason = decide(chk, cfg.cer_limit, cfg.cer_limit_no_keys)

                # 6. Optional WavLM speaker similarity check
                if keep and cfg.min_speaker_similarity is not None:
                    ref_y, ref_sr = read_audio(voice.file)
                    spk_ok, spk_sim = check_speaker_similarity(
                        y, ref_y, sr=cfg.sample_rate, threshold=cfg.min_speaker_similarity
                    )
                    if not spk_ok:
                        keep = False
                        reason = f"speaker similarity {spk_sim:.3f} < floor {cfg.min_speaker_similarity}"

            # Buffer attempt log entry
            attempt_buffer.append(
                {
                    "id": rec_id,
                    "sentence_id": s_id,
                    "voice_id": voice.id,
                    "attempt": attempt,
                    "seed": seed,
                    "kept": keep,
                    "reason": reason,
                    "audio_sec": round(dur, 3),
                    "gen_sec": round(gen_sec, 3),
                    "cer": None if chk is None else round(chk["cer"], 4),
                    "keys_found": None if chk is None else chk["keys_found"],
                    "keys_total": None if chk is None else chk["keys_total"],
                    "hyp": None if chk is None else chk["hyp"],
                }
            )
            if len(attempt_buffer) >= 10:
                flush_attempts()

            if keep:
                rel = f"audio/{rec_id}.wav"
                write_wav16(out / rel, y, cfg.sample_rate)
                rec = build_record(
                    rec_id=rec_id,
                    audio_rel=rel,
                    duration=dur,
                    speaker_id=voice.speaker,
                    hi_text=s_text,
                    corpus=s_corpus,
                    source_file=rel,
                    model=f"{synth.name}:{getattr(synth, 'model_name', '')}",
                    voice=voice.id,
                    extra={
                        "seed": seed,
                        "attempt": attempt,
                        "category": s_category,
                        "asr_text": chk["hyp"] if chk else None,
                        "cer": None if chk is None else round(chk["cer"], 4),
                        "filter_reason": reason,
                        "tts": tts_info,
                        "ref_text_source": voice.text_source,
                    },
                )
                write_jsonl(manifest_p, [rec], append=True)
                accumulated_dur += dur
                stats["kept"] += 1
                stats["first_try"] += attempt == 0
                stats["total_audio_sec"] += dur
                flush_attempts()
                kept = True
                break
            else:
                stats["rejection_reasons"][reason] = stats["rejection_reasons"].get(reason, 0) + 1
                if cfg.save_rejected:
                    rej_rel = f"rejected/{rec_id}_a{attempt}.wav"
                    write_wav16(out / rej_rel, y, cfg.sample_rate)

        if not kept:
            flush_attempts()
            write_jsonl(
                failed_p,
                [{"id": rec_id, "sentence_id": s_id, "voice_id": voice.id, "text": s_text}],
                append=True,
            )
            stats["failed"] += 1

        if progress and n % 5 == 0:
            progress(f"{n}/{len(pairs)} pairs | kept {stats['kept']} | failed {stats['failed']} | audio {accumulated_dur/3600:.2f}h")

        if n % 100 == 0:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    flush_attempts()
    done_total = stats["kept"] + stats["failed"]
    stats["first_try_rate"] = round(stats["first_try"] / done_total, 3) if done_total else None
    stats["attempts_per_kept"] = round(stats["attempts"] / stats["kept"], 3) if stats["kept"] else None
    return stats
