"""Synthesis engine: generates, trims, verifies, filters, and logs clips."""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .audio.checks import check_speaking_rate, is_silent_or_invalid_len, trim_silence_and_tails
from .audio.convert import write_wav16
from .quality.keep_rule import decide
from .quality.speaker import check_speaker_similarity
from .schema import build_record, read_jsonl, write_jsonl
from .text.match import check_clip
from .text.normalize import chunk_digit_words
from .text.sources.base import Sentence
from .voices.assign import assign_voices
from .voices.bank import Reference


def stable_seed(*parts: Any) -> int:
    """Deterministic 31-bit integer seed computed via crc32."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) % (2**31)


def _as_sentence(item: Sentence | dict[str, Any], default_corpus: str) -> Sentence:
    if not isinstance(item, dict):
        return item
    return Sentence(
        id=item["id"],
        text=item["text"],
        keys=item.get("keys", []),
        category=item.get("category", "plain"),
        corpus=item.get("corpus", default_corpus),
    )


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


@dataclass
class Attempt:
    """One try at speaking a sentence, and whether the result was good enough to keep."""

    audio: np.ndarray
    duration: float
    gen_sec: float
    keep: bool = False
    reason: str = ""
    check: dict[str, Any] | None = None  # speech-recognition result; None if the clip never got that far
    rate_ratio: float = 1.0
    speaker_similarity: float | None = None
    error: str | None = None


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
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Generate a clip for each (sentence, voice) pair, retrying until one passes the checks.

    Resumable: clips already in synth_manifest.jsonl are skipped, and so are pairs already in
    failed.jsonl (they used up all attempts) unless retry_failed=True.
    """
    out = Path(out_dir)
    manifest_path = out / "synth_manifest.jsonl"
    failed_path = out / "failed.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    if cfg.save_rejected:
        (out / "rejected").mkdir(parents=True, exist_ok=True)

    existing = read_jsonl(manifest_path)
    done_ids = {r["id"] for r in existing if "id" in r}
    failed_ids = {r["id"] for r in read_jsonl(failed_path) if "id" in r}
    total_sec = sum(float(r.get("duration", 0.0)) for r in existing)
    max_sec = cfg.max_hours * 3600.0 * 0.98  # stop a little early so the limit is never crossed

    pairs = assign_voices(sentences, refs, per_sentence=per_sentence, balance_by=balance_by, seed=cfg.seed_base)
    pairs = [(_as_sentence(s, cfg.corpus_name), voice) for s, voice in _take_share(pairs, shard, limit)]
    model = f"{synth.name}:{getattr(synth, 'model_name', '')}"
    tts_info = synth.info() if hasattr(synth, "info") else {"name": getattr(synth, "name", "unknown")}
    _precache_voices(synth, pairs, done_ids if retry_failed else done_ids | failed_ids, progress)

    stats: dict[str, Any] = {
        "pairs": len(pairs),
        "kept": 0,
        "failed": 0,
        "skipped": 0,
        "skipped_failed": 0,
        "attempts": 0,
        "first_try": 0,
        "rejection_reasons": {},
        "total_audio_sec": 0.0,
    }

    # Written in batches: opening the log for every attempt is slow
    log_rows: list[dict[str, Any]] = []

    def flush_log() -> None:
        if log_rows:
            write_jsonl(out / "attempts.jsonl", log_rows, append=True)
            log_rows.clear()

    try:
        for n, (sentence, voice) in enumerate(pairs, 1):
            if total_sec >= max_sec:
                if progress:
                    progress(f"Reached 98% of max hours limit ({cfg.max_hours}h). Stopping generation.")
                break

            clip_id = _clip_id(sentence, voice)
            if clip_id in done_ids:
                stats["skipped"] += 1
                continue
            if clip_id in failed_ids and not retry_failed:
                stats["skipped_failed"] += 1
                continue

            for attempt_no in range(cfg.max_attempts):
                seed = stable_seed(cfg.seed_base, sentence.id, voice.id, attempt_no)
                stats["attempts"] += 1
                attempt = _try_clip(cfg, sentence, voice, synth, asr, seed)
                log_rows.append(_log_row(clip_id, sentence, voice, attempt_no, seed, attempt))
                if len(log_rows) >= 10:
                    flush_log()

                if attempt.keep:
                    write_wav16(out / f"audio/{clip_id}.wav", attempt.audio, cfg.sample_rate)
                    record = _manifest_record(clip_id, sentence, voice, model, tts_info, attempt_no, seed, attempt)
                    write_jsonl(manifest_path, [record], append=True)
                    total_sec += attempt.duration
                    stats["kept"] += 1
                    stats["first_try"] += attempt_no == 0
                    stats["total_audio_sec"] += attempt.duration
                    break

                reasons = stats["rejection_reasons"]
                reasons[attempt.reason] = reasons.get(attempt.reason, 0) + 1
                if cfg.save_rejected:
                    write_wav16(out / f"rejected/{clip_id}_a{attempt_no}.wav", attempt.audio, cfg.sample_rate)
            else:
                stats["failed"] += 1
                if clip_id not in failed_ids:
                    failed_ids.add(clip_id)
                    failure = {"id": clip_id, "sentence_id": sentence.id, "voice_id": voice.id, "text": sentence.text}
                    write_jsonl(failed_path, [failure], append=True)

            if progress and n % 5 == 0:
                progress(f"{n}/{len(pairs)} pairs | kept {stats['kept']} | failed {stats['failed']} | audio {total_sec/3600:.2f}h")
    finally:
        # Also on crash/Ctrl+C, so the attempt log never silently loses up to 9 rows
        flush_log()

    finished = stats["kept"] + stats["failed"]
    stats["first_try_rate"] = round(stats["first_try"] / finished, 3) if finished else None
    stats["attempts_per_kept"] = round(stats["attempts"] / stats["kept"], 3) if stats["kept"] else None
    return stats


def _clip_id(sentence: Sentence, voice: Reference) -> str:
    return f"rec-{sentence.id}-{voice.id}"


def _take_share(pairs: list, shard: str | None, limit: int | None) -> list:
    """Keep this machine's part of the work: shard "2/4" takes every 4th pair, starting at the 2nd."""
    shard_info = parse_shard(shard)
    if shard_info:
        index, total = shard_info
        pairs = pairs[index - 1::total]
    return pairs if limit is None else pairs[:limit]


def _precache_voices(synth: Any, pairs: list, skip_ids: set[str], progress: Callable[[str], None] | None) -> None:
    """Prepare each reference voice once up front, which saves a lot of GPU time."""
    if not hasattr(synth, "precache_prompts"):
        return
    voices = list({v.id: v for s, v in pairs if _clip_id(s, v) not in skip_ids}.values())
    if voices:
        if progress:
            progress(f"Pre-caching voice clone prompts for {len(voices)} distinct references...")
        synth.precache_prompts(voices)


def _try_clip(cfg: Any, sentence: Sentence, voice: Reference, synth: Any, asr: Any, seed: int) -> Attempt:
    """Generate one clip and run the checks, cheapest first, stopping at the first failure."""
    raw, gen_sec, error = _synthesize(cfg, sentence, voice, synth, seed)
    if raw is None or len(raw) == 0 or not np.isfinite(raw).all():
        reason = f"synthesis error: {error.split(':')[0]}" if error else "synthesized audio is empty or non-finite"
        return Attempt(np.zeros(0, dtype=np.float32), 0.0, gen_sec, reason=reason, error=error)

    # Trimmed before the speech check so that check hears exactly what would be saved.
    # max_sec=None: a clip over the limit is rejected below instead of being cut mid-word.
    y = trim_silence_and_tails(
        raw, sr=cfg.sample_rate, db_thresh=cfg.trim_speech_db, margin_ms=cfg.trim_margin_ms, max_sec=None
    )
    attempt = Attempt(y, len(y) / cfg.sample_rate, gen_sec, error=error)

    bad, attempt.reason = is_silent_or_invalid_len(y, cfg.sample_rate, min_sec=0.3, max_sec=cfg.max_clip_sec)
    if bad:
        return attempt

    if voice.duration > 0 and getattr(synth, "name", "") != "fake":
        rate_ok, attempt.rate_ratio, attempt.reason = check_speaking_rate(
            sentence.text, attempt.duration, voice.text, voice.duration, bounds=cfg.rate_ratio_bounds,
            lead_tail_silence_sec=0.15,  # the 50 ms + 100 ms digital silence added by trimming
        )
        if not rate_ok:
            return attempt

    heard = asr.transcribe(y, cfg.sample_rate)
    attempt.check = check_clip(sentence.text, sentence.keys, heard, fuzzy=cfg.fuzzy)
    attempt.keep, attempt.reason = decide(attempt.check, cfg.cer_limit, cfg.cer_limit_no_keys)
    if attempt.keep and cfg.min_speaker_similarity is not None:
        _check_voice_match(cfg, voice, attempt)
    return attempt


def _synthesize(cfg: Any, sentence: Sentence, voice: Reference, synth: Any, seed: int) -> tuple[Any, float, str | None]:
    """Return (audio, seconds taken, error). A failed generation counts as an attempt, not a crash."""
    # Digit chunking only changes what the voice model reads, never the saved transcript
    text = chunk_digit_words(sentence.text, cfg.digit_chunk) if cfg.digit_chunk > 0 else sentence.text
    audio, error = None, None
    start = time.time()
    try:
        audio = synth.synthesize(text, voice.file, voice.text, seed=seed)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        _free_gpu_memory()
        time.sleep(0.5)
    return audio, time.time() - start, error


def _free_gpu_memory() -> None:
    """Out-of-memory is the usual synthesis error, and clearing the cache lets the next try succeed."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _check_voice_match(cfg: Any, voice: Reference, attempt: Attempt) -> None:
    """Reject the clip if it does not sound like the reference speaker."""
    try:
        matches, similarity = check_speaker_similarity(
            attempt.audio, sr=cfg.sample_rate, threshold=cfg.min_speaker_similarity, ref_path=voice.file
        )
        attempt.speaker_similarity = float(similarity)
    except Exception as e:  # a model error must not abort the whole run
        matches, attempt.speaker_similarity = False, float("nan")
        attempt.error = f"speaker check {type(e).__name__}: {e}"
    if not matches:
        attempt.keep = False
        attempt.reason = f"speaker similarity {attempt.speaker_similarity:.3f} < floor {cfg.min_speaker_similarity}"


def _log_row(clip_id: str, sentence: Sentence, voice: Reference, attempt_no: int, seed: int, attempt: Attempt) -> dict[str, Any]:
    check = attempt.check
    return {
        "id": clip_id,
        "sentence_id": sentence.id,
        "voice_id": voice.id,
        "attempt": attempt_no,
        "seed": seed,
        "kept": attempt.keep,
        "reason": attempt.reason,
        "audio_sec": round(attempt.duration, 3),
        "gen_sec": round(attempt.gen_sec, 3),
        "cer": None if check is None else round(check["cer"], 4),
        "keys_found": None if check is None else check["keys_found"],
        "keys_total": None if check is None else check["keys_total"],
        "hyp": None if check is None else check["hyp"],
        "error": attempt.error,
    }


def _rounded(value: float | None) -> float | None:
    """4 decimals, with NaN and infinity as None because JSON cannot store them."""
    return round(float(value), 4) if value is not None and np.isfinite(value) else None


def _manifest_record(
    clip_id: str, sentence: Sentence, voice: Reference, model: str, tts_info: dict[str, Any],
    attempt_no: int, seed: int, attempt: Attempt,
) -> dict[str, Any]:
    audio_path = f"audio/{clip_id}.wav"
    return build_record(
        rec_id=clip_id,
        audio_rel=audio_path,
        duration=attempt.duration,
        speaker_id=voice.speaker,
        hi_text=sentence.text,
        corpus=sentence.corpus,
        source_file=audio_path,
        model=model,
        voice=voice.id,
        extra={
            "seed": seed,
            "attempt": attempt_no + 1,
            "category": sentence.category,
            "sentence_id": sentence.id,
            "voice_id": voice.id,
            "asr_text": attempt.check["hyp"],
            "cer": round(attempt.check["cer"], 4),
            "wer": _rounded(attempt.check["wer"]),
            "speaking_rate_ratio": round(float(attempt.rate_ratio), 4),
            "speaker_similarity": _rounded(attempt.speaker_similarity),
            "gen_sec": round(attempt.gen_sec, 3),
            "status": "PASS",
            "filter_reason": attempt.reason,
            "tts": tts_info,
            "ref_text_source": voice.text_source,
        },
    )
