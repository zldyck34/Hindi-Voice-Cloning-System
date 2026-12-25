"""Works out one clip's text, ids and quality scores from the logs the pipeline left behind.

A final clip may be several single clips joined together. Each value is therefore looked up
in order: on the clip's own record, then from its parts, then from a log entry with the same id.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

Row = dict[str, Any]


@dataclass
class ClipSources:
    """A clip's manifest record together with every log entry that belongs to it."""

    record: Row
    pipeline: Row
    parts: list[Row]
    part_attempts: list[Row]
    part_synths: list[Row]
    attempt: Row
    synth: Row

    @classmethod
    def collect(cls, record: Row, attempts: dict[str, Row], synths: dict[str, Row]) -> "ClipSources":
        pipeline = record.get("pipeline", {})
        parts = pipeline.get("parts", [])
        part_ids = [p.get("id") for p in parts]
        clip_id = str(record.get("id", ""))
        return cls(
            record=record,
            pipeline=pipeline,
            parts=parts,
            part_attempts=[attempts[i] for i in part_ids if i in attempts],
            part_synths=[synths[i] for i in part_ids if i in synths],
            attempt=attempts.get(clip_id, {}),
            synth=synths.get(clip_id, {}),
        )

    @property
    def synth_pipeline(self) -> Row:
        return self.synth.get("pipeline", {})


def _combine(func: Callable, rows: list[Row], key: str) -> float | None:
    values = [row.get(key) for row in rows if row.get(key) is not None]
    return float(func(values)) if values else None


def _first_known(*values: Any) -> Any:
    return next((v for v in values if v is not None), None)


def clip_texts(record: Row) -> tuple[str, str]:
    """The clip's full Hindi and English text."""
    sentences = record.get("sentences", [])
    hindi = " ".join(s.get("hi_text", "") for s in sentences if s.get("hi_text")).strip()
    english = " ".join(s.get("en_text", "") for s in sentences if s.get("en_text")).strip()
    return (
        hindi or str(record.get("hi_text") or record.get("text") or "").strip(),
        english or str(record.get("en_text") or "").strip(),
    )


def seed_text_id(src: ClipSources, position: int) -> str:
    """Id of the sentence the clip was generated from."""
    first_part = src.parts[0] if src.parts else {}
    sentences = src.record.get("sentences", [])
    clip_id = str(src.record.get("id", ""))
    return (
        str(src.record.get("seedid") or "")
        or str(src.pipeline.get("sentence_id") or "")
        or _sentence_part(str(first_part.get("id") or ""))
        or str((sentences[0].get("id") if sentences else "") or "")
        or (_sentence_part(clip_id) if clip_id.startswith("rec-") and "-" in clip_id[4:] else "")
        or f"seed-{position:06d}"
    )


def _sentence_part(clip_id: str) -> str:
    """Clip ids look like rec-<sentence>-<voice>."""
    return clip_id.split("-")[1] if "-" in clip_id else clip_id


def reference_voice_id(src: ClipSources, speaker_id: str, position: int) -> str:
    """Id of the reference recording whose voice was cloned."""
    record = src.record
    voice = (
        record.get("reference_id")
        or record.get("source", {}).get("voice")
        or src.pipeline.get("voice_id")
        or (src.part_synths and src.part_synths[0].get("source", {}).get("voice"))
    )
    if voice:
        return str(voice)
    return speaker_id if speaker_id != "unknown" else f"ref-voice-{position:03d}"


def _word_error_rate(src: ClipSources, text: str, heard: str) -> float | None:
    wer = src.pipeline.get("wer")
    if wer is None and heard and text:
        try:
            import jiwer
            wer = float(round(float(jiwer.wer(text, heard)), 4))
        except Exception:
            wer = None
    return wer


def _key_counts(src: ClipSources) -> tuple[Any, Any]:
    """(total, found) key phrases, such as names and amounts, that the speech check looked for."""
    total, found = src.pipeline.get("keys_total"), src.pipeline.get("keys_found")
    if total is None and src.part_attempts:
        totals = [a["keys_total"] for a in src.part_attempts if a.get("keys_total") is not None]
        founds = [a["keys_found"] for a in src.part_attempts if a.get("keys_found") is not None]
        total = int(np.sum(totals)) if totals else None
        found = int(np.sum(founds)) if founds else None
    if total is None and src.attempt:
        total, found = src.attempt.get("keys_total"), src.attempt.get("keys_found")
    return total, found


def _key_accuracy(total: Any, found: Any, cer: Any) -> float | str:
    if total is not None and int(total) > 0:
        return round(float(found or 0) / float(total), 3)
    if total == 0 or cer is not None:
        return 1.0
    return ""


def _characters_per_second(text: str, duration: float, rate_ratio: Any) -> tuple[float | str, float | str]:
    """Speaking speed of the clip, and of the reference voice it was cloned from."""
    char_count = len([c for c in text if c.strip() and c not in "।?!.,;:\"'-"])
    if duration <= 0 or char_count == 0:
        return "", ""
    clip_speed = round(char_count / max(0.1, duration), 2)
    if rate_ratio and float(rate_ratio) > 0:
        return clip_speed, round(float(clip_speed) / float(rate_ratio), 2)
    return clip_speed, ""


def _attempt_count(src: ClipSources) -> Any:
    attempts = src.pipeline.get("attempts") or src.pipeline.get("attempt")
    if attempts is not None:
        return attempts
    if src.part_attempts:
        return int(np.sum([a.get("attempt", 0) + 1 for a in src.part_attempts]))
    return src.attempt.get("attempt", 0) + 1 if src.attempt else 1


def quality_scores(src: ClipSources, text: str, duration: float) -> Row:
    """Every accuracy, voice and speed score recorded for the clip. Unknown ones are None or ""."""
    pipe, attempt, synth_pipe = src.pipeline, src.attempt, src.synth_pipeline
    part_pipes = [p.get("pipeline", {}) for p in src.part_synths]

    heard = (
        pipe.get("asr_text")
        or " ".join(a["hyp"] for a in src.part_attempts if a.get("hyp"))
        or attempt.get("hyp", "")
    )
    cer = _first_known(pipe.get("cer"), _combine(np.mean, src.part_attempts, "cer"), attempt.get("cer"))
    keys_total, keys_found = _key_counts(src)
    similarity, rate_ratio = (
        _first_known(pipe.get(key), _combine(np.mean, part_pipes, key), synth_pipe.get(key))
        for key in ("speaker_similarity", "speaking_rate_ratio")
    )
    gen_cps, ref_cps = _characters_per_second(text, duration, rate_ratio)
    gen_sec = _first_known(pipe.get("gen_sec"), _combine(np.sum, src.part_attempts, "gen_sec"), attempt.get("gen_sec"))
    attempts = _attempt_count(src)

    return {
        "asr_text": heard,
        "cer": cer,
        "wer": _word_error_rate(src, text, heard),
        "keys_total": keys_total,
        "keys_found": keys_found,
        "key_accuracy": _key_accuracy(keys_total, keys_found, cer),
        "speaker_similarity": similarity,
        "speaking_rate_ratio": rate_ratio,
        "gen_cps": gen_cps,
        "ref_cps": ref_cps,
        "gen_sec": gen_sec,
        "rtf": round(float(gen_sec) / float(duration), 3) if gen_sec is not None and duration > 0 else "",
        "attempts": attempts,
        "first_try": "true" if str(attempts) in ("1", "0") else "false",
        "status": pipe.get("status", "PASS"),
        "filter_reason": (
            pipe.get("filter_reason")
            or attempt.get("reason")
            or synth_pipe.get("filter_reason")
            or (src.part_attempts[0].get("reason") if src.part_attempts else "all key spans found")
        ),
        "seed": (
            pipe.get("seed")
            or (src.parts[0].get("seed") if src.parts else None)
            or attempt.get("seed")
            or synth_pipe.get("seed", "")
        ),
    }


def clip_category(src: ClipSources) -> str:
    return str(
        src.pipeline.get("category")
        or src.synth_pipeline.get("category")
        or (src.part_synths[0].get("pipeline", {}).get("category") if src.part_synths else None)
        or "general"
    )


def tts_model_name(src: ClipSources) -> Any:
    return (
        src.record.get("source", {}).get("model")
        or src.pipeline.get("tts", {}).get("model")
        or src.synth_pipeline.get("tts", {}).get("model")
        or "omnivoice:k2-fsa/OmniVoice"
    )
