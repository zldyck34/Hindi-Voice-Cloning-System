"""Reference voice bank builder, voice assignment, and reference audio preparation."""
from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audio import prepare_wav, probe_duration, read_audio

BANK_COLUMNS = [
    "id",
    "speaker",
    "file",
    "text",
    "text_source",
    "language",
    "gender",
    "native_language",
    "state",
    "district",
    "source",
    "consent",
    "duration",
    "notes",
]


@dataclass
class Reference:
    """Represents a validated reference voice recording used for zero-shot cloning."""

    id: str                                     # Clip identifier (e.g. lah007_01 or me01)
    wav: str                                    # Absolute or resolvable relative path to 24 kHz WAV
    text: str                                   # Exact verbatim transcript of reference audio
    speaker: str = ""                           # Speaker/person identifier (e.g. lah007)
    text_source: str = "manual"                 # manual | auto | dataset
    language: str = "hi"
    gender: str = ""
    native_language: str = ""
    state: str = ""
    district: str = ""
    source: str = ""
    consent: str = ""
    duration: float = 0.0
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.speaker:
            self.speaker = self.id


def _resolve(file_path: str, bank_dir: Path) -> str:
    p = Path(file_path)
    if p.is_absolute() and p.exists():
        return str(p)
    for base in (Path.cwd(), bank_dir, bank_dir.parent):
        candidate = base / p
        if candidate.exists():
            return str(candidate)
    return str(p)


def load_bank(csv_path: str | Path) -> list[Reference]:
    """Load reference voice bank from CSV."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Reference bank CSV not found: {csv_path}")

    bank_dir = p.parent
    refs: list[Reference] = []

    with open(p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("id"):
                continue

            # Support both new 'file' column and legacy 'path' / 'audio' column
            raw_path = row.get("file") or row.get("path") or row.get("audio") or ""
            resolved_wav = _resolve(raw_path, bank_dir) if raw_path else ""

            # Support speaker column; fallback to id or split id
            spk = row.get("speaker") or ""
            if not spk:
                spk = row["id"].rsplit("_", 1)[0] if "_" in row["id"] else row["id"]

            dur = float(row["duration"]) if row.get("duration") else 0.0
            if dur == 0.0 and resolved_wav and Path(resolved_wav).exists():
                try:
                    dur = probe_duration(resolved_wav)
                except Exception:
                    dur = 0.0

            ref = Reference(
                id=row["id"],
                speaker=spk,
                wav=resolved_wav,
                text=row.get("text", "").strip(),
                text_source=row.get("text_source", "manual"),
                language=row.get("language", "hi"),
                gender=row.get("gender", ""),
                native_language=row.get("native_language", ""),
                state=row.get("state", ""),
                district=row.get("district", ""),
                source=row.get("source", ""),
                consent=row.get("consent", ""),
                duration=dur,
                notes=row.get("notes", ""),
                extra={k: v for k, v in row.items() if k not in BANK_COLUMNS},
            )
            refs.append(ref)

    return refs


def save_bank(csv_path: str | Path, refs: list[Reference]) -> None:
    """Save reference voice list to standard CSV."""
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    with open(p, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BANK_COLUMNS)
        writer.writeheader()
        for r in refs:
            writer.writerow({
                "id": r.id,
                "speaker": r.speaker or r.id,
                "file": r.wav,
                "text": r.text,
                "text_source": r.text_source,
                "language": r.language,
                "gender": r.gender,
                "native_language": r.native_language,
                "state": r.state,
                "district": r.district,
                "source": r.source,
                "consent": r.consent,
                "duration": f"{r.duration:.2f}",
                "notes": r.notes,
            })


def append_to_bank(csv_path: str | Path, ref: Reference) -> None:
    """Append a single reference to bank CSV."""
    p = Path(csv_path)
    exists = p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)

    with open(p, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BANK_COLUMNS)
        if not exists or p.stat().st_size == 0:
            writer.writeheader()
        writer.writerow({
            "id": ref.id,
            "speaker": ref.speaker or ref.id,
            "file": ref.wav,
            "text": ref.text,
            "text_source": ref.text_source,
            "language": ref.language,
            "gender": ref.gender,
            "native_language": ref.native_language,
            "state": ref.state,
            "district": ref.district,
            "source": ref.source,
            "consent": ref.consent,
            "duration": f"{ref.duration:.2f}",
            "notes": ref.notes,
        })


def prepare_reference(
    audio_path: str | Path,
    out_dir_or_wav: str | Path,
    ref_id: str | None = None,
    text: str | None = None,
    cfg: Any = None,
    consent: str = "",
    asr: Any = None,
    asr_model: Any = None,
    trim: bool = True,
    loudnorm: bool = True,
    pad_end: float = 0.0,
    min_dur: float = 3.0,
    max_dur: float = 10.0,
    **meta,
) -> Reference:
    """Normalize and validate a reference recording."""
    actual_consent = consent or meta.get("consent", "")
    if not actual_consent or not str(actual_consent).strip():
        raise ValueError("Consent is required to prepare a reference clip.")

    if cfg is not None and hasattr(cfg, "ref_hard_sec"):
        min_dur, max_dur = cfg.ref_hard_sec

    out_p = Path(out_dir_or_wav)
    if out_p.suffix.lower() != ".wav":
        rid = ref_id or Path(audio_path).stem
        out_p = out_p / f"{rid}.wav"
    else:
        rid = ref_id or out_p.stem

    out_p.parent.mkdir(parents=True, exist_ok=True)

    dur = prepare_wav(
        src_path=audio_path,
        dst_path=out_p,
        sr=getattr(cfg, "sample_rate", 24000),
        trim=trim,
        loudnorm=loudnorm,
        max_sec=max_dur,
        pad_end_sec=pad_end,
    )

    if dur < min_dur or dur > max_dur:
        raise ValueError(
            f"Reference duration {dur:.2f}s outside acceptable range [{min_dur}, {max_dur}]s"
        )

    asr_engine = asr or asr_model
    clean_text = (text or "").strip()
    text_src = "manual"
    notes = []

    if not clean_text:
        if asr_engine is None:
            raise ValueError("No transcript provided and no ASR model available.")
        y, sr = read_audio(out_p, target_sr=getattr(cfg, "sample_rate", 24000))
        clean_text = asr_engine.transcribe(y, sr)
        text_src = "auto"
        notes.append("auto-generated by ASR")

    spk_id = meta.get("speaker") or rid

    return Reference(
        id=rid,
        speaker=spk_id,
        wav=str(out_p),
        text=clean_text,
        text_source=text_src,
        language=meta.get("language", "hi"),
        gender=meta.get("gender", ""),
        native_language=meta.get("native_language", ""),
        state=meta.get("state", ""),
        district=meta.get("district", ""),
        source=meta.get("source", "own_recording"),
        consent=actual_consent,
        duration=round(dur, 2),
        notes="; ".join(notes),
        extra={k: v for k, v in meta.items() if k not in BANK_COLUMNS},
    )


def prepare_references_from_table(
    manifest_csv: str | Path,
    out_dir: str | Path,
    bank_csv: str | Path,
    asr_model=None,
    trim: bool = True,
    loudnorm: bool = True,
) -> list[Reference]:
    """Batch convert references listed in an input manifest table."""
    in_p = Path(manifest_csv)
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)

    refs: list[Reference] = []

    with open(in_p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            raw_audio = row.get("audio") or row.get("file") or row.get("path")
            if not raw_audio:
                continue
            src_audio = _resolve(raw_audio, in_p.parent)

            consent = row.get("consent", "Recorded with explicit informed consent")
            ref_id = row.get("id") or f"ref_{idx+1:03d}"
            out_wav = out_d / f"{ref_id}.wav"

            ref = prepare_reference(
                src_audio=src_audio,
                out_wav=out_wav,
                text=row.get("text", ""),
                consent=consent,
                source=row.get("source", "own_recording"),
                speaker=row.get("speaker", ref_id),
                gender=row.get("gender", ""),
                language=row.get("language", "hi"),
                native_language=row.get("native_language", "Hindi"),
                state=row.get("state", ""),
                district=row.get("district", ""),
                asr_model=asr_model,
                trim=trim,
                loudnorm=loudnorm,
            )
            refs.append(ref)
            append_to_bank(bank_csv, ref)

    return refs


_TAGS = re.compile(r"\[.*?\]")
_DISALLOWED_CHARS = re.compile(r"[0-9A-Za-z\[\]]")


def clean_transcript(verbatim: str) -> str:
    """Strip bracketed acoustic/noise tags and extra whitespace."""
    t = _TAGS.sub(" ", str(verbatim or ""))
    return re.sub(r"\s+", " ", t).strip()


def is_valid_lahaja_clip(row: dict[str, Any]) -> tuple[bool, str]:
    """Validate whether a Lahaja clip qualifies for zero-shot voice cloning bank."""
    scenario = str(row.get("scenario", "")).lower()
    if scenario != "extempore":
        return False, f"scenario is '{scenario}', required 'extempore'"

    dur = float(row.get("duration", 0.0))
    if dur < 5.0 or dur > 10.0:
        return False, f"duration {dur:.1f}s outside [5.0, 10.0]s"

    raw_verbatim = str(row.get("verbatim", ""))
    clean_verb = clean_transcript(raw_verbatim)
    plain_text = re.sub(r"\s+", " ", str(row.get("text", ""))).strip()

    if _DISALLOWED_CHARS.search(clean_verb):
        return False, "contains Latin characters, digits, or unclosed brackets"

    if clean_verb != plain_text:
        return False, "verbatim differs from normalized text"

    return True, clean_verb


def select_diverse_speakers(
    candidates_by_speaker: dict[str, list[dict]],
    num_speakers: int = 100,
    clips_per_speaker: int = 2,
    target_speakers: int | None = None,
) -> list[dict]:
    """Select clips round-robin over (gender, state) groups to ensure demographic balance."""
    n_spk = target_speakers or num_speakers
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    speaker_meta: dict[str, dict] = {}

    for sp_id, clips in candidates_by_speaker.items():
        if not clips:
            continue
        first = clips[0]
        gender = str(first.get("gender") or "unknown").strip().title()
        state = str(first.get("native_state") or "unknown").strip().title()
        group_key = (gender, state)
        groups[group_key].append(sp_id)
        speaker_meta[sp_id] = first

    sorted_group_keys = sorted(groups.keys(), key=lambda k: (k[0], k[1]))
    for k in sorted_group_keys:
        groups[k].sort()

    chosen_speakers: list[str] = []
    group_indices = {k: 0 for k in sorted_group_keys}
    exhausted = set()

    while len(chosen_speakers) < n_spk and len(exhausted) < len(sorted_group_keys):
        for k in sorted_group_keys:
            if k in exhausted:
                continue
            idx = group_indices[k]
            spk_list = groups[k]
            if idx < len(spk_list):
                chosen_speakers.append(spk_list[idx])
                group_indices[k] += 1
                if len(chosen_speakers) >= n_spk:
                    break
            else:
                exhausted.add(k)

    selected_clips = []
    for sp_id in chosen_speakers:
        clips = candidates_by_speaker[sp_id]
        seen_texts = set()
        count = 0
        for c in clips:
            text = c.get("cleaned_text", c.get("text", ""))
            if text in seen_texts:
                continue
            seen_texts.add(text)
            selected_clips.append(c)
            count += 1
            if count >= clips_per_speaker:
                break

    return selected_clips


def build_lahaja_bank(
    out_dir: str | Path,
    bank_csv: str | Path,
    target_speakers: int = 100,
    clips_per_speaker: int = 2,
    num_speakers: int | None = None,
    dry_run: bool = False,
    progress=print,
) -> list[Reference]:
    """Download or filter Lahaja dataset, select balanced bank, and write 24 kHz WAVs."""
    import collections
    import datasets
    import soundfile as sf
    from .audio import resample, write_wav16

    n_spk = num_speakers or target_speakers

    if progress:
        progress("Loading Lahaja dataset (ai4bharat/Lahaja, split='test')...")
    ds = datasets.load_dataset("ai4bharat/Lahaja", split="test")

    feats = ds.features.copy()
    if "audio_filepath" in feats and isinstance(feats["audio_filepath"], datasets.Audio):
        feats["audio_filepath"] = {"bytes": datasets.Value("binary"), "path": datasets.Value("string")}
        ds = ds.cast(datasets.Features(feats))

    candidates_by_speaker = defaultdict(list)
    if progress:
        progress(f"Filtering {len(ds)} raw clips for extempore 5-10s clips...")

    for row in ds:
        ok, res = is_valid_lahaja_clip(row)
        if ok:
            sp_id = str(row.get("sp_id") or row.get("speaker_id") or "spk")
            item = dict(row)
            item["cleaned_text"] = res
            item["sp_id"] = sp_id
            candidates_by_speaker[sp_id].append(item)

    selected = select_diverse_speakers(
        candidates_by_speaker,
        num_speakers=n_spk,
        clips_per_speaker=clips_per_speaker,
    )

    speaker_set = {c["sp_id"] for c in selected}
    genders = collections.Counter(str(c.get("gender")).title() for c in selected if c.get("gender"))
    states = collections.Counter(str(c.get("native_state")).title() for c in selected if c.get("native_state"))

    if progress:
        progress("=" * 60)
        progress(f"Bank Selection: {len(selected)} clips across {len(speaker_set)} speakers")
        progress(f"Genders: {dict(genders)}")
        progress(f"States ({len(states)}): {dict(states)}")
        progress("=" * 60)

    if dry_run:
        if progress:
            progress("[DRY-RUN] No audio files or bank CSV written.")
        return []

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    refs: list[Reference] = []

    for idx, row in enumerate(selected):
        sp_id = row["sp_id"]
        fname = row.get("fname", f"{sp_id}_{idx}").replace(".wav", "")
        ref_id = f"lah_{sp_id}_{fname}"
        dst_wav = out_p / f"{ref_id}.wav"

        raw_audio = row["audio_filepath"]
        if isinstance(raw_audio, dict) and raw_audio.get("bytes"):
            data, sr = sf.read(io.BytesIO(raw_audio["bytes"]))
        elif isinstance(raw_audio, dict) and raw_audio.get("path"):
            data, sr = sf.read(raw_audio["path"])
        else:
            data = raw_audio["array"]
            sr = raw_audio["sampling_rate"]

        if sr != 24000:
            data = resample(data, sr, 24000)

        write_wav16(dst_wav, data, 24000)
        dur = len(data) / 24000.0

        ref = Reference(
            id=ref_id,
            speaker=sp_id,
            wav=str(dst_wav),
            text=row["cleaned_text"].strip(),
            text_source="lahaja_verbatim",
            language="hi",
            gender=str(row.get("gender", "")).title(),
            native_language=row.get("native_language", ""),
            state=str(row.get("native_state", "")).title(),
            district=row.get("native_district", ""),
            source="ai4bharat/Lahaja",
            consent="CC-BY-4.0",
            duration=dur,
            notes=f"age={row.get('age_group', '')}",
        )
        refs.append(ref)

    save_bank(bank_csv, refs)
    if progress:
        progress(f"Wrote {len(refs)} reference clips to {bank_csv}")
    return refs


def assign_voices(
    sentences: list[Any],
    bank: list[Reference],
    per_sentence: int = 1,
    balance_by: str = "speaker",
) -> list[tuple[Any, Reference]]:
    """Assign voices to sentences round-robin, ensuring balanced speaker distribution."""
    if not bank:
        raise ValueError("Reference voice bank is empty.")

    groups: dict[str, list[Reference]] = defaultdict(list)
    for ref in bank:
        key = getattr(ref, balance_by, None) or ref.speaker or ref.id
        groups[key].append(ref)

    sorted_keys = sorted(groups.keys())
    voice_queue = []
    group_indices = {k: 0 for k in sorted_keys}

    needed = len(sentences) * per_sentence
    while len(voice_queue) < needed:
        for k in sorted_keys:
            refs = groups[k]
            idx = group_indices[k]
            voice_queue.append(refs[idx % len(refs)])
            group_indices[k] += 1
            if len(voice_queue) >= needed:
                break

    pairs = []
    voice_idx = 0
    for s in sentences:
        for _ in range(per_sentence):
            pairs.append((s, voice_queue[voice_idx]))
            voice_idx += 1

    return pairs
