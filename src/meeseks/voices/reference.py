"""Reference voice metadata dataclass and CSV bank management."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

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


def append_to_bank(bank_path: str | Path, ref: Reference) -> None:
    """Append or update a reference voice in the bank CSV."""
    bp = Path(bank_path)
    rows = []
    if bp.exists():
        with open(bp, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r.get("id") != ref.id]

    row = {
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
        "duration": ref.duration,
        "notes": ref.notes,
    }
    rows.append(row)

    bp.parent.mkdir(parents=True, exist_ok=True)
    with open(bp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BANK_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_bank(bank_path: str | Path, refs: list[Reference]) -> None:
    """Write a list of references to bank CSV."""
    bp = Path(bank_path)
    bp.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in refs:
        rows.append({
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
            "duration": r.duration,
            "notes": r.notes,
        })
    with open(bp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BANK_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load_bank(bank_path: str | Path) -> list[Reference]:
    """Load a reference bank CSV (supporting both modern and legacy Lahaja columns)."""
    bp = Path(bank_path)
    if not bp.exists():
        raise FileNotFoundError(f"Reference bank not found: {bank_path}")

    refs = []
    with open(bp, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row.get("id") or Path(row.get("file", "")).stem
            spk = row.get("speaker") or row.get("speaker_id") or rid
            wav = _resolve(row.get("file", ""), bp.parent)
            text = row.get("text", "")
            ts = row.get("text_source", "dataset") or "dataset"
            lang = row.get("language") or "hi"
            gender = row.get("gender", "")
            nat_lang = row.get("native_language", "")
            state = row.get("state", "")
            district = row.get("district", "")
            source = row.get("source", "")
            consent = row.get("consent", "")
            dur = float(row["duration"]) if row.get("duration") else 0.0
            notes = row.get("notes", "")

            refs.append(
                Reference(
                    id=rid,
                    wav=wav,
                    text=text,
                    speaker=spk,
                    text_source=ts,
                    language=lang,
                    gender=gender,
                    native_language=nat_lang,
                    state=state,
                    district=district,
                    source=source,
                    consent=consent,
                    duration=dur,
                    notes=notes,
                )
            )

    if not refs:
        raise ValueError(f"Reference bank {bank_path} is empty")

    return refs
