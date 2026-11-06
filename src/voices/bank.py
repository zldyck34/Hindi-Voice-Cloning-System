"""Reference dataclass, bank CSV reading and writing."""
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
    """A single reference voice clip for TTS cloning."""

    id: str
    file: str
    text: str
    speaker: str = ""
    text_source: str = "manual"  # manual | auto | dataset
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
            self.speaker = self.id.split("_")[0]

    @property
    def wav(self) -> str:
        """Alias for file path to maintain compatibility with existing tests."""
        return self.file


def _resolve(file_path: str, bank_dir: Path) -> str:
    # Normalize backslashes to forward slashes for cross-platform POSIX (Linux/Colab) compatibility
    normalized = str(file_path).replace("\\", "/")
    p = Path(normalized)
    if p.is_absolute() and p.exists():
        return str(p)
    for base in (Path.cwd(), bank_dir, bank_dir.parent):
        candidate = base / p
        if candidate.exists():
            return str(candidate)
    return str(p)


def load_bank(bank_path: str | Path) -> list[Reference]:
    """Load a reference bank CSV, supporting modern and legacy formats."""
    bank_path = Path(bank_path)
    if not bank_path.exists():
        raise FileNotFoundError(f"Reference bank CSV not found: {bank_path}")
    refs: list[Reference] = []
    with open(bank_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_file = row.get("file", "") or row.get("wav", "")
            resolved_file = _resolve(raw_file, bank_path.parent)
            rid = row.get("id") or Path(raw_file).stem
            speaker = row.get("speaker") or row.get("speaker_id") or rid.split("_")[0]
            refs.append(
                Reference(
                    id=rid,
                    speaker=speaker,
                    file=resolved_file,
                    text=row.get("text", "").strip(),
                    text_source=row.get("text_source", "dataset") or "dataset",
                    language=row.get("language") or "hi",
                    gender=row.get("gender", "") or "",
                    native_language=row.get("native_language", "") or "",
                    state=row.get("state", "") or "",
                    district=row.get("district", "") or "",
                    source=row.get("source", "") or "",
                    consent=row.get("consent", "") or "",
                    duration=float(row["duration"]) if row.get("duration") else 0.0,
                    notes=row.get("notes", "") or "",
                )
            )
    if not refs:
        raise ValueError(f"Reference bank {bank_path} is empty")
    return refs


def save_bank(bank_path: str | Path, refs: list[Reference]) -> None:
    """Save a list of references to bank CSV."""
    bank_path = Path(bank_path)
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ref in refs:
        rows.append({
            "id": ref.id,
            "speaker": ref.speaker,
            "file": ref.file,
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
        })
    with open(bank_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BANK_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def append_to_bank(bank_path: str | Path, ref: Reference) -> None:
    """Append or replace a reference by id in bank CSV."""
    bank_path = Path(bank_path)
    existing: list[Reference] = []
    if bank_path.exists():
        try:
            existing = load_bank(bank_path)
        except ValueError:
            existing = []
    # Replace if id already exists
    replaced = False
    for i, item in enumerate(existing):
        if item.id == ref.id:
            existing[i] = ref
            replaced = True
            break
    if not replaced:
        existing.append(ref)
    save_bank(bank_path, existing)
