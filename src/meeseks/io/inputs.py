"""Readers for sentence datasets and reference voice tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def read_sentences(path: str | Path) -> list[dict]:
    """Read sentences from a .jsonl, .csv, or .txt file.

    Guarantees each item contains 'id' and 'text', and validates uniqueness of ids.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sentence file not found: {path}")

    ext = p.suffix.lower()
    items = []

    if ext == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" not in obj:
                    raise ValueError(f"{path} line {line_no}: missing 'text'")
                obj["id"] = str(obj.get("id") or f"s{line_no:05d}")
                items.append(obj)

    elif ext == ".csv":
        with open(p, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_no, row in enumerate(reader, 1):
                if "text" not in row:
                    raise ValueError(f"{path} row {row_no}: missing 'text'")
                row["id"] = str(row.get("id") or f"s{row_no:05d}")
                if "keys" in row and isinstance(row["keys"], str):
                    row["keys"] = [k.strip() for k in row["keys"].split(";") if k.strip()]
                items.append(row)

    else:  # Assume raw text with one sentence per line
        with open(p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                items.append({
                    "id": f"s{line_no:05d}",
                    "text": line,
                    "keys": [],
                    "category": "plain",
                })

    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        seen = set()
        dupes = set()
        for i in ids:
            if i in seen:
                dupes.add(i)
            seen.add(i)
        raise ValueError(f"{path}: duplicate sentence ids: {sorted(dupes)}")

    return items


def read_reference_table(path: str | Path) -> list[dict]:
    """Read a CSV table specifying audio recording paths and reference metadata."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Reference table not found: {path}")

    with open(p, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)
