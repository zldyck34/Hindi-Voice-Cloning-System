"""File-based text source supporting .txt, .csv, and .jsonl files."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

from .base import Sentence, TextSource


class FileTextSource(TextSource):
    """Loads sentences from a .txt, .csv, or .jsonl file."""

    def __init__(self, path: str | Path, default_corpus: str = "file"):
        self.path = Path(path)
        self.default_corpus = default_corpus
        if not self.path.exists():
            raise FileNotFoundError(f"Sentence source file not found: {self.path}")

    def sentences(self) -> Iterator[Sentence]:
        suffix = self.path.suffix.lower()
        if suffix == ".jsonl":
            yield from self._read_jsonl()
        elif suffix == ".csv":
            yield from self._read_csv()
        elif suffix in (".txt", ""):
            yield from self._read_txt()
        else:
            raise ValueError(f"Unsupported sentence file format: {suffix} (expected .jsonl, .csv, or .txt)")

    def _read_jsonl(self) -> Iterator[Sentence]:
        with open(self.path, "r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                sid = str(data.get("id") or f"s-{idx:05d}")
                text = str(data.get("text", "")).strip()
                keys = data.get("keys", [])
                if isinstance(keys, str):
                    keys = [k.strip() for k in keys.split(",") if k.strip()]
                category = str(data.get("category", "plain"))
                corpus = str(data.get("corpus") or self.default_corpus)
                yield Sentence(id=sid, text=text, keys=list(keys), category=category, corpus=corpus)

    def _read_csv(self) -> Iterator[Sentence]:
        with open(self.path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, 1):
                sid = str(row.get("id") or f"s-{idx:05d}")
                text = str(row.get("text", "")).strip()
                raw_keys = row.get("keys", "")
                if raw_keys.startswith("[") and raw_keys.endswith("]"):
                    try:
                        keys = json.loads(raw_keys)
                    except json.JSONDecodeError:
                        keys = [k.strip("'\" ") for k in raw_keys[1:-1].split(",") if k.strip("'\" ")]
                elif raw_keys:
                    keys = [k.strip("'\" ") for k in raw_keys.split(",") if k.strip("'\" ")]
                else:
                    keys = []
                category = str(row.get("category", "plain"))
                corpus = str(row.get("corpus") or self.default_corpus)
                yield Sentence(id=sid, text=text, keys=keys, category=category, corpus=corpus)

    def _read_txt(self) -> Iterator[Sentence]:
        with open(self.path, "r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f, 1):
                text = line.strip()
                if not text:
                    continue
                yield Sentence(
                    id=f"s-{idx:05d}",
                    text=text,
                    keys=[],
                    category="plain",
                    corpus=self.default_corpus,
                )
