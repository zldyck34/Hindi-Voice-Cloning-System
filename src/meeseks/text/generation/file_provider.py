"""File-backed text generator provider reading static dataset files."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

from .base import Sentence


class FileTextGenerator:
    """Provides sentences loaded from a local file (JSONL, CSV, or TXT)."""

    def __init__(self, path: str | Path, default_corpus: str = "file"):
        self.path = Path(path)
        self.default_corpus = default_corpus
        if not self.path.exists():
            raise FileNotFoundError(f"Sentence source file not found: {self.path}")

    def generate(
        self,
        n: int | None = None,
        seed: int = 0,
        categories: list[str] | None = None,
    ) -> Iterator[Sentence]:
        sentences = self._load()

        if categories:
            cat_set = set(categories)
            sentences = [s for s in sentences if s.category in cat_set]

        if n is not None:
            sentences = sentences[:n]

        for s in sentences:
            yield s

    def _load(self) -> list[Sentence]:
        ext = self.path.suffix.lower()
        sentences = []

        if ext == ".jsonl":
            with open(self.path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if "text" not in item:
                        raise ValueError(f"{self.path} line {idx} missing 'text' field")
                    sid = str(item.get("id") or f"s{idx:05d}")
                    keys = item.get("keys", [])
                    cat = item.get("category", "plain")
                    corpus = item.get("corpus", self.default_corpus)
                    sentences.append(Sentence(id=sid, text=item["text"], keys=keys, category=cat, corpus=corpus))

        elif ext == ".csv":
            with open(self.path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader, 1):
                    if "text" not in row:
                        raise ValueError(f"{self.path} row {idx} missing 'text' column")
                    sid = str(row.get("id") or f"s{idx:05d}")
                    raw_keys = row.get("keys", "")
                    keys = [k.strip() for k in raw_keys.split(";") if k.strip()] if raw_keys else []
                    cat = row.get("category") or "plain"
                    corpus = row.get("corpus") or self.default_corpus
                    sentences.append(Sentence(id=sid, text=row["text"], keys=keys, category=cat, corpus=corpus))

        else:  # Assume raw text, one sentence per line
            with open(self.path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    sid = f"s{idx:05d}"
                    sentences.append(Sentence(id=sid, text=line, keys=[], category="plain", corpus=self.default_corpus))

        return sentences
