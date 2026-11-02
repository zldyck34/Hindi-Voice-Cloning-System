"""Base protocol and schema for the open text-generation slot."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol, runtime_checkable


@dataclass
class Sentence:
    """Represents a validated sentence record for synthetic speech generation."""

    id: str
    text: str                                           # Spoken Hindi in Devanagari ending with terminal punctuation
    keys: list[str] = field(default_factory=list)      # Critical key entity spans e.g. ['पाँच लाख', 'आईसीआईसीआई']
    category: str = "plain"                            # PS entity category: amount, digit_string, name, etc.
    corpus: str = "synthetic-llm"                      # Provenance corpus label for manifest source.corpus

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "keys": self.keys,
            "category": self.category,
            "corpus": self.corpus,
        }


@runtime_checkable
class TextGenerator(Protocol):
    """Protocol for Hindi sentence generation providers."""

    def generate(
        self,
        n: int,
        seed: int = 0,
        categories: list[str] | None = None,
    ) -> Iterator[Sentence]:
        """Generate `n` distinct valid Hindi sentences complying with PS text rules.

        Args:
            n: Number of sentences to generate.
            seed: Deterministic random seed.
            categories: Optional subset of categories to sample from.

        Returns:
            An iterator over Sentence objects.
        """
        ...
