"""Balanced, deterministic pairing of sentences to reference voices."""
from __future__ import annotations

import random
from typing import Sequence

from .reference import Reference


def assign_voices(
    sentences: Sequence[dict],
    refs: Sequence[Reference],
    per_sentence: int = 1,
    balance_by: str = "speaker",
    seed: int = 0,
) -> list[tuple[dict, Reference]]:
    """Deterministic, balanced sentence-to-voice assignment.

    Spreads sentences evenly over groups (by default 'speaker' identity, so every person
    gets an equal share of synthetic generations), and over voices inside each group.

    Args:
        sentences: List of sentence dictionaries (each having 'id', 'text', etc.).
        refs: List of Reference voice instances.
        per_sentence: How many distinct voices each sentence is assigned to.
        balance_by: Attribute name on Reference to group by ('speaker', 'native_language', 'state', etc.).
        seed: Random seed for deterministic reproducibility.

    Returns:
        A list of (sentence_dict, Reference) tuples.
    """
    if not refs:
        raise ValueError("Cannot assign voices: reference voice bank is empty.")
    if not sentences:
        return []

    groups: dict[str, list[Reference]] = {}
    for r in sorted(refs, key=lambda r: r.id):
        key = getattr(r, balance_by, "") or "unknown"
        groups.setdefault(str(key), []).append(r)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)
    for g in groups.values():
        rng.shuffle(g)

    pairs: list[tuple[dict, Reference]] = []
    num_groups = len(group_keys)

    for i, s in enumerate(sentences):
        chosen_voices: list[Reference] = []
        k = 0
        max_attempts = 10 * len(refs)

        while len(chosen_voices) < min(per_sentence, len(refs)) and k < max_attempts:
            target_grp_key = group_keys[(i + k) % num_groups]
            grp = groups[target_grp_key]
            voice = grp[((i // num_groups) + (k // num_groups)) % len(grp)]

            if voice.id not in {v.id for v in chosen_voices}:
                chosen_voices.append(voice)
            k += 1

        for v in chosen_voices:
            pairs.append((s, v))

    return pairs
