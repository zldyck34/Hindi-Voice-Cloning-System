"""Word alignment stage (STUB with contract)."""
from __future__ import annotations


def align_words(*args, **kwargs):
    """Align known Hindi transcript to audio clips to produce word-level timestamps.

    Contract:
    - Input: A manifest record with synthetic/composed audio and sentences.
    - Model: CTC forced alignment (e.g. MMS-based ctc-forced-aligner with Hindi support).
    - English words remain in Devanagari.
    - Output:
      1. sentence[i].hi_start / sentence[i].hi_end in seconds from clip start.
      2. rec['hi_words'] = [{'w': str, 'start': float, 'end': float}, ...]
         where timestamps are strictly non-negative, ordered, inside clip bounds,
         and overlap between consecutive words is <= 50 ms.
    """
    raise NotImplementedError(
        "Word alignment stage is pending implementation. "
        "Contract: Load 24 kHz audio clip, run CTC forced aligner on known Hindi text, "
        "and populate hi_words [{'w', 'start', 'end'}] and sentence hi_start/hi_end."
    )
