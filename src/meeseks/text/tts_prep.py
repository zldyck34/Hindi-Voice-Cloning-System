"""Text preprocessing sent to TTS engine only (prosody aids, digit chunking)."""
from __future__ import annotations

import re

# Devanagari digit words
_DIGIT_WORDS = {"शून्य", "ज़ीरो", "जीरो", "एक", "दो", "तीन", "चार", "पाँच", "पांच", "छह", "छः", "छे", "सात", "आठ", "नौ"}


def chunk_digit_words(text: str, chunk_size: int = 3) -> str:
    """Group consecutive spoken digit words into spaced clusters separated by commas for natural prosodic cadence.

    Example: 'कोड नौ आठ सात छह पाँच चार है।' -> 'कोड नौ आठ सात, छह पाँच चार है।'
    """
    words = text.split()
    out = []
    run = []

    def flush_run():
        nonlocal run
        if not run:
            return
        # Split run into chunks of chunk_size
        chunks = []
        for i in range(0, len(run), chunk_size):
            chunks.append(" ".join(run[i : i + chunk_size]))
        out.append(", ".join(chunks))
        run = []

    for w in words:
        clean_w = re.sub(r"[।,?!]", "", w)
        if clean_w in _DIGIT_WORDS:
            run.append(w)
        else:
            flush_run()
            out.append(w)

    flush_run()
    res = " ".join(out)
    res = re.sub(r",\s*([।?!])", r"\1", res)
    return re.sub(r"\s+", " ", res).strip()


def prepare_for_tts(text: str, chunk_digits: bool = False, digit_chunk_size: int = 3) -> str:
    """Prepare text string right before passing to TTS model.

    Leaves ground truth transcript untouched while optionally helping TTS prosody.
    """
    if not text:
        return ""

    t = text.strip()
    if chunk_digits:
        t = chunk_digit_words(t, chunk_size=digit_chunk_size)

    return t
