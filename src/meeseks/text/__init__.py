"""Text processing, normalisation, verification, and generation slot."""

from .normalize import collapse_digits, digits_only, norm, nosp
from .rules import SENTENCE_FINAL, text_issues
from .match import check_clip, entity_score, key_hit, wer_cer
from .tts_prep import prepare_for_tts

__all__ = [
    "norm",
    "nosp",
    "digits_only",
    "collapse_digits",
    "SENTENCE_FINAL",
    "text_issues",
    "key_hit",
    "entity_score",
    "wer_cer",
    "check_clip",
    "prepare_for_tts",
]
