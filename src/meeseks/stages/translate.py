"""Sentence translation stage (STUB with contract)."""
from __future__ import annotations


def translate(*args, **kwargs):
    """Translate Hindi sentences into English target translations.

    Contract:
    - Input: Manifest record containing sentences with Hindi text (hi_text).
    - Engine: Provider-pluggable (e.g. Sarvam-Translate, IndicTranslate2, or LLM).
    - Output:
      1. sentence[i].en_text: English translation string (preserves lakh/crore amounts).
      2. sentence[i].en_alt: List of acceptable alternative English translations.
      3. rec['translation_method']: Description of model and prompt configuration.
    """
    raise NotImplementedError(
        "Translation stage is pending implementation. "
        "Contract: Populate sentences[*].en_text, optional en_alt, and translation_method "
        "via configured translation model provider."
    )
