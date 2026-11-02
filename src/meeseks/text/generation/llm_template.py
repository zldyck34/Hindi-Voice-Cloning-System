"""Template and reference guide for integrating candidate LLM text generators.

No model name or API credentials should ever be hard-coded.
Model name, endpoints, and credentials must be passed via config or environment variables
(e.g., SARVAM_API_KEY, HF_TOKEN, OPENAI_API_KEY).
"""
from __future__ import annotations

import os
import random
from typing import Iterator

from ..rules import text_issues
from .base import Sentence, TextGenerator


class CandidateLLMTextGenerator(TextGenerator):
    """Reference template for LLM text generators adhering to the facts-first design rule."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key_env: str = "SARVAM_API_KEY",
        endpoint: str | None = None,
        corpus: str | None = None,
    ):
        self.model_name = model_name or os.getenv("LLM_MODEL_NAME", "candidate-model")
        self.api_key = os.getenv(api_key_env, "")
        self.endpoint = endpoint or os.getenv("LLM_ENDPOINT", "")
        self.corpus = corpus or f"llm:{self.model_name}"

    def generate(
        self,
        n: int,
        seed: int = 0,
        categories: list[str] | None = None,
    ) -> Iterator[Sentence]:
        """Generate sentences following the architectural rule:

        1. Deterministic code selects the target entities (facts, amounts, digits, names).
        2. Numbers are converted to spoken Hindi words by code.
        3. The candidate LLM is prompted ONLY to formulate natural Hindi syntax around the facts.
        4. Every output is strictly validated against text_issues.
        """
        rng = random.Random(seed)
        generated = 0
        attempts = 0
        max_attempts = n * 5

        while generated < n and attempts < max_attempts:
            attempts += 1
            # Step 1: Deterministic facts selection
            category = rng.choice(categories or ["amount", "name", "codemixed"])
            facts = self._sample_deterministic_facts(category, rng)

            # Step 2: Query candidate LLM (pseudo-implementation template)
            raw_text = self._call_llm_api(category, facts)

            # Step 3: Validate against PS rules and verify key entity retention
            issues = text_issues(raw_text)
            keys = facts.get("keys", [])
            has_all_keys = all(k in raw_text for k in keys)

            if not issues and has_all_keys:
                generated += 1
                sid = f"gen_{self.model_name}_{generated:05d}"
                yield Sentence(
                    id=sid,
                    text=raw_text,
                    keys=keys,
                    category=category,
                    corpus=self.corpus,
                )

    def _sample_deterministic_facts(self, category: str, rng: random.Random) -> dict:
        """Deterministically choose entities, numbers, and key spans."""
        # Example facts generation
        return {
            "category": category,
            "keys": ["पाँच लाख", "नहीं"],
            "facts": "राशि: पाँच लाख रुपये, स्थिति: नहीं जमा किए",
        }

    def _call_llm_api(self, category: str, facts: dict) -> str:
        """Send prompt to LLM endpoint. In real usage, call Sarvam/HuggingFace API."""
        # Stub response for template illustration
        return "मैंने पाँच लाख रुपये खाते में जमा नहीं किए।"
