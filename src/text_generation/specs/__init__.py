"""Specs submodule."""
from .archetypes import generate_edge_case_spec
from .prompts import SYSTEM_PROMPT, build_prompt

__all__ = [
    "generate_edge_case_spec",
    "SYSTEM_PROMPT",
    "build_prompt",
]
