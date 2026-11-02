"""Provider registry for text generation engines."""
from __future__ import annotations

from typing import Type

from .base import TextGenerator

_REGISTRY: dict[str, Type[TextGenerator]] = {}


def register_provider(name: str, provider_cls: Type[TextGenerator]) -> None:
    """Register a TextGenerator provider class under a string identifier."""
    _REGISTRY[name.lower()] = provider_cls


def get_provider(name: str, **kwargs) -> TextGenerator:
    """Instantiate a registered TextGenerator provider by name.

    Raises:
        ValueError: If provider name is not found in registry.
    """
    key = name.lower()
    if key not in _REGISTRY:
        available = sorted(_REGISTRY.keys())
        raise ValueError(
            f"Unknown text generation provider '{name}'. "
            f"Available providers: {available}. "
            f"Configure text_generator provider in config or implement a provider."
        )
    return _REGISTRY[key](**kwargs)


def list_providers() -> list[str]:
    """List all registered text generation provider names."""
    return sorted(_REGISTRY.keys())
