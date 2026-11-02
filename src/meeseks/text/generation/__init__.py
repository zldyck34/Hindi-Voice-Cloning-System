"""Text generation slot: protocols, registry, and providers."""

from .base import Sentence, TextGenerator
from .file_provider import FileTextGenerator
from .registry import get_provider, list_providers, register_provider
from .stub_provider import StubTextGenerator

# Pre-register built-in providers
register_provider("file", FileTextGenerator)
register_provider("stub", StubTextGenerator)

__all__ = [
    "Sentence",
    "TextGenerator",
    "register_provider",
    "get_provider",
    "list_providers",
    "FileTextGenerator",
    "StubTextGenerator",
]
