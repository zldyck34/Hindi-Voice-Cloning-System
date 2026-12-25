"""Runs the text generator without installing the package (same options as voice-cloning-text)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.text_generation.cli import main

if __name__ == "__main__":
    sys.exit(main())
