import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meeseks.config import Config
from meeseks.voices.reference import Reference


class FakeSynth:
    """Stands in for OmniVoice: returns a 1.5 s tone and remembers what it was asked to say."""
    name = "fake"
    model_name = "sine"

    def __init__(self):
        self.calls = []

    def synthesize(self, text, ref_wav, ref_text, seed=0):
        self.calls.append({"text": text, "ref": ref_wav, "seed": seed})
        t = np.arange(int(24000 * 1.5)) / 24000
        return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def info(self):
        return {"model": "sine"}


class FakeASR:
    """Stands in for Whisper: repeats the intended text, except where a scenario says to garble it."""

    def __init__(self, synth, garble_first=(), always_garble=()):
        self.synth = synth
        self.garble_first = set(garble_first)
        self.always_garble = set(always_garble)
        self.seen = {}

    def transcribe(self, y, sr=24000):
        text = self.synth.calls[-1]["text"]
        n = self.seen[text] = self.seen.get(text, 0) + 1
        if text in self.always_garble or (text in self.garble_first and n == 1):
            return "कुछ और बात"
        return text

    def info(self):
        return {"model": "fake-asr"}


@pytest.fixture
def synth():
    return FakeSynth()


@pytest.fixture
def cfg():
    return Config()


@pytest.fixture
def refs(tmp_path):
    out = []
    # Create real 16-bit 24 kHz WAV files for the fake references
    sample_wav = tmp_path / "refs"
    sample_wav.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(24000 * 4.0)) / 24000
    y = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    for i, (lang, g) in enumerate([("Marathi", "F"), ("Bengali", "M"), ("Tamil", "F"), ("Marathi", "M")]):
        w_path = sample_wav / f"v{i}.wav"
        sf.write(str(w_path), y, 24000, subtype="PCM_16")
        out.append(Reference(
            id=f"v{i}",
            wav=str(w_path),
            text="यह संदर्भ वाक्य है।",
            speaker=f"spk_{i % 2}",
            native_language=lang,
            gender=g,
            duration=4.0,
            consent="self",
        ))
    return out


@pytest.fixture
def sentences():
    return [
        {"id": "S1", "text": "मैंने पाँच लाख नहीं, तीन लाख रुपये जमा किए।", "keys": ["पाँच लाख", "तीन लाख", "नहीं"], "category": "amount"},
        {"id": "S2", "text": "मेरा नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है।", "keys": ["9876543210"], "category": "digits"},
        {"id": "S3", "text": "कल की मीटिंग में प्रोजेक्ट की डेडलाइन पर बात होगी।", "keys": ["मीटिंग|meeting", "प्रोजेक्ट|project"], "category": "codemix"},
        {"id": "S4", "text": "यह एक साधारण वाक्य है।", "keys": [], "category": "plain"},
    ]
