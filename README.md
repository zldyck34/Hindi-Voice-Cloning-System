# Mr. Meeseks 🥒

Production-grade Hindi voice-cloning data engine for the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** problem statement.

Takes raw or LLM-generated Hindi sentences, validates strict Devanagari transcription rules, pairs them round-robin across a 100-speaker balanced Lahaja reference bank, synthesizes 24 kHz mono 16-bit PCM speech with zero-shot voice cloning, verifies output fidelity with Whisper large-v3 ASR against ground truth key entities, joins sentences into 10–55s audio sessions with digital silence, and emits Problem Statement Section 5.2 compliant manifests.

---

## Architecture

```text
Raw Sentences (JSONL / CSV / Stub / LLM Provider)
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│  Devanagari Normalization & Rule Validation              │
│  Enforces no-digits, no-Latin, punctuation termination   │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Reference Voice Bank (Lahaja 100+ Balanced Speakers)    │
│  Extempore 5–10s, 18 Indian States, 50/50 Gender Balance │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Zero-Shot Voice Cloning (OmniVoice 24 kHz Mono PCM)     │
│  Deterministic seeds & retry generation loop             │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Quality Assurance Gate (Whisper large-v3 ASR)           │
│  Key entity match OR CER <= 0.20; -22 dB tail trimming   │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Audio Composition & Session Joining                     │
│  Joins sentences into 10–55s clips with 350 ms silence   │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
         Problem Statement Section 5.2 Manifest
```

---

## Repository Layout

```text
Mr-Meeseks/
├── config.yaml          # Consolidated pipeline configuration
├── player.html          # Interactive audio studio & inspector
├── pyproject.toml       # Modern uv-managed packaging
├── README.md            # Engine documentation & CLI guide
├── data/                # Reference CSVs & example sentences
├── docs/                # Governance, bake-off guide, & cards
├── models/              # Local model weights directory
├── outputs/             # Generated synthetic audio & manifests
├── scripts/             # Audit & calibration utilities
├── src/meeseks/         # Core data engine (only 2 subfolders)
│   ├── asr/             # Whisper large-v3 ASR engine
│   ├── tts/             # OmniVoice voice-cloning synthesizer
│   ├── audio.py         # 24 kHz conversion, tail trim, pace check, & composition
│   ├── cli.py           # Unified CLI dispatcher
│   ├── config.py        # Config schema and YAML/JSON loader
│   ├── pipeline.py      # End-to-end synthesizer & orchestrator
│   ├── quality.py       # Keep gate rule, CER/WER, & QA statistical bounds
│   ├── schema.py        # Pydantic v2 schemas for PS 5.2 compliance
│   ├── text.py          # Devanagari normalizer & TextGenerator providers
│   └── voices.py        # 100-speaker Lahaja bank builder & assignment
└── tests/               # Consolidated unit test suite (30 passing tests)
```

---

## Features

- **Consolidated Configuration:** Single readable [`config.yaml`](config.yaml) controlling all model parameters, quality thresholds, and audio specs.
- **100-Speaker Balanced Bank:** Automatically filters and selects $\ge 100$ speakers from `ai4bharat/Lahaja` across 18 Indian states and balanced genders.
- **Strict Quality Gating:** Rejects and regenerates mispronounced names, hallucinated numbers, dropped words, and bad pacing via Whisper ASR + RapidFuzz matching.
- **Tail Silence Trimming:** Trims low-level trailing diffusion noise at -22 dB with 80 ms margins before ASR verification.
- **True Digital Silence:** Joins individual sentences of a speaker into 10–55s clips with 350 ms true silence (never crossfades).
- **Interactive Audio Studio:** Includes [`player.html`](player.html) to visually inspect synthetic clips, word alignments, voice bank demographics, and QA metrics in your browser.
- **Open Slot for Text Generation:** Pluggable `TextGenerator` protocol with `file` and deterministic `stub` providers; ready for LLM candidate bake-off.

---

## Requirements

### System Requirements
- **Operating System:** Windows, Linux, or macOS.
- **Python:** `>= 3.10`.
- **FFmpeg:** Required for audio probing, resampling, and format conversion (`ffmpeg` and `ffprobe` on PATH).
- **Hardware:** NVIDIA GPU with CUDA recommended for generation; CPU fully supported for testing and validation.

### Core Dependencies
- `numpy`, `scipy`, `soundfile`
- `pydantic>=2`
- `pyyaml`
- `rapidfuzz`
- `jiwer`
- Optional GPU extras: `torch`, `transformers`, `datasets`, `omnivoice`

---

## Quickstart

### 1. Installation

Using [uv](https://github.com/astral-sh/uv) (recommended):
```bash
# Clone the repository
git clone https://github.com/namang34/Mr-Meeseks.git
cd Mr-Meeseks

# Install dependencies and dev tools
uv sync
```

Or using standard `pip`:
```bash
pip install -e ".[dev]"
```

### 2. Verify Environment
```bash
uv run meeseks doctor
```

---

## Usage

### End-to-End Pipeline
Run the complete pipeline (text validation → voice pairing → synthesis → composition → manifest):
```bash
uv run meeseks run --sentences data/sentences.example.jsonl --bank data/refs/refs.csv --out-dir outputs
```

### Build 100-Speaker Reference Bank
Extract diverse, extempore reference clips from Hugging Face Lahaja:
```bash
# Dry run to preview speaker and demographic distribution
uv run meeseks build-bank --speakers 100 --clips-per-speaker 2 --dry-run

# Extract and build 24 kHz WAV reference files
uv run meeseks build-bank --speakers 100 --clips-per-speaker 2 --out-dir data/refs
```

### Validate Transcripts
Ensure sentences comply with PS Devanagari-only and number-spelling rules:
```bash
uv run meeseks check-sentences --sentences data/sentences.example.jsonl
```

### Validate Manifest
Validate a generated dataset against Problem Statement Section 5.2:
```bash
uv run meeseks validate --manifest outputs/manifest.jsonl
```

### Quality Assurance Audit
Sample clips for human listening audits and compute Clopper-Pearson statistical bounds:
```bash
# Draw stratified sample for listening audit
uv run meeseks qa-sample --manifest outputs/manifest.jsonl --sample-size 60 --out qa_sheet.csv

# Tally audit results
uv run meeseks qa-tally --audited qa_sheet.csv
```

---

## Interactive Audio Studio (`player.html`)

Mr. Meeseks includes a self-contained browser studio. Simply open [`player.html`](player.html) in your browser:

- **Synthetic Audio Player:** Waveform visualization with synchronized word-by-word Devanagari highlighting.
- **Reference Voice Card:** View speaker origin, native state, gender, and provenance side-by-side.
- **100-Speaker Distribution:** Visual charts displaying demographic balance across 18 Indian states.
- **Live Text Sandbox:** Test Hindi sentences live against transcription rules.
- **Drag & Drop:** Drop any `manifest.jsonl` into the browser to inspect your custom runs.

---

## Configuration (`config.yaml`)

All parameters are consolidated in [`config.yaml`](config.yaml):

```yaml
sample_rate: 24000
max_clip_sec: 60.0

tts:
  model: "k2-fsa/OmniVoice"
  device: null

asr:
  model: "openai/whisper-large-v3"
  language: "hindi"

quality:
  cer_limit: 0.20
  cer_limit_no_keys: 0.25
  fuzzy: 75
  tail_trim_db: -22.0
  tail_margin_ms: 80
  min_rate_ratio: 0.5
  max_rate_ratio: 1.8

composition:
  silence_ms: 350
  min_sec: 10.0
  max_sec: 55.0
```

---

## Output Manifest Schema (PS Section 5.2)

For each composed clip, the pipeline writes a record in `manifest.jsonl`:

```json
{
  "id": "comp_spk_001_000",
  "audio": "audio/comp_spk_001_000.wav",
  "duration": 22.4,
  "speaker_id": "lah007",
  "source": {
    "corpus": "synthetic-llm",
    "source_file": "comp_spk_001_000.wav",
    "start": 0.0,
    "end": 22.4,
    "synthetic": true,
    "model": "k2-fsa/OmniVoice",
    "voice": "lah007_01"
  },
  "sentences": [
    {
      "hi_text": "भारतीय स्टेट बैंक ने पच्चीस हज़ार रुपये का नया क्रेडिट कार्ड जारी किया।",
      "hi_start": 0.0,
      "hi_end": 7.4,
      "en_text": null,
      "en_alt": null
    },
    {
      "hi_text": "मैंने आज दोपहर बारह बजे ट्रेन का टिकट बुक कराया था।",
      "hi_start": 7.75,
      "hi_end": 14.1,
      "en_text": null,
      "en_alt": null
    }
  ],
  "hi_words": [],
  "translation_method": null
}
```

---

## Testing

Run the full unit test suite (63 CPU-friendly tests):
```bash
uv run pytest tests/
```

---

## Documentation

- [Decisions & Calibration](docs/decisions.md): Calibration evidence for keep rules, fuzzy matching, and tail trimming.
- [Evidence & Benchmarks](docs/evidence.md): Empirical test results from Colab T4 and CPU runs.
- [Text Generation Bake-Off Guide](docs/text_generation_bakeoff.md): Candidate LLM evaluation protocol.
- [Model Card](docs/model_card.md) & [Data Card](docs/data_card.md): Model architectures, licensing, and consent provenance.
