# Mr. Meeseks: Modular Hindi Voice-Cloning Data Pipeline

Part A data engine for the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** problem statement. This repository synthesizes checked, high-fidelity Hindi audio paired with verbatim transcripts across diverse speaker identities, and formats dataset records into the Problem Statement Section 5.2 manifest.

---

## 1. Overview & Pipeline Flow

```
[Text Generation: OPEN SLOT]  -->  sentences.jsonl / .csv / .txt {id, text, keys, category, corpus}
          |                                               |
          v                                               v
   text.rules check (skip invalid)             Large Reference Bank (100+ speakers from Lahaja)
          |                                               |
          +-----------------------+-----------------------+
                                  |
                                  v
              voices.assignment: balanced pairing (by speaker)
                                  |
                                  v
            per pair, up to max_attempts (new deterministic seed):
            1. OmniVoice zero-shot synthesis (24 kHz, 16-bit mono)
            2. audio.checks: trim low-level tails (-22 dB / 80 ms)
            3. audio.checks: speaking-rate ratio check (0.5x to 1.8x ref)
            4. Whisper large-v3 ASR check
            5. quality.keep_rule: keep if all keys hit OR CER <= 0.20
                  |                                     |
             [Passes]                               [Fails]
                  |                                     |
                  v                                     v
          dataset/audio/ & attempts.jsonl          rejected/ & retries
                  |
                  v
         audio.compose: join sentences of one speaker into 10–55s clips
         (with 350 ms true digital silence gaps, computing sentence bounds)
                  |
                  v
   [align_words: STUB]  [translate: STUB]  -->  io.manifest: validate (stage=final)
                  |
                  v
       Final Dataset Manifest (PS 5.2 JSONL) + REPORT.md / report.json
```

---

## 2. Hard Rules (Problem Statement Compliance)

1. **Audio**: Mono, 16-bit PCM WAV, 24 kHz; clips at most 60 s; one speaker per clip.
2. **Volume Cap**: At most 200 hours of Hindi audio in total (synthetic counts every distinct generated file).
3. **Transcripts**: Verbatim as spoken; numbers written as spoken words; English words written in Devanagari (no Latin characters); every sentence terminates with sentence-final punctuation (`।`, `?`, `!`, `.`, `॥`).
4. **Verification**: Whisper large-v3 ASR check against ground truth. Clips kept only if all critical key entities are matched or CER $\le 0.20$ (CER $\le 0.25$ if no key spans).
5. **Diverse Reference Bank**: $\ge 100$ distinct speakers balanced across genders and states from Lahaja (`ai4bharat/Lahaja`).
6. **No Crossfades**: Joined clips separated by 350 ms of true digital silence.
7. **Manifest Schema**: Strict compliance with PS section 5.2 (`id`, `audio`, `duration`, `speaker_id`, `source`, `sentences`, `hi_words`, `translation_method`).

---

## 3. Installation & Setup

### Prerequisites
- Python 3.10, 3.11, or 3.12.
- `ffmpeg` (includes `ffprobe`) on system PATH:
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt update && sudo apt install -y ffmpeg`

### Virtual Environment & Dependencies
```bash
# Clone the repository
git clone https://github.com/namang34/Mr-Meeseks.git
cd Mr-Meeseks

# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# Install PyTorch FIRST (RTX 50-series GPUs require CUDA 12.8+):
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Install core package and dependencies
pip install -e .[dev]

# Optional: Install OmniVoice and Hugging Face datasets for real GPU generation
pip install -e .[full]
pip install git+https://github.com/k2-fsa/OmniVoice.git
```

### Verify Environment
```bash
meeseks doctor
```

---

## 4. CLI Usage Guide

```bash
# 1. Inspect environment and CUDA availability
meeseks doctor

# 2. Check sentence texts against PS formatting rules
meeseks check-sentences --sentences data/sentences.example.jsonl

# 3. Build the large reference bank from Lahaja dataset
# Dry run preview (prints speaker, gender, state distribution without downloading audio):
meeseks build-bank --speakers 100 --clips-per-speaker 2 --dry-run
# Full build:
meeseks build-bank --speakers 100 --clips-per-speaker 2 --out-dir data/refs

# 4. Prepare reference voices from user recordings
# Single recording:
meeseks prep-ref --audio my_voice.wav --id me01 --text "मैंने पाँच लाख नहीं तीन लाख रुपये जमा किए।" --consent self --gender F --native-language Hindi
# Batch from CSV table:
meeseks prep-refs --table data/refs_input.example.csv --audio-dir recordings/ --out-dir data/refs

# 5. Quick listening clone test
meeseks clone --bank data/refs/refs.csv --ref-id me01 --text "यह एक साधारण वाक्य है।" --check

# 6. Run synthesis stage
# Dry-run assignment preview:
meeseks synth --sentences data/sentences.example.jsonl --bank data/refs/refs.csv --out-dir runs/test1 --dry-run
# Run synthesis:
meeseks synth --sentences data/sentences.example.jsonl --bank data/refs/refs.csv --out-dir runs/test1 --per-sentence 1

# 7. Compose into longer 10-55s clips with 350 ms digital silence
meeseks compose --manifest runs/test1/synth_manifest.jsonl --audio-root runs/test1 --out-dir dataset

# 8. Full end-to-end pipeline run
meeseks run --sentences data/sentences.example.jsonl --bank data/refs/refs.csv --out-dir runs/prod1 --max-hours 96

# 9. Validate dataset manifest against PS 5.2 rules
meeseks validate --manifest dataset/manifest.jsonl --stage synth   # intermediate check
meeseks validate --manifest dataset/manifest.jsonl --stage final   # requires alignment & translation

# 10. Human Quality Assurance
# Export stratified sample sheet for listening audit:
meeseks qa-sample --manifest dataset/manifest.jsonl --sample-size 60 --out qa_sheet.csv
# Tally results and compute statistical error bound:
meeseks qa-tally --audited qa_sheet.csv
```

---

## 5. Repository Layout

```
Mr-Meeseks/
├── README.md                      # Pipeline guide, setup, and CLI reference
├── HANDOFF.md                     # Initial project specification & handoff details
├── pyproject.toml                 # Package configuration and build metadata
├── requirements.txt               # Pinned dependencies
├── config/
│   └── default.json               # Default configuration parameters
├── data/                          # Seed examples (sentences.example.jsonl, refs_input.example.csv)
├── docs/
│   ├── decisions.md               # Architecture and engineering decisions
│   ├── evidence.md                # Benchmarks, stress tests, calibration evidence
│   ├── text_generation_bakeoff.md # Evaluation protocol for candidate LLMs
│   ├── model_card.md              # Model card (OmniVoice, Whisper, WavLM)
│   └── data_card.md               # Data card (Lahaja, IndicVoices-R)
├── notebooks/
│   └── colab_run.ipynb            # Google Colab execution runner
├── scripts/                       # Utilities for audio auditing and evaluation
├── tests/                         # Pytest test suite (mocked models, zero-GPU CI)
└── src/meeseks/
    ├── __init__.py
    ├── cli.py                     # Command-line interface dispatcher
    ├── config.py                  # Dataclass configuration loader
    ├── pipeline.py                # High-level pipeline coordinator
    ├── report.py                  # Markdown & JSON run report generation
    ├── io/
    │   ├── inputs.py              # Sentence and reference voice readers
    │   └── manifest.py            # PS 5.2 records builder and validator
    ├── text/
    │   ├── rules.py               # PS text validation rules
    │   ├── normalize.py           # Hindi normalisation, digit transliteration
    │   ├── match.py               # Key-span matching (exact & tolerant) and WER/CER
    │   ├── tts_prep.py            # Text preprocessing sent to TTS
    │   └── generation/            # OPEN SLOT: Text Generation interface
    │       ├── base.py            # TextGenerator Protocol & Sentence schema
    │       ├── registry.py        # Provider registry
    │       ├── file_provider.py   # Reader provider for static files
    │       ├── stub_provider.py   # Deterministic template generator for tests
    │       └── llm_template.py    # Template for LLM generation (Sarvam, Gemma, etc.)
    ├── voices/
    │   ├── reference.py           # Reference dataclass & CSV bank manager
    │   ├── prepare.py             # Audio conversion & reference clipper
    │   ├── bank_builder.py        # 100+ speaker bank builder from Lahaja
    │   └── assignment.py          # Deterministic, balanced speaker assignment
    ├── tts/
    │   ├── base.py                # Synthesizer Protocol
    │   └── omnivoice.py           # OmniVoice zero-shot cloning implementation
    ├── asr/
    │   ├── base.py                # ASR Protocol
    │   └── whisper.py             # Whisper large-v3 ASR implementation
    ├── audio/
    │   ├── convert.py             # ffmpeg conversions, 24 kHz WAV I/O
    │   ├── checks.py              # Tail trimming (-22 dB / 80 ms) & speaking rate
    │   └── compose.py             # Concatenation with 350 ms silence
    ├── quality/
    │   ├── keep_rule.py           # Keep/reject decision logic
    │   ├── speaker.py             # WavLM speaker-similarity verification
    │   └── qa.py                  # Sampling sheets & statistical error bounds
    └── stages/
        ├── synth.py               # Synthesis retry loop & attempt logging
        ├── align.py               # STUB: CTC forced alignment contract
        ├── translate.py           # STUB: Translation contract
        └── assemble.py            # Manifest aggregation and staging
```

---

## 6. Text Generation Slot (Open Interface)

The text generation engine is deliberately decoupled behind the `TextGenerator` protocol in [`src/meeseks/text/generation/base.py`](file:///C:/Users/naman/.gemini/antigravity/scratch/Mr-Meeseks/src/meeseks/text/generation/base.py).

- No single model is hard-coded.
- Providers are dynamically loaded through the registry (`meeseks.text.generation.registry`).
- Design Rule: Deterministic code produces facts (amounts, numbers, names, self-corrections) and Hindi number words, while candidate LLMs wrap natural grammar around them.
- To compare candidate models (Gemma 4 31B, Sarvam-30B/105B, etc.), refer to [`docs/text_generation_bakeoff.md`](file:///C:/Users/naman/.gemini/antigravity/scratch/Mr-Meeseks/docs/text_generation_bakeoff.md).

---

## 7. Testing & CI

Unit tests run entirely on CPU without requiring GPU hardware or model downloads:
```bash
pytest tests/ -v
```
Continuous Integration runs across Python 3.10, 3.11, and 3.12 via GitHub Actions.
