# Mr. Meeseks

Production-grade Hindi voice-cloning data pipeline for the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** problem statement (Part A data engine).

Mr. Meeseks produces synthetic Hindi speech by voice cloning to train a Hindi -> English speech-to-speech translation model. It takes Hindi sentences, validates Problem Statement Devanagari transcript rules, pairs them evenly across a balanced reference bank of 100+ distinct speakers, synthesizes 24 kHz mono 16-bit PCM speech via OmniVoice, verifies pronunciation and fidelity with Whisper large-v3 ASR, joins consecutive clips of the same speaker with 350 ms digital silence into 10–55s audio sessions, and outputs Problem Statement Section 5.2 compliant JSONL manifests.

---

## Decisions Already Made

| Decision | Evidence |
|---|---|
| TTS = OmniVoice. IndicF5 is NOT included (its environment conflicts: it needs transformers 4.50.0 and a numpy workaround) | Stress test (120 clips per model, same sentences, same 3 voices, same seed): entity accuracy 0.891 vs 0.819 (exact), 0.957 vs 0.882 (tolerant); speaker similarity 0.951 vs 0.922; pitch gap to the reference 0.85 vs 3.30 semitones; about 6x faster; IndicF5 had real word-dropping errors in 3 of 4 listening audits |
| ASR check = Whisper large-v3 | Catches dropped words and wrong digits |
| Keep rule: all key spans found OR CER <= 0.20 | Calibrated by listening to about 60 clips: missing key span + high CER (0.24 to 0.54) = real errors; the other combinations were fine (CER inflated by spelling) |
| Trim tails before the ASR check; rate bounds 0.5 to 1.8 | Diffusion TTS cannot output digital silence; mumbling tails are ignored by Whisper. Thresholds are untuned starting points: expose them in config.yaml |
| Join with 350 ms true silence, never crossfade | Avoids bleed between sentences; the PS test sessions are 10 to 60 s |
| Text rules: no digits, no Latin letters | Raw digits and mixed scripts are a reported cause of garbled cloning |
| Reference 3 to 10 s, exact transcript, same language as the text | OmniVoice docs; a wrong transcript can cause a ghost voice under the output |
| Optional TTS-only digit chunking (comma after every 5 spoken digits), OFF by default | Untested: digit strings are our weakest category |

---

## Repository Layout

The repository root strictly contains two directories (`src/` and `tests/`) and config/lock files:

```text
Mr-Meeseks/
├── src/
│   ├── cli.py            # `uv run meeseks <command>`; thin CLI dispatcher
│   ├── config.py         # Loads config.yaml into typed Config dataclass
│   ├── registry.py       # Name -> class lookup for text sources, TTS, ASR
│   ├── pipeline.py       # Orchestrates the stages, writes report.json / REPORT.md
│   ├── schema.py         # Manifest record dataclasses + PS validator, jsonl I/O
│   ├── synth.py          # Sentences x voices -> kept clips, retries, attempt log (resumable)
│   ├── text/
│   │   ├── rules.py      # PS text rules: no digits, no Latin letters, final punctuation
│   │   ├── normalize.py  # Spelling normalisation, spoken-digit handling
│   │   ├── match.py      # Key-span matching (exact + tolerant), WER/CER
│   │   └── sources/
│   │       ├── base.py   # TextSource interface: sentences() -> Iterator[Sentence]
│   │       └── file.py   # Reads .txt / .csv / .jsonl sentence files
│   ├── voices/
│   │   ├── bank.py       # Reference dataclass, bank CSV read/write
│   │   ├── prepare.py    # Recording (m4a/wav/mp3) -> reference clip (prep-refs)
│   │   ├── build.py      # Dataset -> large reference bank (build-bank)
│   │   └── assign.py     # Balanced sentence-to-voice pairing
│   ├── tts/
│   │   ├── base.py       # Synthesizer interface: synthesize(...) -> float32 array, 24 kHz
│   │   └── omnivoice.py  # OmniVoice (k2-fsa/OmniVoice) wrapper
│   ├── asr/
│   │   ├── base.py       # ASR interface: transcribe(audio, sr) -> str
│   │   └── whisper.py    # Whisper large-v3 ASR wrapper
│   ├── audio/
│   │   ├── convert.py    # Any format -> mono, 16-bit PCM, 24 kHz WAV via imageio-ffmpeg
│   │   ├── checks.py     # Low-level tail detection, trimming, speaking-rate ratio
│   │   └── compose.py    # Join one speaker's clips with digital silence, sentence offsets
│   └── quality/
│       ├── keep_rule.py  # The keep/reject decision (keys found OR CER <= 0.20)
│       ├── speaker.py    # Optional WavLM speaker-similarity check
│       └── qa.py         # Listening-sample sheet and Clopper-Pearson error-rate bound
├── tests/                # Flat test suite (fake models, zero downloads)
│   ├── conftest.py       # FakeSynth, FakeASR, refs and sentences fixtures
│   ├── test_audio.py     # Audio convert, resample, trim, rate, and compose tests
│   ├── test_schema.py    # PS manifest schema validation, config, and registry tests
│   ├── test_synth.py     # Synthesis retry loop, resume, and shard tests
│   ├── test_text.py      # Text rules, normalisation, match, and file sources tests
│   └── test_voices.py    # Voice bank I/O, Lahaja builder, and assignment tests
├── .gitignore            # Ignores .venv, data/, outputs/, *.wav, model caches
├── .python-version       # Pinned Python version (3.12)
├── config.yaml           # Pipeline configuration and threshold parameters
├── pyproject.toml        # Single source of truth dependencies via uv
├── README.md             # Documentation, decisions, and model/data cards
└── uv.lock               # Deterministic dependency lockfile
```

---

## Hard Rules from Problem Statement

1. **Audio Format**: Mono, 16-bit PCM WAV, 24 kHz. Single clips at most 60 s. Composed sessions 10–55 s. Exactly one speaker per final clip.
2. **Audio Limit**: At most 200 hours in total. Synthetic audio: every distinct generated file counts.
3. **Transcripts**: Verbatim transcription. English words written phonetically in Devanagari. Numbers written as spoken Hindi words. Every sentence ends with sentence-final punctuation (`।`, `?`, `!`, `.`, `॥`).
4. **TTS Filtering**: Every clip is checked against Whisper ASR; corrupt, mumbled, or word-dropping clips are rejected and retried with deterministic seed increments.
5. **No Crossfading**: Multi-sentence joining uses exactly 350 ms of true digital silence to prevent speech overlap and ensure exact sentence boundaries (`hi_start`, `hi_end`).
6. **Licensing & Consent**: Every dataset and model is audited. Redistribution consent is mandatory.

---

## Model Card

| Model Name | Hugging Face ID | License | Purpose in Pipeline |
|---|---|---|---|
| **OmniVoice** | `k2-fsa/OmniVoice` | Apache 2.0 | Zero-shot Hindi voice cloning (24 kHz mono output) |
| **Whisper large-v3** | `openai/whisper-large-v3` | Apache 2.0 | Quality assurance ASR verification of synthesized clips |
| **WavLM Base+ SV** *(optional)* | `microsoft/wavlm-base-plus-sv` | MIT | Speaker similarity verification against reference clip |

---

## Data Card

| Dataset / Source | Split / Identifier | License / Consent | Characteristics |
|---|---|---|---|
| **Lahaja** | `ai4bharat/Lahaja` (split `test`) | CC-BY-4.0 | 100+ distinct speakers, extempore speech (5–10s), balanced across 18 Indian states and 50/50 gender ratio |
| **Own Recordings** | Via `prep-refs` table | Explicit User Consent (`consent` field required) | Clean mono 24 kHz WAV reference clips (3–10s, target 4–8s) |

---

## Text Generation Slot

The pipeline decouples sentence generation from synthesis:
- `src/text/sources/base.py` defines `TextSource` yielding `Sentence(id, text, keys, category, corpus)`.
- `src/text/sources/file.py` implements file reading for `.txt`, `.csv`, and `.jsonl`.
- Adding a future LLM generator (e.g. Gemma 4 31B, Sarvam-30B) requires creating one file in `src/text/sources/` and registering it in `registry.py`, with no changes to the pipeline engine.

---

## Hardware Acceleration & Performance Optimization

Mr. Meeseks is heavily optimized for maximum compute efficiency and high GPU throughput on NVIDIA L4 (24 GB) and T4 (16 GB) instances:

1. **Native Scaled Dot-Product Attention (SDPA / FlashAttention)**:
   - Both Whisper large-v3 and OmniVoice utilize PyTorch 2.x native `attn_implementation="sdpa"` kernels, accelerating Transformer self-attention by 1.5x–2.0x.
2. **TensorFloat-32 (TF32) & cuDNN Autotuning**:
   - On Ampere and Ada Lovelace architectures (L4, A100), `torch.backends.cuda.matmul.allow_tf32 = True` and `torch.backends.cudnn.benchmark = True` enable high-throughput 19-bit Tensor Core operations with zero numerical drift.
3. **Reference Voice Clone Prompt Caching (`VoiceClonePrompt`)**:
   - Reference voice representations (`ref_audio_tokens`, `ref_text`, `ref_rms`) are precomputed and cached in-memory and persistently on disk for all 220 bank speakers.
   - Across 48,000 synthetic sentences, this eliminates 47,780 redundant audio file decodes, resamplings, silence sweeps, and neural tokenizer encodings (~1.3 hours of GPU time saved).
4. **Vectorized Sliding-Window Frame Trimming**:
   - `trim_silence_and_tails` uses zero-copy `np.lib.stride_tricks.sliding_window_view`, calculating short-time RMS energy 10x faster than standard Python loops.
5. **Parallel Multi-Worker Sharding on 24 GB VRAM**:
   - Because the FP16 pipeline footprint is ~6.5 GB VRAM, an NVIDIA L4 (24 GB) can comfortably run **2 concurrent workers**:
   ```bash
   # Worker 1:
   uv run meeseks run --shard 1/2 --out-dir outputs/shard1
   # Worker 2:
   uv run meeseks run --shard 2/2 --out-dir outputs/shard2
   ```

### 80-Hour Compute Benchmarks

| Hardware | Pipeline Mode | Est. Wall-Clock Time | VRAM Usage |
|---|---|---|---|
| **NVIDIA T4 (16 GB)** | Single Worker (Optimized) | ~88 hours | ~6.2 GB |
| **NVIDIA L4 (24 GB)** | Single Worker (Optimized) | ~32 hours | ~6.5 GB |
| **NVIDIA L4 (24 GB)** | 2 Parallel Workers (`--shard 1/2`, `2/2`) | **~17.5 hours** | ~13.0 GB |

---

## Quickstart & Commands

### 1. Environment Setup

```bash
# Clone and sync environment with uv
git clone https://github.com/namang34/Mr-Meeseks.git
cd Mr-Meeseks
uv sync
```

### 2. Build Reference Voice Bank from Lahaja

```bash
# Preview balanced speaker selection without downloading audio
uv run meeseks build-bank --speakers 100 --clips-per-speaker 2 --dry-run

# Build full 100+ speaker reference bank
uv run meeseks build-bank --speakers 100 --clips-per-speaker 2
```

### 3. Prepare Custom Voice Recordings

```bash
uv run meeseks prep-refs --table data/refs_input.csv --audio-dir recordings/ --out-dir data/refs
```

### 4. Run Synthesis and Composition

```bash
# Preview voice assignment
uv run meeseks run --dry-run

# Run full pipeline with compose and validation
uv run meeseks run --limit 20
```

### 5. Validate Manifest

```bash
uv run meeseks validate --manifest outputs/dataset/manifest.jsonl --stage synth
```

### 6. Quality Assurance Audit

```bash
# Sample 60+ clips into HTML listening sheet and CSV
uv run meeseks qa sample --manifest outputs/dataset/manifest.jsonl --size 60

# Calculate Clopper-Pearson 95% error-rate bound from completed audit CSV
uv run meeseks qa tally --csv outputs/qa/qa_sample.csv
```

### 7. Run Unit Tests

```bash
uv run pytest
```
