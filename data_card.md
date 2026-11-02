# Data Card: Mr. Meeseks Training Dataset & Reference Voices

## 1. Dataset Summary
This data card documents the datasets and audio assets used for reference voice banks and synthetic audio generation within the **Mr. Meeseks** pipeline.

---

## 2. Reference Voice Datasets

### A. AI4Bharat Lahaja (`ai4bharat/Lahaja`)
- **Source**: Hugging Face Hub (`ai4bharat/Lahaja`, `test` split).
- **Scale**: 6,152 audio clips across 132 speakers spanning 18 Indian states.
- **License**: Creative Commons Attribution-NonCommercial (CC-BY-NC 4.0).
- **Consent & Rights**: Released by AI4Bharat for public research and benchmarking; terms accepted via Hugging Face gating.
- **Selection Criteria**:
  - Scenario: Extempore speech only (`scenario == 'extempore'`).
  - Duration: 5 to 10 seconds.
  - Transcript: Verbatim transcript with tag tokens removed, Devanagari script only (no digits, no Latin script).
  - Speaker Diversity: Round-robin sampling across `(gender, native_state)` pairs to ensure geographical and demographic balance.
  - No Trimming or Loudness Alteration: Preserves acoustic authenticity of reference samples.

### B. User-Contributed Audio Recordings
- **Source**: Directly recorded audio clips (`.wav`, `.m4a`, `.mp3`) processed via `meeseks prep-ref` or `meeseks prep-refs`.
- **Consent Requirement**: Mandatory `consent` parameter stored in metadata (e.g. `self` or explicit written permission). Commands fail without explicit consent flags.

---

## 3. Generated Synthetic Dataset

- **Target Audio Specifications**:
  - Channels: Mono (1 channel).
  - Bit Depth: 16-bit Linear PCM.
  - Sample Rate: 24,000 Hz.
  - Maximum Clip Duration: $\le 60$ seconds (composed into 10–55s continuous segments with 350 ms true silence).
  - Audio Format: Standard WAV.
- **Transcript Format**:
  - Script: Verbatim spoken Hindi in Devanagari.
  - Loanwords: English terms transliterated into Devanagari (zero Latin script).
  - Numeric Entities: Spelled out entirely in spoken Hindi words (zero digits).
  - Punctuation: Every sentence terminates with punctuation (`।`, `?`, `!`, `.`, `॥`).
- **Volume & Diversity Cap**:
  - Target output: Up to 100 hours of final audio (capped at 96 hours synthetic generation to allow for silence joins).
  - Voice Distribution: Balanced so no individual reference speaker exceeds ~2% of the total dataset duration.

---

## 4. Manifest Schema (PS Section 5.2 Compliant)
Each record in `manifest.jsonl` follows:
```json
{
  "id": "rec-s001-spk01",
  "audio": "audio/rec-s001-spk01.wav",
  "duration": 18.450,
  "speaker_id": "spk01",
  "source": {
    "corpus": "synthetic-llm",
    "source_file": "audio/rec-s001-spk01.wav",
    "start": 0.0,
    "end": 18.450,
    "synthetic": true,
    "model": "omnivoice:k2-fsa/OmniVoice",
    "voice": "spk01"
  },
  "sentences": [
    {
      "hi_text": "मैंने पाँच लाख नहीं, तीन लाख रुपये जमा किए।",
      "hi_start": 0.0,
      "hi_end": 18.450,
      "en_text": "",
      "en_alt": []
    }
  ],
  "hi_words": [],
  "translation_method": ""
}
```
*Note: `hi_start`/`hi_end`, `hi_words`, and `en_text` are populated during the subsequent alignment and translation stages.*
