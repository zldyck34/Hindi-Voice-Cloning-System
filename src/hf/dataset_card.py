"""README of the exported dataset. The header tells the Hugging Face viewer the column types."""

README_TEMPLATE = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: metadata.csv
dataset_info:
  features:
  - name: audio
    dtype: audio
  - name: file_name
    dtype: string
  - name: id
    dtype: string
  - name: seedid
    dtype: string
  - name: reference_id
    dtype: string
  - name: speaker_id
    dtype: string
  - name: text
    dtype: string
  - name: en_text
    dtype: string
  - name: category
    dtype: string
  - name: cer
    dtype: float32
  - name: wer
    dtype: float32
  - name: asr_text
    dtype: string
  - name: keys_total
    dtype: int32
  - name: keys_found
    dtype: int32
  - name: key_accuracy
    dtype: float32
  - name: speaker_similarity
    dtype: float32
  - name: speaking_rate_ratio
    dtype: float32
  - name: gen_cps
    dtype: float32
  - name: ref_cps
    dtype: float32
  - name: duration
    dtype: float32
  - name: snr_db
    dtype: float32
  - name: rms_db
    dtype: float32
  - name: peak_db
    dtype: float32
  - name: clipping_ratio
    dtype: float32
  - name: sample_rate
    dtype: int32
  - name: channels
    dtype: int32
  - name: bit_depth
    dtype: int32
  - name: gen_sec
    dtype: float32
  - name: rtf
    dtype: float32
  - name: attempts
    dtype: int32
  - name: first_try
    dtype: bool
  - name: status
    dtype: string
  - name: filter_reason
    dtype: string
  - name: tts_model
    dtype: string
  - name: seed
    dtype: string
task_categories:
- text-to-speech
- automatic-speech-recognition
language:
- hi
tags:
- audio
- speech
- hindi
- voice-cloning
- speech-to-speech-translation
- sarvam-ai
- inter-iit
size_categories:
- 1K<n<100K
---

# Hindi Voice-Cloned Speech Dataset

This repository contains verified, high-fidelity synthetic conversational Hindi speech created using zero-shot voice cloning.
All recordings adhere strictly to the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** Section 5.2 guidelines and Part A Repository Specification:
- **Audio Format**: Mono 16-bit PCM WAV at 24,000 Hz.
- **Transcript Format**: 100% Devanagari script (0 Latin characters, 0 Arabic digits, valid terminal punctuation).
- **Inter-Sentence Gaps**: Exactly 350 ms of digital silence without crossfade.

### Dataset Structure
- `audio/synthetic/`: Sequentially ordered WAV audio clips (`rec-vc-000001.wav`, `rec-vc-000002.wav`, ...).
- `metadata.csv`: Hugging Face Audio viewer compatible index with comprehensive, non-redundant voice cloning metrics across phonetic accuracy, speaker similarity, prosody, audio DSP, and inference latency.
- `seed_texts/`: Contains `seed_texts.csv` with strictly `seedid` and `text` columns.
- `reference_audio/`: Reference audio samples used for zero-shot voice cloning (`synthetic_voice_refs/`).
- `manifest.jsonl`: Clean official Section 5.2 JSON Lines training manifest.
- `provenance/`: Traceability registries (`corpus_registry.jsonl`, `source_registry.jsonl`, `speaker_registry.jsonl`, `generation_registry.jsonl`, `artifact_hashes.csv`).
"""
