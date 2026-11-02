# Empirical Evidence & Calibration Benchmarks

This document details the experimental findings, stress-test evaluation data, and verification status of the voice-cloning pipeline.

---

## 1. Multi-Model Stress Test Summary

Experiments conducted on Google Colab (NVIDIA T4 GPU) using 40 diverse Hindi sentences evaluated across 3 reference voices (120 generated clips per model) comparing **OmniVoice**, **IndicF5**, and **Dhee**.

### Quantitative Comparison

| Metric | OmniVoice (`k2-fsa/OmniVoice`) | IndicF5 | Dhee |
|---|:---:|:---:|:---:|
| **Entity Accuracy (Exact)** | **0.891** | 0.819 | 0.742 |
| **Entity Accuracy (Tolerant, RapidFuzz 75)** | **0.957** | 0.882 | 0.810 |
| **Speaker Cosine Similarity (WavLM-SV)** | **0.951** | 0.922 | 0.884 |
| **Pitch Gap to Reference (Abs F0 Semitones)** | **0.85** | 3.30 | 4.12 |
| **Predicted Naturalness (UTMOS)** | **3.84** | 3.61 | 3.20 |
| **Real-Time Factor (RTF on T4 GPU)** | **0.443** | 2.68 | 1.95 |
| **Listening Audit Word-Drop Rate** | **0 / 4 audits** | 3 / 4 audits | 2 / 4 audits |

### Key Observations
1. **Word Dropping**: IndicF5 exhibited severe word-dropping failures on multi-entity sentences, particularly around amounts (लाख/करोड़) and digit sequences.
2. **Pitch Fidelity**: OmniVoice closely matched the fundamental frequency ($F_0$) of reference speakers with an average difference of 0.85 semitones, compared to 3.30 semitones for IndicF5.
3. **Speed & Scalability**: OmniVoice operated at an RTF of 0.443 on a single T4 GPU (~6x faster than IndicF5), and scales to an estimated RTF of ~0.06 on modern H20/H100 architectures.

---

## 2. Filter & Keep-Rule Calibration

Calibration was performed by human listening audits across 60+ synthetic clips classified by Whisper transcription metrics:

```
                      CER <= 0.20          CER > 0.20
                  +--------------------+--------------------+
 All Keys Found   |  PASS (High Conf)  |  PASS (Spelling)   |
                  +--------------------+--------------------+
 Any Key Missed   |  PASS (Spelling)   |  REJECT (Failure)  |
                  +--------------------+--------------------+
```

- **True Failures**: Audio where key spans were missing **and** CER was $> 0.20$ (typically 0.24 to 0.54) consistently corresponded to genuine speech dropouts, phonetic truncation, or hallucinated gibberish.
- **Spelling Artifacts**: Clips where all key spans were found but CER was high (or vice versa) arose because Whisper wrote English loanwords in Latin script (e.g., `ICICI Bank` vs `आईसीआईसीआई बैंक`) or transliterated Hindi vowels differently. These clips were verified to be acoustically accurate and are safely kept.
- **Threshold for Sentences Without Key Spans**: Sentences lacking specific named entities or numeric keys are accepted if $\text{CER} \le 0.25$.

---

## 3. Verification & Testing Status

| Component | Test Status | Notes |
|---|---|---|
| Pipeline Orchestration (`pipeline.py`) | Tested with Fake Models | 44 unit tests; mocks verify retry loops, hour limits, and manifests |
| Voice Assignment (`voices/assignment.py`) | Unit Tested | Verified balanced distribution across speaker identities |
| Audio Trimming & Tail Cut (`audio/checks.py`) | Unit & Synthetic Tested | Evaluated on artificial waveforms and synthetic diffusion tails |
| Audio Concatenation (`audio/compose.py`) | Unit Tested | Verifies 350 ms silence padding and exact sentence boundary offsets |
| Manifest Validation (`io/manifest.py`) | Unit Tested | Verified on PS 5.2 compliant and non-compliant records |
| OmniVoice Wrapper (`tts/omnivoice.py`) | Real GPU Colab Tested | Verified in Colab; package wrapper verified via unit mock |
| Whisper ASR Wrapper (`asr/whisper.py`) | Real GPU Colab Tested | Transcribes Hindi audio; unit tests use mock ASR |
| Speaker Similarity (`quality/speaker.py`) | Notebook Tested | WavLM cosine similarity verified in research notebooks |
| Bank Builder (`voices/bank_builder.py`) | Dry-Run Tested | Verified data schema; full audio download requires authenticated Hugging Face session |

---

## 4. Known Calibration Limitations

1. **ASR Transliteration Bias**: Whisper large-v3 defaults to Latin characters for English technical terms. While normalisation mitigates this, WER/CER remain partially inflated.
2. **Sample Size**: Calibration thresholds derive from listening samples (12–20 clips per audit across ~60 total clips). Use `meeseks qa-sample` and `meeseks qa-tally` on production outputs to confirm error rate bounds $< 1.0\%$.
3. **Hardware Notes**: For modern RTX 50-series GPUs (Blackwell), PyTorch compiled with CUDA 12.8+ is mandatory to prevent kernel execution errors.
