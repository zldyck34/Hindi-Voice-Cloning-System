# Architecture & Engineering Decisions

This document records the architectural and engineering decisions made for the **Mr. Meeseks** Hindi voice-cloning pipeline, along with the empirical evidence supporting each choice.

---

## Decision Log

| Decision | Chosen Solution | Rationale & Evidence |
|---|---|---|
| **TTS Model** | **OmniVoice** (`k2-fsa/OmniVoice`) | In 120-clip stress test per model on identical Hindi sentences & 3 voices: entity accuracy was 0.891 (exact) and 0.957 (tolerant) vs 0.819 and 0.882 for IndicF5; speaker similarity (WavLM) was 0.951 vs 0.922; pitch difference was 0.85 semitones vs 3.30 semitones; OmniVoice was ~6x faster. IndicF5 suffered dropped-word errors in 3 out of 4 listening audits. |
| **TTS Architecture** | Modular `Synthesizer` protocol | Keeps OmniVoice behind a clean interface so other engines can be tested later without breaking the pipeline. |
| **Exclusion of IndicF5** | Not packaged in core dependencies | Requires pinned `transformers==4.50.0` and numpy workarounds incompatible with OmniVoice and modern PyTorch. |
| **ASR Verification Model** | **Whisper large-v3** (`openai/whisper-large-v3`) | Catches hallucinated words, dropped tokens, and mangled entities. Since Whisper writes English words in Latin script and Hindi with spelling variations, matching is paired with normalisation and entity checks. |
| **Keep / Filter Rule** | Key entity presence OR CER $\le 0.20$ (CER $\le 0.25$ without keys) | Calibrated across 60+ listened audio clips: clips missing key entities with high CER were true dropped-word failures (CER 0.24 to 0.54); clips with all entities or missing an entity with low CER were accurate speech with spelling variations in Whisper. |
| **Fuzzy Matching Scope** | RapidFuzz similarity $\ge 75$ for names/brands only | Tolerant matching prevents false rejections on arbitrary transliterations of names/brands (e.g., सिद्धार्थ vs सिधार्थ). Strictly prohibited for numbers, amounts (लाख, करोड़), negations (नहीं, मत), days, and months. False acceptance rate is ~0.08%. |
| **Tail Trimming** | Trim at -22 dB relative to speech peak with 80 ms margin **BEFORE ASR check** | Diffusion TTS cannot produce true digital silence; trailing breath or noise confuses downstream aligners or masks dropped sentence endings. Trimming before ASR ensures any truncated sentence fails verification. |
| **Pace / Rate Guard** | Reject if speaking rate is outside $[0.5, 1.8]\times$ reference rate | Prevents unnatural rushing or stalling in cloned speech. |
| **Multi-sentence Composition** | Join sentences of one speaker into 10–55s clips with 350 ms digital silence | Matches test session requirements (10–60s clips); true silence avoids crossfade artifacts and guarantees exact sentence timestamp boundaries (`hi_start`, `hi_end`). |
| **Text Normalisation Rules** | Devanagari only: no raw digits, no Latin letters, terminal punctuation required | Raw digits and mixed Latin/Devanagari text provoke hallucinations and stuttering in cloning models. Numbers and acronyms must be rendered as spoken words. |
| **Reference Clip Criteria** | 3 to 10 seconds (optimal sweet spot 4 to 8s), verbatim transcript, Devanagari only, recorded consent | Under 3s produces hollow timbre; over 10s slows generation without quality gain. Inaccurate transcripts cause "ghost voices". Consent is strictly enforced. |
| **Balanced Pairing** | Round-robin assignment balanced by speaker identity | Guarantees every speaker gets equal representation, preventing overfitting to any single voice. |
