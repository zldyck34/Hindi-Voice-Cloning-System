# Model Card: Mr. Meeseks Voice Cloning Pipeline

## 1. Overview
This model card documents the neural models employed in the **Mr. Meeseks** synthetic Hindi speech generation and verification pipeline for the Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation competition.

---

## 2. Models Used

### A. OmniVoice (`k2-fsa/OmniVoice`)
- **Role**: Zero-shot voice synthesis and timbre cloning from reference speech and transcript.
- **Architecture**: Diffusion transformer language model for text-to-speech with prompt conditioning.
- **Sample Rate**: Native 24,000 Hz, mono PCM 16-bit.
- **License**: Apache 2.0 / Non-commercial research terms (verify specific checkpoint licensing on Hugging Face).
- **Intended Use**: Zero-shot Hindi speech generation matching reference voice characteristics without speaker fine-tuning.
- **Limitations**: Diffusion TTS cannot emit digital silence; clip tails may contain low-amplitude breathing or acoustic artifacts (mitigated via `meeseks.audio.checks.trim_tails`).

### B. Whisper Large-v3 (`openai/whisper-large-v3`)
- **Role**: Automated Speech Recognition (ASR) checking and entity validation.
- **Architecture**: Transformer encoder-decoder trained on 5M+ hours of multilingual and multitask audio.
- **Language**: Hindi (`hi`).
- **License**: MIT License.
- **Intended Use**: Transcribing generated audio to compute Word Error Rate (WER), Character Error Rate (CER), and verify presence of mandatory key entities.
- **Limitations**: Frequently transliterates English loanwords into Latin script rather than Devanagari (accounted for by spelling normalisation in `meeseks.text.match`).

### C. WavLM-SV (`microsoft/wavlm-base-plus-sv`)
- **Role**: Speaker similarity verification via acoustic x-vector embeddings.
- **Architecture**: WavLM Base+ model fine-tuned for speaker verification (TDNN x-vector head).
- **License**: MIT License.
- **Intended Use**: Measuring cosine similarity between reference speaker embeddings and cloned synthetic output embeddings.

### D. Text Generation Model (Open Slot)
- **Role**: Generating diverse conversational Hindi sentences embedding specified factual entities.
- **Status**: Open slot behind `meeseks.text.generation.base.TextGenerator` protocol.
- **Candidate Models**: Gemma 4 31B, Sarvam-30B, Sarvam-105B.

---

## 3. Ethical Considerations & Consent
Voice cloning models possess the capability to reproduce human vocal identity. In compliance with competition guidelines:
- Synthetic audio is generated exclusively from reference voices with documented consent.
- Reference clips originate from redistributable research datasets (e.g., Lahaja) or recordings with signed consent.
- Every record tracks model name, version, seed, and reference identity for complete auditability.
