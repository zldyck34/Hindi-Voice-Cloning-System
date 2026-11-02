# HANDOFF: build "Mr. Meeseks", a modular Hindi voice-cloning data pipeline

Paste this whole file as the first prompt. Attach `s2st_data_pipeline.zip`: it is a **working reference implementation**
(44 passing unit tests) to restructure and extend, not to rewrite from scratch. Keep its behaviour; change the layout.

---

## 0. What I want you to do

1. Create a **private GitHub repository** for this project. The display name is **Mr. Meeseks**. GitHub does not allow spaces in
   repository names, so create it as `Mr-Meeseks` (keep "Mr. Meeseks" as the title in the README):
   `gh repo create Mr-Meeseks --private --source=. --remote=origin --push` (I will run `gh auth login` first; if you are not
   authenticated, stop and tell me).
2. Take the attached code and turn it into a **modular repo: one concern per `.py` file, grouped in folders** (layout in section 3).
3. Leave a **clean, documented slot for the text-generation model**. I have **not decided** which model to use. Do not pick one.
4. Build a **large, varied reference-voice bank** so the cloned output does not overfit on, or sound like, a handful of voices
   (section 6).
5. Keep every existing test passing, add tests for what you add, and set up CI.

Work in small commits (conventional commit messages). Never commit audio, datasets, model weights, or secrets.

---

## 1. Context (why this exists)

This is the **Part A data engine** for the Inter IIT Tech Meet 15.0 Sarvam problem statement: real-time **Hindi to English
speech-to-speech translation**. The source is Hindi speech freely mixed with English; the target is English speech.
Before the mid-term we must deliver a **training dataset**; after it, a base model is fine-tuned on that dataset only.

Each dataset record needs: Hindi audio, a verbatim Hindi transcript, Hindi word-level timestamps, sentence-level English
translations. This repo produces the **synthetic Hindi audio and its transcripts**, with alignment and translation as later stages.

### Hard rules from the problem statement (must hold in the output)
- Audio: **mono, 16-bit PCM WAV, 24 kHz**; clips **at most 60 s**; **one speaker per clip**.
- **At most 200 hours** of Hindi audio in total. Synthetic audio: **every distinct generated file counts**, including the same
  text in another voice. Augmented copies do not count (augmentation happens at training time).
- Transcript: exactly what was said ("transcribed as spoken": fillers, repetitions allowed); **English words written in
  Devanagari**, no bracketed Latin forms; **numbers written as spoken words**; every sentence ends with sentence-final punctuation.
- TTS output **must be checked, and bad output filtered or regenerated** (it can mispronounce names and numbers, skip or repeat words).
- Content the test audio contains: names, places, organisations, amounts (rupees, lakh, crore), numbers, dates, times, phone and
  account numbers, products, negations, conditions, self-corrections; background noise and telephone audio occur.
- Real recordings only from datasets whose licence allows redistribution. **Licence and consent compliance is our responsibility;**
  declare every model and dataset in `model_card.md` and `data_card.md`.
- The pipeline must be **reproducible**: rebuild every record from archived inputs; archive seeds, versions, transcripts, outputs.
- Manifest: one JSON per line (PS section 5.2), fields `id, audio, duration, speaker_id, source{corpus, source_file, start, end,
  synthetic, model, voice}, sentences[{hi_text, hi_start, hi_end, en_text, en_alt}], hi_words[{w, start, end}],
  translation_method`. No `source` field may be empty. Word times ordered, non-negative, inside the clip.

---

## 2. Decisions already made (with the evidence; do not reverse without new evidence)

| Decision | Evidence |
|---|---|
| **TTS: OmniVoice** (`k2-fsa/OmniVoice`), zero-shot cloning from a reference clip + its exact transcript | Stress test, 120 clips per model, same sentences, same 3 voices, same seed. Entity accuracy (required names, numbers, negations found) 0.891 vs 0.819 for IndicF5 (exact), 0.957 vs 0.882 (tolerant); speaker similarity 0.951 vs 0.922; pitch gap to the reference 0.85 vs 3.30 semitones; about 6x faster; IndicF5 produced real word-dropping errors in 3 of 4 listening audits |
| **IndicF5 is NOT in this repo** | Needs `transformers==4.50.0` and a numpy workaround that conflict with OmniVoice. Keep the TTS behind an interface so another model can be added later |
| **Check with Whisper large-v3** (Hindi) | Needed to catch dropped words and wrong digits. It writes English words in Latin letters and spells Hindi differently from the text, so matching is spelling-tolerant (below) |
| **Keep rule:** keep a clip if **every key span is found OR CER <= 0.20**; sentences with no key spans: CER <= 0.25; otherwise reject and regenerate with a new seed | Calibrated by listening to about 60 clips in 5 groups: clips with a missing key span AND high CER were real errors (CER 0.24 to 0.54); clips with a missing key span but low CER, or all key spans but high CER, were fine (CER inflated by spelling differences) |
| **Tolerant matching** (`rapidfuzz` similarity 75) for names and brands only; **never** for negations, number words, amounts, days, months | Tested: wrong amount, dropped "nahin", wrong digit, wrong bank all still fail; fuzzy false accepts about 0.08% on cross-sentence tests |
| **Trim low-level tails at -22 dB (relative to speech) with an 80 ms margin BEFORE the ASR check**; reject if speaking rate is outside 0.5 to 1.8 times the reference's | Diffusion TTS cannot output digital silence, so clips can end in breathing or mumbling that Whisper ignores. Trimming before the check means a clip that loses a real word fails the check. Thresholds are untuned starting points |
| **Join sentences of one speaker into 10-55 s clips with 350 ms of true digital silence** (never a crossfade) | Test sessions are 10 to 60 s; the join also gives exact sentence timings |
| Text rules: **no digits, no Latin letters**, final punctuation; numbers and acronyms spelled out in Devanagari | Raw digits and mixed scripts are a reported cause of garbled cloning |
| References: **3 to 10 s allowed, aim 4 to 8 s**, exact transcript, same language as the text, consent recorded | OmniVoice docs say 3 to 10 s; a wrong transcript can cause a "ghost voice" speaking under the output |
| Do not change the TTS speed parameter | Reported to squeeze duration and drop words |

---

## 3. Target repository layout

Restructure `src/s2st_data/` (flat) into a package `src/meeseks/` with subpackages. One concern per file. The "from" column
tells you where the existing, tested code is.

```
Mr-Meeseks/
├── README.md                      # title "Mr. Meeseks"; setup, commands, the pipeline diagram
├── HANDOFF.md                     # this file
├── pyproject.toml  requirements.txt  .gitignore  .github/workflows/ci.yml
├── config/default.json            # every setting with its default (from config.py)
├── data/                          # tiny examples only (sentences.example.*, refs_input.example.csv); real data is gitignored
├── docs/  decisions.md  evidence.md  model_card.md  data_card.md   # seed from section 2 and 9
├── notebooks/colab_run.ipynb      # inputs + run (from s2st_run.ipynb)
├── scripts/                       # helper scripts (audit audio, calibration)
├── tests/                         # mirror the package layout
└── src/meeseks/
    ├── cli.py                     # thin: parses arguments, calls the stages        (from cli.py)
    ├── config.py                  # Config dataclass, JSON loading                  (from config.py)
    ├── pipeline.py                # orchestrates stages, writes the report          (from pipeline.py)
    ├── report.py                  # REPORT.md / report.json                         (split out of pipeline.py)
    ├── io/
    │   ├── inputs.py              # read sentences (txt, csv, jsonl), reference tables      (inputs.py)
    │   └── manifest.py            # PS 5.2 records, validator, jsonl helpers                 (manifest.py)
    ├── text/
    │   ├── rules.py               # PS text rules (no digits/Latin, punctuation)             (manifest.text_issues)
    │   ├── normalize.py           # spelling normalisation, digit words                      (textcheck.norm...)
    │   ├── match.py               # key-span matching (exact + tolerant), WER/CER            (textcheck.py)
    │   ├── tts_prep.py            # text sent to the TTS only (digit chunking, off by default) (textprep.py)
    │   └── generation/            # <-- OPEN SLOT, see section 5
    │       ├── base.py  registry.py  file_provider.py  stub_provider.py
    ├── voices/
    │   ├── reference.py           # Reference dataclass, bank CSV read/write                 (refs.py)
    │   ├── prepare.py             # recording -> reference clip (prep-ref, prep-refs)        (refs.py, cli)
    │   ├── bank_builder.py        # large bank from a dataset                                (bank_builder.py)
    │   └── assignment.py          # balanced sentence-to-voice pairing                       (synth_stage.assign_voices)
    ├── tts/
    │   ├── base.py                # Synthesizer protocol
    │   └── omnivoice.py           #                                                          (tts.py)
    ├── asr/
    │   ├── base.py                # ASR protocol
    │   └── whisper.py             #                                                          (asr.py)
    ├── audio/
    │   ├── convert.py             # ffmpeg conversion, read/write wav, resample              (audio_utils.py)
    │   ├── checks.py              # tail report, trimming, speaking-rate ratio               (audio_checks.py)
    │   └── compose.py             # join clips with digital silence, sentence timings        (compose.py)
    ├── quality/
    │   ├── keep_rule.py           # the keep/reject decision                                 (filter.py)
    │   ├── speaker.py             # optional WavLM speaker-similarity check                  (speaker.py)
    │   └── qa.py                  # listening-sample sheet and error-rate bound              (qa.py)
    └── stages/
        ├── synth.py               # sentences x voices -> kept clips, retries, attempt log   (synth_stage.py)
        ├── align.py               # word alignment: STUB with contract                       (stages.py)
        ├── translate.py           # translation: STUB with contract                          (stages.py)
        └── assemble.py            # final manifest assembly / validation entry
```

Rules for the refactor: no behaviour change; keep public function names and signatures where tests use them (or update the
tests in the same commit); heavy imports (torch, transformers, omnivoice, datasets) stay **lazy** so unit tests need no GPU;
each model sits behind a small protocol (`Synthesizer.synthesize(text, ref_wav, ref_text, seed) -> float32 array at 24 kHz`,
`ASR.transcribe(y, sr) -> str`) so it can be swapped by config.

---

## 4. Pipeline (data flow)

```
[text generation: OPEN SLOT] -> sentences.jsonl {id, text, keys, category, corpus}
        |                                  reference bank (many speakers) <- build-bank / prep-refs
        v                                              |
   text rules check (skip + list invalid)             v
        |------------> balanced pairing: every PERSON gets an equal share
                              |
                              v
        per pair, up to max_attempts (new seed each): OmniVoice -> trim tails -> pace check -> Whisper check -> keep rule
                              |   rejected audio -> rejected/ (outside the dataset); every attempt -> attempts.jsonl
                              v
                  compose: join one speaker's sentences into 10-55 s clips (350 ms true silence)
                              v
        [align_words: STUB]  [translate: STUB]   -> validate (stage=final) -> dataset/ + report
```

Outputs per run: `dataset/manifest.jsonl` + `dataset/audio/`, `REPORT.md`, `report.json`, `attempts.jsonl`, `failed.jsonl`,
`invalid_sentences.jsonl`, `rejected/`, `run_info.json` (config, library versions). Runs must be **resumable**.

---

## 5. Text generation: leave the slot open (do NOT choose a model)

I have not decided between candidates (open-weight Gemma 4 31B, Sarvam-30B or 105B, others; Sarvam credits allow the API).
Build the **interface, registry and tests**, plus two working providers, and document how to add a third.

- `text/generation/base.py`: `TextGenerator` protocol: `generate(n: int, seed: int, categories: list[str] | None) -> Iterator[Sentence]`
  where `Sentence = {id, text, keys, category, corpus}`. `corpus` names the source (for example `llm:<model>`), which goes into the
  manifest's `source.corpus`.
- `registry.py`: providers registered by name; config `text_generator: {"provider": "file", ...}`; unknown provider = clear error.
- `file_provider.py`: reads an existing sentences file (this is what the pipeline uses today).
- `stub_provider.py`: deterministic templates for tests.
- A documented **template** for an LLM provider (API or local) with no model hard-coded; model name, endpoint and key come from
  config and environment variables (`SARVAM_API_KEY`, `HF_TOKEN`), never from code.
- **Design rule for any LLM provider (already decided):** **code picks the facts** (amounts, digit strings, dates, names, which
  negation or self-correction to use) and the LLM only writes a natural sentence around them. LLMs are unreliable at reproducing
  exact numbers. Numbers are converted to Hindi words **by deterministic code** (verify lakh/crore handling), the `keys` list is
  produced by the code, and every generated sentence must pass `text/rules.py`, be de-duplicated, and have its key spans present.
- Category list to cover (PS section 4): organisation names (long, foreign-origin), places, amounts (thousand/lakh/crore), digit
  strings (phone, account, OTP), dates and times, products, person names, negations, conditions, self-corrections ("not X, I mean
  Y"), code-mixed English words in Devanagari, long multi-entity sentences. A hand-written 40-sentence seed set with key spans is
  in `data/sentences.example.jsonl`.
- Add `docs/text_generation_bakeoff.md`: how to compare candidate models later (50 sentences each, same prompt; score by:
  natural spoken Hindi, English words in Devanagari, numbers as words, entity variety, no repeated openings, and the share that
  pass the validators without edits).
- The PS transcript style allows fillers and repetitions; whether OmniVoice speaks disfluent text well is **untested**: make
  disfluency an optional category, off by default.

---

## 6. The large reference bank (explicit requirement)

Goal: stop the output from overfitting to, or sounding like, a few voices. The current example bank has only 12 voices; 100 hours
from 12 voices is about 8 hours per voice. Required:

- **At least 100 distinct speakers** (target 100 to 130) from **Lahaja** (`ai4bharat/Lahaja`, split `test`; 6,152 clips,
  132 speakers, 18 states; gated: accept terms on Hugging Face and log in), **1 to 2 clips per speaker**.
  Columns: `audio_filepath, text, lang, verbatim, normalized, duration, scenario, fname, native_language, gender, age_group,
  native_state, native_district, sp_id`.
- Selection (already implemented in `bank_builder.py`, keep it): extempore speech, **5 to 10 s**, transcript = `verbatim` with
  `[tags]` stripped, **Devanagari only** (reject Latin letters, digits, brackets), and equal to the plain `text` (nothing
  normalised away). Speakers are chosen **round-robin over (gender, state) groups** so the bank is balanced. Clips of one
  speaker must have different texts. Reference transcripts come from the dataset, **never from Whisper**.
- Clips are written as mono 16-bit 24 kHz WAV (no trimming or loudness change, which matches the references we listened to).
- Bank CSV columns: `id, speaker, file, text, text_source, language, gender, native_language, state, district, source, consent,
  duration, notes`. `speaker` = the person (labels like `lah007`); the manifest's `speaker_id` is the person. Record the dataset
  licence in `consent` and `source`; **check the licence allows cloning**; list it in `data_card.md`.
- **Balance by person by default** (`--balance-by speaker`), so every person gets an equal share and one voice never exceeds
  about 2% of the output.
- A bank-quality audit to add: run Whisper on each reference and compare with its dataset transcript; flag references with CER
  above 0.30 for manual review; drop duplicates; report the bank's gender, state and duration statistics. Optional second
  source (IndicVoices-R Hindi, 399 speakers; the preset exists; the dataset is large: check terms and size first).
- `meeseks build-bank --speakers 100 --clips-per-speaker 2 --dry-run` must print who would be chosen before anything is written.
- Own recordings (m4a, wav, mp3) go through `prep-refs` (table of file, exact text, **consent required**, gender, language...).

---

## 7. Scale (the goal is up to 100 hours of final audio)

Measured in the stress test on a Colab T4: average clip 7.7 s; OmniVoice real-time factor 0.443 (generation time per second of
audio). So **100 hours is about 47,000 single-sentence clips**, about 17 GB per copy (24 kHz, 16-bit), more with the joined
copy. On a free T4 that is weeks; on one H100 (the paper reports a factor of about 0.06 on an H20 GPU) roughly 10 to 20 GPU
hours including the ASR check. Joining adds about 4% (350 ms gaps), so set `max_hours` to about **96** for a 100 h result.

Needed, in priority order (none is built):
1. **Batched synthesis and batched ASR** (OmniVoice supports batching; the paper shows batch 8 about 1.4x faster than batch 1).
2. **Sharding**: `--shard i/n` so several workers or GPUs split the sentence list without overlap; merge manifests afterwards.
3. **Storage**: a free Google Drive holds 15 GB. Write to local or volume disk and push shards to a **private Hugging Face dataset
   repo** (the PS wants one); delete single-sentence clips after they are joined; keep `rejected/` small or off.
4. Optional **Modal runner** (credits arrive partly after the mid-term). It cannot be tested without my account: write it so a
   first run is easy to debug.
5. QA at size: 60 listened clips with 0 bad only proves a bad rate below about 4.9%; **about 300 clips with 0 bad proves below 1%**.
   `qa-sample` and `qa-tally` already compute the bound.

---

## 8. Stages not built yet (keep as stubs with contracts; implement when I say)

- `stages/align.py`: CTC forced alignment of the known Hindi text to the clip (English words stay in Devanagari). Fills
  `hi_words` and each sentence's `hi_start`/`hi_end`. Candidate: MMS-based `ctc-forced-aligner` (Hindi supported). Joined clips already
  have sentence offsets from `compose`; word times are still needed.
- `stages/translate.py`: fills `en_text` (numbers in words or digits, amounts keep lakh/crore, English words correct), optional
  `en_alt`, and `translation_method`. Provider-pluggable like the text generator (candidates: Sarvam-Translate, IndicTranslate2,
  an LLM). No choice made.
- `manifest.validate(stage="final")` already demands both.

---

## 9. Verification status (be honest about it in `docs/evidence.md`)

- **Tested for real (Colab T4, real models):** OmniVoice, IndicF5 and Dhee cloning on Lahaja references; the full stress test
  (40 sentences, 3 voices, 120 clips per model) scored with Whisper large-v3, WavLM speaker similarity, UTMOS; five listening audits.
- **Tested only with fake models (44 unit tests, CLI smoke tests):** everything in this package: the retry loop, trimming on
  synthetic signals, joining, manifest validation, balanced assignment, bank selection, resume, hour cap.
- **Never run with the real models inside this package:** the OmniVoice and Whisper wrappers as written, `build-bank` on the real
  Lahaja dataset, the WavLM speaker check, batching (does not exist yet), Modal.
- **First thing to do on a GPU:** `meeseks doctor`, then a 20-sentence smoke run, then fix whatever breaks. OmniVoice calls that
  worked in Colab: `OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)` and
  `model.generate(text=..., ref_audio=path, ref_text=...)`, which returns a list of arrays at 24 kHz. The `create_voice_clone_prompt`
  prompt-caching option exists in the OmniVoice docs but its use in `generate` is **unverified**: leave it off unless tested.
- Note for the RTX 50-series laptop GPU: it needs a PyTorch build for CUDA 12.8 or newer; install PyTorch first.

Known limits of the calibration: thresholds come from small samples (12 to 20 clips per audit, one listener), Whisper is the only
ASR (IndicConformer did not load: probably needs `onnx` and `onnxruntime`), and WER/CER are inflated when English words come out in
Latin letters. Treat thresholds as starting points in `config/default.json` and re-check them on real runs.

---

## 10. Definition of done for the first milestone

- [ ] Private repo `Mr-Meeseks` exists on GitHub with a sensible `.gitignore` (no audio, data, weights, secrets); README titled "Mr. Meeseks".
- [ ] Package `meeseks` in the layout of section 3; every module has a docstring; protocols for TTS, ASR and text generation.
- [ ] All existing tests ported and passing; new tests for the text-generation registry, providers and any code you add; CI runs
      `pytest` on CPU with fake models (install ffmpeg in the workflow).
- [ ] `meeseks doctor`, `check-sentences`, `build-bank --dry-run`, `prep-refs`, `run`, `compose`, `validate`, `qa-sample`, `qa-tally` work.
- [ ] Text-generation slot documented, with the `file` and `stub` providers working and **no model chosen**.
- [ ] Bank builder produces the 100-speaker bank on the real dataset (needs my HF login) with balance statistics printed.
- [ ] `docs/decisions.md`, `docs/evidence.md`, `model_card.md` and `data_card.md` templates filled from sections 2 and 9.
- [ ] Stubs for alignment and translation with their contracts, clearly marked as not implemented.

## 11. What I will supply
GitHub authentication (`gh auth login`), a Hugging Face token with the Lahaja terms accepted, GPU access, and later the Sarvam API
key. Ask me before anything irreversible (deleting data, force-pushing, making the repo public).
