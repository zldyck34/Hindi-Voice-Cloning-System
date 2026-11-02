# Candidate Text-Generation Model Evaluation ("Bake-Off")

This document defines the standardised protocol for evaluating and selecting an LLM provider for the synthetic Hindi text-generation stage.

---

## 1. Candidate Models Under Consideration
- **Gemma 4 31B** (open-weights)
- **Sarvam-30B / Sarvam-105B** (via Sarvam API credits or hosted endpoints)
- **Other open/commercial Hindi-capable LLMs**

> [!IMPORTANT]
> **No model is hardcoded in the codebase.** The pipeline provides an open `TextGenerator` interface (`meeseks.text.generation.base.TextGenerator`). Code deterministically generates entities and facts; the model only produces natural conversational grammar around those facts.

---

## 2. Mandatory Architectural Design Rule

LLMs are notoriously unreliable at arithmetic and exact digit reproduction. Therefore:
1. **Code selects the facts**: Exact amounts, phone/account numbers, dates, times, foreign organisation names, and self-correction structures are generated programmatically.
2. **Deterministic number-to-word conversion**: All digits and currency values are converted to spoken Hindi words by deterministic code before prompting (including rigorous handling of हजार, लाख, करोड़).
3. **The LLM provides natural phrasing**: The model's sole job is to formulate fluent, natural conversational Hindi embedding the provided facts verbatim.
4. **Key spans tracked deterministically**: The `keys` list for each sentence is produced by the facts generator, never by the LLM.

---

## 3. Bake-Off Evaluation Protocol

### Test Set
Generate a benchmark batch of **50 candidate sentences** across each model using identical seeds and prompts covering all required categories:
- Organisation names (long, foreign-origin)
- Geographical locations & landmarks
- Currency amounts (हजार, लाख, करोड़)
- Digit sequences (phone numbers, account numbers, OTPs)
- Dates, days of the week, and times
- Commercial product names
- Person names (multi-regional Indian names)
- Negation patterns (नहीं, मत)
- Conditional statements (अगर ... तो ...)
- Self-corrections ("नहीं X, मेरा मतलब Y" / "X नहीं, बल्कि Y")
- Code-mixed English terminology written in Devanagari
- Complex multi-entity sentences

### Scoring Criteria (Scored 1 to 5)

| Metric | Description | Target |
|---|---|:---:|
| **Devanagari Strictness** | Zero Latin characters; all English words correctly transliterated into Devanagari | 100% |
| **Number Format** | Zero digits (`0-9` or `०-९`); numbers fully written out as spoken words | 100% |
| **Syntactic Naturalness** | Conversational, idiomatic spoken Hindi cadence rather than formal written translation | $\ge 4.5$ |
| **Entity Retention** | Target key entities embedded without alteration, deletion, or hallucination | 100% |
| **Opening Variety** | Absence of repetitive sentence templates (e.g. avoiding repeatedly starting with "नमस्ते" or "सुनिए") | $\ge 4.0$ |
| **Zero-Edit Pass Rate** | Fraction of 50 generated sentences passing `meeseks.text.rules.text_issues` with zero issues | $\ge 95\%$ |

---

## 4. Execution Workflow
1. Implement candidate generator subclass conforming to `TextGenerator` protocol.
2. Run generator for 50 items:
   ```bash
   python -m meeseks.scripts.bakeoff --provider <candidate_name> --n 50 --out bakeoff_results/<candidate_name>.jsonl
   ```
3. Run automated rule validation:
   ```bash
   meeseks check-sentences --sentences bakeoff_results/<candidate_name>.jsonl
   ```
4. Audit scores and record findings in this directory before selecting the production LLM.
