"""Generates the sentence file, using an LLM when a key is given and the templates otherwise."""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import count, islice
from pathlib import Path
from typing import Any

from .audit import audit_text, get_text_hash
from .edge_cases import generate_edge_case_spec
from .numbers import HINDI_0_TO_99, hindi_num2words
from .prompts import SYSTEM_PROMPT, build_prompt

# Spec fields reported as ground-truth key spans (when they appear verbatim in the text), in order.
_KEY_FIELDS = (
    "pnr_num", "train_no", "otp_num", "account_num", "pincode", "uan_num",
    "meter_num", "case_num", "amount", "final_amount", "trap_amount",
    "trap_time", "final_time", "trap_code", "final_code",
    "name", "name2", "amount2", "pnr_num2", "otp_num2",
    "date_str", "time_str", "day", "city", "dest_city", "repair_cue",
)

# Words that, right before a key, mean the key is only part of a bigger number in the text
# ("पौने पाँच लाख" contains "पाँच लाख"; "छत्तीस लाख" contains "तीस लाख").
_NUMBER_PREFIXES = frozenset(HINDI_0_TO_99) | {"सौ", "हज़ार", "लाख", "करोड़", "पौने", "सवा", "साढ़े", "डेढ़", "ढाई", "दशमलव"}


@lru_cache(maxsize=4096)
def _key_pattern(value: str) -> "re.Pattern[str]":
    # Whole words only: not glued to other Devanagari letters on either side
    return re.compile(rf"(?<![\u0900-\u097F]){re.escape(value)}(?![\u0900-\u097F])")


def _spoken_as_key(value: str, text: str) -> bool:
    """value is said as its own phrase in text (not inside a longer word or a bigger number)."""
    words = value.split()
    starts_with_number = bool(words) and words[0] in _NUMBER_PREFIXES
    for m in _key_pattern(value).finditer(text):
        if not starts_with_number:
            return True
        # "पाँच सौ रुपये" inside "बाईस हज़ार पाँच सौ रुपये" is part of a bigger number
        before = text[:m.start()].split()
        if not before or before[-1].strip(",।?!") not in _NUMBER_PREFIXES:
            return True
    return False


class KeyPool:
    """Manages an OpenAI-compatible client pool with automatic key rotation and rate-limit backoff."""

    def __init__(self, api_keys: list[str], base_url: str = "https://openrouter.ai/api/v1"):
        from openai import OpenAI
        self.api_keys = [k.strip() for k in api_keys if k.strip()]
        self.base_url = base_url
        self.current_idx = 0
        self.lock = threading.Lock()
        self.clients = [OpenAI(base_url=base_url, api_key=k) for k in self.api_keys]

    def get_client(self) -> Any:
        with self.lock:
            if not self.clients:
                return None
            return self.clients[self.current_idx]

    def rotate_or_backoff(self, failed_client: Any = None) -> None:
        """Switch to the next key, or wait if there is no other key to switch to.

        failed_client: the client that hit the limit. If another thread already rotated away from it,
        nothing happens (two simultaneous 429s used to rotate twice, back onto the limited key).
        """
        with self.lock:
            if failed_client is not None and self.clients and self.clients[self.current_idx] is not failed_client:
                return
            total = len(self.clients)
            if total > 1:
                previous = self.current_idx
                self.current_idx = (previous + 1) % total
                _say(f"\n[Key Rotation] Key #{previous + 1} hit rate limit. Switched to Key #{self.current_idx + 1} of {total}.\n")
                if self.current_idx == 0:  # every key is limited: wait for the per-minute quotas
                    _say(
                        f"\n>>> [Notice] All {total} keys have been rotated through! Pausing 15s for free quotas to reset...\n"
                        f">>> (If you want to add Key #{total + 1} & #{total + 2}, press Ctrl+C, add them to your command, and re-run to resume instantly!)\n\n"
                    )
                    time.sleep(15)
                return

        _say("\n[OpenRouter Free Limit] Key #1 rate-limited. Pausing 15s to reset quota... (Press Ctrl+C to add more accounts anytime)\n")
        time.sleep(15)


def generate_single_sample(
    idx: int,
    key_pool: Any = None,
    seen_hashes: set[str] | None = None,
    hash_lock: threading.Lock | None = None,
    model: str = "qwen/qwen-2.5-72b-instruct",
    strict_llm: bool = False,
    client: Any = None,
    tier: str = "standard",
) -> dict[str, Any]:
    """Generate one sentence that passes the audit and is not a duplicate.

    key_pool: a KeyPool, or a single OpenAI-style client.
    tier: "standard" (about 10-30s when spoken) or "long" (about 30-60s).
    strict_llm: never fall back to the templates; raise if the LLM cannot do it.
    """
    if seen_hashes is None:
        seen_hashes = set()
    if hash_lock is None:
        hash_lock = threading.Lock()
    pool = key_pool if isinstance(key_pool, KeyPool) else None
    fixed_client = key_pool if key_pool is not None else client

    max_retries = 25 if strict_llm else 10
    for _ in range(max_retries):
        spec = generate_edge_case_spec(tier=tier)
        # Ask the pool on every attempt so a key rotation also applies to in-flight samples.
        llm = pool.get_client() if pool is not None else fixed_client
        if llm is not None:
            accepted = False
            try:
                text = _ask_llm(llm, model, spec)
                accepted = _accept(text, tier, seen_hashes, hash_lock)
            except Exception as e:
                _handle_api_error(e, model, strict_llm, pool, llm)
                if strict_llm:
                    time.sleep(2)
            if accepted:
                return _sample(idx, text, spec, tier, f"llm:{model}", from_template=False)
        if not strict_llm and _accept(spec["fallback"], tier, seen_hashes, hash_lock):
            return _sample(idx, spec["fallback"], spec, tier, "fallback:curated-rules", from_template=True)

    if strict_llm:
        raise RuntimeError(f"Strict LLM mode enabled: Failed to generate audited LLM sample after {max_retries} attempts.")
    text, spec = _numbered_fallback(idx, spec, tier)
    with hash_lock:
        seen_hashes.add(get_text_hash(text))
    return _sample(idx, text, spec, tier, "fallback:curated-rules", from_template=True)


def _ask_llm(client: Any, model: str, spec: dict[str, Any]) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(spec)},
        ],
        temperature=0.6,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip().strip('"\'')


def _accept(text: str, tier: str, seen_hashes: set[str], hash_lock: threading.Lock) -> bool:
    """True if the text passes the audit and is new; it is then remembered as used."""
    if not audit_text(text, tier=tier)[0]:
        return False
    text_hash = get_text_hash(text)
    with hash_lock:
        if text_hash in seen_hashes:
            return False
        seen_hashes.add(text_hash)
    return True


def _say(message: str) -> None:
    sys.stdout.write(message)
    sys.stdout.flush()


def _handle_api_error(error: Exception, model: str, strict_llm: bool, pool: KeyPool | None, client: Any) -> None:
    """Report the error and switch keys on a rate limit. In strict mode, errors a retry cannot fix are raised."""
    message = str(error)
    lowered = message.lower()
    _say(f"\n[API Error] {message[:120]}...\n")

    if "404" in lowered or "unavailable" in lowered:
        _say(f"[Fatal] Model '{model}' is not available on OpenRouter! Please check model slug.\n")
        if strict_llm:
            raise RuntimeError(f"Model '{model}' is unavailable on provider: {message}")
    if "401" in lowered or "unauthorized" in lowered:
        _say("[Fatal] Invalid API key! Please verify your OpenRouter key.\n")
        if strict_llm:
            raise RuntimeError(f"Authentication failed: {message}")
    if pool is not None and ("429" in lowered or "rate limit" in lowered or "quota" in lowered):
        pool.rotate_or_backoff(failed_client=client)


def _numbered_fallback(idx: int, spec: dict[str, Any], tier: str) -> tuple[str, dict[str, Any]]:
    """Make a template sentence unique by adding a spoken reference number.

    The number adds up to ~7 words, so draw new sentences until one still passes the audit.
    """
    for _ in range(50):
        text = f"{spec['fallback'].rstrip('।?!')}। संदर्भ क्रमांक {hindi_num2words(idx)}।"
        if audit_text(text, tier=tier)[0]:
            break
        spec = generate_edge_case_spec(tier=tier)
    return text, spec


def _key_phrases(text: str, spec: dict[str, Any], from_template: bool) -> list[str]:
    """Names, amounts and codes that the speech check must hear in the finished audio.

    Only phrases spoken as whole words count. For a template sentence, only fields the template
    used: an unused one can still occur by chance inside other words, e.g. amount2
    "तीस लाख रुपये" inside "छत्तीस लाख रुपये".
    """
    keys = [spec["org"]] if _spoken_as_key(spec["org"], text) else []
    for name in _KEY_FIELDS:
        if name not in spec or (from_template and name not in spec["template_fields"]):
            continue
        if spec[name] not in keys and _spoken_as_key(spec[name], text):
            keys.append(spec[name])
    return keys


def _sample(idx: int, text: str, spec: dict[str, Any], tier: str, corpus: str, from_template: bool) -> dict[str, Any]:
    return {
        "id": f"SYNTH_{idx:06d}",
        "text": text,
        "category": spec["domain"],
        "edge_case": spec["edge_type"],
        "tier": tier,
        "keys": _key_phrases(text, spec, from_template),
        "corpus": corpus,
    }


@dataclass
class Progress:
    """What an output file already contains."""

    ids: set[int] = field(default_factory=set)
    hashes: set[str] = field(default_factory=set)
    llm: int = 0
    fallback: int = 0

    @property
    def total(self) -> int:
        return self.llm + self.fallback

    def count(self, record: dict[str, Any]) -> None:
        if record.get("corpus", "").startswith("llm:"):
            self.llm += 1
        else:
            self.fallback += 1


def generate_corpus(
    output_path: str | Path,
    num_samples: int = 11500,
    max_workers: int = 4,
    api_key: str | list[str] | None = None,
    base_url: str = "https://openrouter.ai/api/v1",
    model: str = "qwen/qwen-2.5-72b-instruct",
    strict_llm: bool = False,
) -> Path:
    """Generate num_samples sentences into a JSONL file, continuing where an earlier run stopped."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    key_pool = _open_key_pool(api_key, base_url, model, strict_llm) if api_key else None

    progress = _load_progress(out)
    existing = progress.total
    if existing > 0:
        print(f"Resuming generation: Found {existing} existing records in {out} ({len(progress.hashes)} unique hashes loaded).")
        print(f"Previous Stats: {progress.llm} LLM-synthesized ({progress.llm/existing*100:.1f}%), {progress.fallback} fallbacks.")
    if existing >= num_samples:
        print(f"Target of {num_samples} records already reached ({existing} present in {out}). Nothing to generate.")
        return out

    print(f"Generating {num_samples - existing} remaining records ({existing}/{num_samples} completed) to {out}...")
    # Workers finish out of order, so an interrupted run leaves gaps in the ids: fill those first.
    todo = list(islice((i for i in count(1) if i not in progress.ids), num_samples - existing))
    _drop_torn_last_line(out)

    report_interval = 10 if num_samples > 100 else 1
    hash_lock = threading.Lock()
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                generate_single_sample, idx, key_pool, progress.hashes, hash_lock, model, strict_llm,
                tier="standard" if idx % 5 < 3 else "long",  # 60% standard, 40% long
            )
            for idx in todo
        ]
        try:
            for future in as_completed(futures):
                record = future.result()
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                progress.count(record)
                done = progress.total
                if done % report_interval == 0 or done == num_samples:
                    print(f"Progress: {done}/{num_samples} ({done / num_samples * 100:.1f}%) | Qwen: {progress.llm} ({progress.llm / done * 100:.1f}%) | Fallback: {progress.fallback}")
        except BaseException:
            # Fatal API error (strict mode 404/401) or Ctrl+C: don't run the thousands of queued calls
            executor.shutdown(wait=False, cancel_futures=True)
            raise

    print(f"\nSuccessfully finalized {progress.total} records into {out} (Qwen LLM: {progress.llm}, Fallback: {progress.fallback})")
    return out


def _open_key_pool(api_key: str | list[str], base_url: str, model: str, strict_llm: bool) -> KeyPool | None:
    keys = [k.strip() for k in (api_key.split(",") if isinstance(api_key, str) else api_key) if k.strip()]
    try:
        pool = KeyPool(keys, base_url=base_url)
    except ImportError:
        if strict_llm:
            raise RuntimeError("Strict LLM mode needs the 'openai' package: pip install openai")
        print("Notice: 'openai' package not installed, running in pure audited fallback mode.")
        return None
    print(f"Loaded {len(keys)} API key(s) into rotation pool for model '{model}'.")
    if strict_llm:
        print("Strict LLM Mode: ENABLED (100% of sentences will be generated by Qwen; fallbacks disabled).")
    return pool


def _load_progress(path: Path) -> Progress:
    progress = Progress()
    if not path.exists():
        return progress
    with open(path, "r", encoding="utf-8") as f:
        for line in filter(None, map(str.strip, f)):
            try:
                record = json.loads(line)
                if "text" in record:
                    progress.hashes.add(get_text_hash(record["text"]))
                record_id = str(record.get("id", ""))
                if record_id.startswith("SYNTH_") and record_id[6:].isdigit():
                    progress.ids.add(int(record_id[6:]))
                progress.count(record)
            except Exception:  # a half-written line from a crash
                pass
    return progress


def _drop_torn_last_line(path: Path) -> None:
    """Remove a half-written last line, so the next record is not glued onto it."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with open(path, "r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)
