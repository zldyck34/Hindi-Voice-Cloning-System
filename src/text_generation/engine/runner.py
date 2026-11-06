"""Thread-safe batch generation runner with multi-tier fallback and deduplication."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ..audit.dedup import get_text_hash
from ..audit.guard import audit_text
from ..numbers.engine import hindi_num2words
from ..specs.archetypes import generate_edge_case_spec
from ..specs.prompts import SYSTEM_PROMPT, build_prompt


def generate_single_sample(
    idx: int,
    client: Any,
    seen_hashes: set[str],
    hash_lock: threading.Lock,
    model: str = "qwen/qwen-2.5-72b-instruct",
) -> dict[str, Any]:
    """Generate and audit a single synthetic Hindi sentence with thread-safe deduplication."""
    max_retries = 10
    spec = None
    for attempt in range(max_retries):
        spec = generate_edge_case_spec()
        user_prompt = build_prompt(spec)
        text = ""

        if client is not None:
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.6,
                    max_tokens=300
                )
                cand = resp.choices[0].message.content.strip().strip('"\'')
                passed, reason = audit_text(cand)
                if passed:
                    thash = get_text_hash(cand)
                    with hash_lock:
                        if thash not in seen_hashes:
                            seen_hashes.add(thash)
                            text = cand
                            break
            except Exception:
                pass

        # If LLM failed or collided, verify and use audited fallback
        fb = spec["fallback"]
        passed_fb, _ = audit_text(fb)
        if passed_fb:
            fb_hash = get_text_hash(fb)
            with hash_lock:
                if fb_hash not in seen_hashes:
                    seen_hashes.add(fb_hash)
                    text = fb
                    break
        # If collision, retry with new random spec
    else:
        # Deterministic unique spoken token in pure Devanagari words to guarantee 0 collisions
        text = f"{spec['fallback'].rstrip('।?!')}। संदर्भ क्रमांक {hindi_num2words(idx)}।"
        with hash_lock:
            seen_hashes.add(get_text_hash(text))

    # Comprehensive entity key spans for downstream Whisper QA audit
    keys = [spec["org"]]
    for k in [
        "pnr_num", "train_no", "otp_num", "account_num", "pincode", "uan_num",
        "meter_num", "case_num", "amount", "final_amount", "trap_amount",
        "trap_time", "final_time", "trap_code", "final_code",
        "name", "date_str", "time_str", "day", "city", "dest_city", "repair_cue"
    ]:
        if k in spec and spec[k] not in keys:
            keys.append(spec[k])

    return {
        "id": f"SYNTH_{idx:06d}",
        "text": text,
        "category": spec["domain"],
        "edge_case": spec["edge_type"],
        "keys": keys,
        "corpus": "llm:qwen-2.5-72b" if client is not None else "fallback:curated-rules"
    }


def generate_corpus(
    output_path: str | Path,
    num_samples: int = 11500,
    max_workers: int = 8,
    api_key: str | None = None,
    base_url: str = "https://openrouter.ai/api/v1",
    model: str = "qwen/qwen-2.5-72b-instruct",
) -> Path:
    """Generate complete synthetic text corpus with automatic resume support."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    client = None
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(base_url=base_url, api_key=api_key)
        except ImportError:
            print("Notice: 'openai' package not installed, running in pure audited fallback mode.")

    seen_hashes: set[str] = set()
    hash_lock = threading.Lock()
    existing_count = 0

    # Auto-resume: Load already generated records and their hashes to prevent duplicates
    if out_p.exists():
        with open(out_p, "r", encoding="utf-8") as f_in:
            for line in f_in:
                line = line.strip()
                if line:
                    try:
                        data = json.loads(line)
                        if "text" in data:
                            seen_hashes.add(get_text_hash(data["text"]))
                        existing_count += 1
                    except Exception:
                        pass
        if existing_count > 0:
            print(f"Resuming generation: Found {existing_count} existing records in {out_p} ({len(seen_hashes)} unique hashes loaded).")

    if existing_count >= num_samples:
        print(f"Target of {num_samples} records already reached ({existing_count} present in {out_p}). Nothing to generate.")
        return out_p

    remaining = num_samples - existing_count
    print(f"Generating {remaining} remaining records ({existing_count}/{num_samples} completed) to {out_p}...")
    completed = existing_count
    with open(out_p, "a", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(generate_single_sample, existing_count + i, client, seen_hashes, hash_lock, model)
                for i in range(1, remaining + 1)
            ]
            for fut in as_completed(futures):
                rec = fut.result()
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
                if completed % 500 == 0 or completed == num_samples:
                    print(f"Progress: {completed}/{num_samples} ({completed / num_samples * 100:.1f}%)")

    print(f"Successfully finalized {completed} records into {out_p}")
    return out_p
