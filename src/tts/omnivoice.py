"""OmniVoice synthesizer implementation using k2-fsa/OmniVoice with prompt caching."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence
import numpy as np

from .base import Synthesizer


class OmniVoiceSynthesizer(Synthesizer):
    """High-throughput voice cloning synthesizer wrapper for OmniVoice.
    
    Includes in-memory and disk prompt caching to eliminate redundant audio 
    tokenization and silence detection across tens of thousands of generation calls.
    """

    name = "omnivoice"

    def __init__(
        self,
        model_name: str = "k2-fsa/OmniVoice",
        device: str | None = None,
        language: str = "hindi",
    ):
        import torch

        self.model_name = model_name
        self.language = language

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        is_cuda = "cuda" in str(self.device)
        self.dtype = torch.float16 if is_cuda else torch.float32

        # Ampere / Ada Lovelace / Hopper hardware speedups
        if torch.cuda.is_available() and is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        from omnivoice import OmniVoice

        extra_kwargs: dict[str, Any] = {}
        if is_cuda and hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            extra_kwargs["attn_implementation"] = "sdpa"

        try:
            self.model = OmniVoice.from_pretrained(
                self.model_name,
                device_map=self.device,
                dtype=self.dtype,
                **extra_kwargs,
            )
        except Exception:
            # Fallback if custom attn_implementation is unsupported by transformers version
            self.model = OmniVoice.from_pretrained(
                self.model_name,
                device_map=self.device,
                dtype=self.dtype,
            )

        # In-memory prompt cache: (ref_wav_path, ref_text) -> VoiceClonePrompt
        self._prompt_cache: dict[tuple[str, str], Any] = {}

    def get_voice_clone_prompt(self, ref_wav: str, ref_text: str) -> Any:
        """Fetch or compute reusable voice clone prompt representation."""
        cache_key = (str(ref_wav), str(ref_text))
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]

        from omnivoice import VoiceClonePrompt

        # Check for persistent prompt cache on disk: <wav_dir>/prompts/<stem>.pt
        wav_path = Path(ref_wav)
        prompt_disk_path = wav_path.parent / "prompts" / f"{wav_path.stem}.pt"
        if prompt_disk_path.exists():
            try:
                try:
                    prompt = VoiceClonePrompt.load(str(prompt_disk_path), map_location=self.device)
                except TypeError:
                    prompt = VoiceClonePrompt.load(str(prompt_disk_path))
                if hasattr(prompt, "to") and callable(prompt.to):
                    prompt = prompt.to(self.device)
                self._prompt_cache[cache_key] = prompt
                return prompt
            except Exception:
                pass

        # Compute prompt representation
        prompt = self.model.create_voice_clone_prompt(
            ref_audio=str(ref_wav),
            ref_text=ref_text,
        )

        # Cache on disk if directory exists or can be created
        try:
            prompt_disk_path.parent.mkdir(parents=True, exist_ok=True)
            prompt.save(str(prompt_disk_path))
        except Exception:
            pass

        self._prompt_cache[cache_key] = prompt
        return prompt

    def precache_prompts(self, refs: Sequence[Any]) -> int:
        """Precompute and cache voice clone prompts for all reference speakers upfront."""
        count = 0
        for ref in refs:
            f = getattr(ref, "file", None) or ref.get("file")
            t = getattr(ref, "text", None) or ref.get("text", "")
            if f and Path(f).exists():
                self.get_voice_clone_prompt(str(f), str(t))
                count += 1
        return count

    def synthesize(self, text: str, ref_wav: str, ref_text: str, seed: int = 0) -> np.ndarray:
        """Synthesize a single sentence with voice cloning prompt reuse."""
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        prompt = self.get_voice_clone_prompt(ref_wav, ref_text)

        with torch.inference_mode():
            outputs = self.model.generate(
                text=text,
                voice_clone_prompt=prompt,
                language=self.language,
            )

        if isinstance(outputs, list):
            audio = outputs[0]
        else:
            audio = outputs

        if hasattr(audio, "cpu"):
            audio = audio.cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        return audio

    def synthesize_batch(
        self,
        items: Sequence[tuple[str, str, str, int]],
    ) -> list[np.ndarray]:
        """Synthesize multiple items in a single GPU batched forward pass."""
        import torch

        if not items:
            return []

        # Use seed of the first item for the batch
        seed = items[0][3]
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        texts = [it[0] for it in items]
        prompts = [self.get_voice_clone_prompt(it[1], it[2]) for it in items]

        with torch.inference_mode():
            outputs = self.model.generate(
                text=texts,
                voice_clone_prompt=prompts,
                language=self.language,
            )

        results = []
        for out in outputs:
            if hasattr(out, "cpu"):
                out = out.cpu().numpy()
            results.append(np.asarray(out, dtype=np.float32).squeeze())
        return results

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model_name,
            "device": self.device,
            "cached_prompts": len(self._prompt_cache),
        }
