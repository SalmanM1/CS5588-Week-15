"""Parler-TTS Mini backend (Week 15 default).

Uses description-conditioned generation for natural prosody. Depends on the
``parler-tts`` PyPI package (``ParlerTTSForConditionalGeneration``), not the
core ``transformers`` wheel.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .synthesis_types import SynthesisResult
from .text_processing import chunk_text, normalize_text

logger = logging.getLogger(__name__)

MODEL_ID = "parler-tts/parler-tts-mini-v1"

# Keep chunks small: description is encoded separately, but long prompts still
# hurt quality and memory on CPU.
_IMPROVED_MAX_CHARS = 320
# Single-shot baseline: truncate tokenized prompt (T5 vocab).
_BASELINE_MAX_PROMPT_TOKENS = 420


# Same *keys* as SpeechT5 VOICE_PRESETS so the Gradio dropdown stays stable.
PARLER_VOICE_PRESETS: Dict[str, str] = {
    "narrator_female": (
        "Laura's voice is clear, warm, and professional, with a moderate speaking rate. "
        "Close studio microphone, no background noise, neutral American accent."
    ),
    "narrator_male": (
        "Daniel's voice is warm, confident, and articulate, with a moderate pace. "
        "Clean studio recording with no reverb or background hum."
    ),
    "storyteller_warm": (
        "A calm storyteller with a warm, measured delivery and gentle emphasis. "
        "Intimate close-mic recording, very quiet room."
    ),
    "deep_voice": (
        "A deep male narrator with a serious, cinematic tone and slow-to-moderate pace. "
        "Professional studio quality, no noise floor."
    ),
    "accented_male": (
        "A male voice with a slight European accent, energetic and clear, moderate speed. "
        "Studio recording, minimal ambience."
    ),
    "bright_female": (
        "A younger-sounding female voice, bright and expressive, slightly faster pace. "
        "Clean digital recording with no echo."
    ),
}

DEFAULT_VOICE = "narrator_female"


class ParlerTTSEngine:
    engine_id = "parler"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        logger.info("Loading Parler-TTS '%s' (first run downloads ~1GB)...", self.model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = ParlerTTSForConditionalGeneration.from_pretrained(self.model_id).to(
            self.device
        )
        self._model.eval()

    @staticmethod
    def list_voices() -> List[Tuple[str, str]]:
        return [(k, f"Parler | {v[:80]}...") for k, v in PARLER_VOICE_PRESETS.items()]

    @property
    def output_sample_rate(self) -> int:
        self._ensure_loaded()
        assert self._model is not None
        return int(getattr(self._model.config, "sampling_rate", 44_100))

    def synthesize(
        self,
        text: str,
        voice: str = DEFAULT_VOICE,
        preprocess: bool = True,
    ) -> SynthesisResult:
        if voice not in PARLER_VOICE_PRESETS:
            raise ValueError(
                f"Unknown Parler voice '{voice}'. Available: {list(PARLER_VOICE_PRESETS)}"
            )
        description = PARLER_VOICE_PRESETS[voice]
        self._ensure_loaded()

        start = time.perf_counter()
        if preprocess:
            clean_text = normalize_text(text)
            chunks = chunk_text(clean_text, max_chars=_IMPROVED_MAX_CHARS)
            if not chunks:
                chunks = [clean_text or " "]
            segments: List[np.ndarray] = []
            silence = np.zeros(int(0.25 * self.output_sample_rate), dtype=np.float32)
            for ch in chunks:
                segments.append(self._synthesize_chunk(ch, description))
                segments.append(silence)
            audio = np.concatenate(segments) if segments else np.zeros(0, dtype=np.float32)
        else:
            chunks = [text]
            audio = self._synthesize_chunk(text, description, truncate_prompt=True)

        elapsed = time.perf_counter() - start

        return SynthesisResult(
            audio=audio.astype(np.float32),
            sample_rate=self.output_sample_rate,
            synthesis_seconds=elapsed,
            num_chunks=len(chunks),
            used_preprocessing=preprocess,
            voice=voice,
            chunks=chunks,
            engine=self.engine_id,
        )

    @torch.inference_mode()
    def _synthesize_chunk(
        self,
        text: str,
        description: str,
        *,
        truncate_prompt: bool = False,
    ) -> np.ndarray:
        assert self._model is not None and self._tokenizer is not None
        if not text.strip():
            return np.zeros(0, dtype=np.float32)

        desc_tok = self._tokenizer(
            description,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        max_prompt = _BASELINE_MAX_PROMPT_TOKENS if truncate_prompt else 512
        prompt_tok = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_prompt,
        )

        input_ids = desc_tok.input_ids.to(self.device)
        attention_mask = desc_tok.attention_mask.to(self.device)
        prompt_input_ids = prompt_tok.input_ids.to(self.device)

        if truncate_prompt and prompt_tok.input_ids.shape[1] >= max_prompt:
            logger.warning(
                "Parler baseline: prompt hit token cap (%d). Truncating tail "
                "(expected for long raw inputs).",
                max_prompt,
            )

        generation = self._model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_input_ids=prompt_input_ids,
        )
        audio = generation.detach().cpu().float().numpy().squeeze()
        if audio.ndim > 1:
            audio = audio.reshape(-1)
        return audio.astype(np.float32)


__all__ = [
    "ParlerTTSEngine",
    "PARLER_VOICE_PRESETS",
    "DEFAULT_VOICE",
    "MODEL_ID",
]
