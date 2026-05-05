"""Optional summarizer for preview / executive-listen mode.

Uses ``sshleifer/distilbart-cnn-12-6`` via ``AutoModelForSeq2SeqLM`` (not the
``summarization`` pipeline -- that task identifier was removed in transformers 5.x).
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ID = "sshleifer/distilbart-cnn-12-6"


class Summarizer:
    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL_ID,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("Loading summarizer '%s' (first call only)...", self.model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id).to(self.device)
        self._model.eval()

    @torch.inference_mode()
    def _summarize_one(self, text: str, max_length: int, min_length: int) -> str:
        assert self._tokenizer is not None and self._model is not None
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self.device)
        out_ids = self._model.generate(
            **inputs,
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
        )
        return self._tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()

    def summarize(
        self,
        text: str,
        ratio: float = 0.3,
        min_length: int = 40,
        max_length: int = 220,
    ) -> str:
        text = text.strip()
        if not text:
            return ""
        words = text.split()
        if len(words) < 60:
            return text

        self._ensure_loaded()
        target = int(len(words) * ratio)
        target = max(min_length, min(max_length, target))
        lo = max(20, min(min_length, target - 10))

        word_chunks: List[List[str]] = [
            words[i : i + 700] for i in range(0, len(words), 700)
        ]
        partials = [
            self._summarize_one(" ".join(cw), max_length=target, min_length=lo)
            for cw in word_chunks
        ]
        combined = " ".join(p for p in partials if p)
        if len(word_chunks) > 1 and len(combined.split()) > target * 1.5:
            combined = self._summarize_one(combined, max_length=target, min_length=lo)
        return combined


__all__ = ["Summarizer"]
