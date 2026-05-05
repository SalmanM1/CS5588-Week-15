"""Shared synthesis result type for interchangeable TTS backends (Week 15)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol, runtime_checkable

import numpy as np


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    synthesis_seconds: float
    num_chunks: int
    used_preprocessing: bool
    voice: str
    chunks: List[str] = field(default_factory=list)
    engine: str = "speecht5"  # "speecht5" | "parler"

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return len(self.audio) / float(self.sample_rate)

    @property
    def real_time_factor(self) -> float:
        dur = self.duration_seconds
        if dur <= 0:
            return float("inf")
        return self.synthesis_seconds / dur


@runtime_checkable
class TTSEngine(Protocol):
    """Contract implemented by ``SpeechT5Engine`` and ``ParlerTTSEngine``."""

    engine_id: str

    def synthesize(self, text: str, voice: str, preprocess: bool) -> SynthesisResult: ...


__all__ = ["SynthesisResult", "TTSEngine"]
