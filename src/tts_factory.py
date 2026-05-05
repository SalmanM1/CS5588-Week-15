"""Lazy singleton factory for interchangeable TTS backends (Week 15)."""

from __future__ import annotations

from typing import Dict

from .parler_engine import ParlerTTSEngine
from .synthesis_types import TTSEngine
from .tts_engine import SpeechT5Engine

_CACHE: Dict[str, TTSEngine] = {}


def get_tts_engine(backend: str) -> TTSEngine:
    """Return a cached engine instance.

    ``backend`` is ``\"parler\"`` (Week 15 default) or ``\"speecht5\"`` (Week 14 legacy).
    """
    b = (backend or "parler").lower().strip()
    if b not in ("parler", "speecht5"):
        b = "parler"
    if b not in _CACHE:
        if b == "parler":
            _CACHE[b] = ParlerTTSEngine()
        else:
            _CACHE[b] = SpeechT5Engine()
    return _CACHE[b]


__all__ = ["get_tts_engine"]
