"""Evaluation utilities: Whisper round-trip transcription, WER, RTF.

The evaluator loads ``openai/whisper-small`` via ``transformers`` (no
``ffmpeg`` binary dependency) and provides:

    transcribe(audio, sr)         -> str
    compute_wer(ref, hyp)         -> float
    benchmark(engine, texts, ...) -> pandas.DataFrame
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from jiwer import wer as jiwer_wer

from .synthesis_types import SynthesisResult, TTSEngine
from .text_processing import normalize_text as _tts_normalize_text

logger = logging.getLogger(__name__)

_WHISPER_TARGET_SR = 16_000
# Whisper's encoder consumes a fixed 30-second window. Anything longer is
# silently truncated by the feature extractor, so we chunk the audio before
# passing it in. A small overlap reduces the chance of cutting a word in half
# at the chunk boundary.
_WHISPER_CHUNK_SECONDS = 28
_WHISPER_CHUNK_OVERLAP_SECONDS = 2


class WhisperTranscriber:
    def __init__(
        self,
        model_id: str = "openai/whisper-small",
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        logger.info("Loading Whisper '%s' (first call only)...", self.model_id)
        self._processor = WhisperProcessor.from_pretrained(self.model_id)
        self._model = WhisperForConditionalGeneration.from_pretrained(self.model_id).to(
            self.device
        )
        self._model.eval()

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if len(audio) == 0:
            return ""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        if sample_rate != _WHISPER_TARGET_SR:
            import librosa

            audio = librosa.resample(
                audio.astype(np.float32),
                orig_sr=sample_rate,
                target_sr=_WHISPER_TARGET_SR,
            )

        chunk_samples = _WHISPER_CHUNK_SECONDS * _WHISPER_TARGET_SR
        overlap_samples = _WHISPER_CHUNK_OVERLAP_SECONDS * _WHISPER_TARGET_SR
        step = max(chunk_samples - overlap_samples, 1)

        # Short audio: single pass, no chunking overhead.
        if len(audio) <= chunk_samples:
            return self._transcribe_chunk(audio)

        pieces: List[str] = []
        for start in range(0, len(audio), step):
            chunk = audio[start : start + chunk_samples]
            # Skip tail slivers (<0.5 s) that only exist because of the stride.
            if len(chunk) < int(0.5 * _WHISPER_TARGET_SR):
                break
            pieces.append(self._transcribe_chunk(chunk))
            if start + chunk_samples >= len(audio):
                break
        return " ".join(p for p in pieces if p).strip()

    @torch.inference_mode()
    def _transcribe_chunk(self, audio: np.ndarray) -> str:
        assert self._processor is not None and self._model is not None
        inputs = self._processor(
            audio, sampling_rate=_WHISPER_TARGET_SR, return_tensors="pt"
        )
        input_features = inputs.input_features.to(self.device)
        # Force English, transcription task -- we don't want Whisper
        # translating our English TTS output. ``forced_decoder_ids`` was
        # removed from ``WhisperForConditionalGeneration.generate`` in
        # transformers 5.x; ``language`` + ``task`` kwargs are the modern
        # (and back-compatible-to-4.x) replacement.
        predicted_ids = self._model.generate(
            input_features,
            language="en",
            task="transcribe",
            max_new_tokens=440,
        )
        text = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return text.strip()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _normalize_for_wer(text: str) -> str:
    """Canonicalize text for WER scoring.

    We apply the *same* TTS-style normalization pipeline to both the reference
    and the hypothesis:

      * expand abbreviations ("Dr." -> "Doctor", "St." -> "Saint", ...)
      * expand currency, percentages, units ("$24.99", "15%", "3 kg" -> words)
      * expand years and plain numbers ("2026" -> "twenty twenty-six")
      * space-out selected acronyms ("NASA" -> "N A S A")

    This matters because Whisper tends to *write* numbers/abbreviations in
    their compact form regardless of how the audio *pronounced* them. Without
    this step, the improved path (which correctly pronounces "24 dollars 99
    cents") is unfairly penalized against a Whisper transcript that writes
    "$24.99" -- they sound the same but the raw strings mismatch on every
    token. Applying the same normalization to both sides makes WER reflect
    audio intelligibility, not surface string formatting.
    """
    import re

    text = _tts_normalize_text(text)
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = _normalize_for_wer(reference)
    hyp = _normalize_for_wer(hypothesis)
    if not ref:
        return 0.0
    return float(jiwer_wer(ref, hyp))


@dataclass
class EvalRow:
    text: str
    mode: str  # "baseline" or "improved"
    engine: str
    voice: str
    synthesis_seconds: float
    audio_seconds: float
    rtf: float
    num_chunks: int
    transcript: str
    wer: float

    def as_dict(self) -> Dict[str, object]:
        return self.__dict__.copy()


@dataclass
class EvalReport:
    rows: List[EvalRow] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([r.as_dict() for r in self.rows])

    def summary(self) -> pd.DataFrame:
        df = self.to_dataframe()
        if df.empty:
            return df
        return (
            df.groupby(["engine", "mode"])
            .agg(
                mean_wer=("wer", "mean"),
                median_wer=("wer", "median"),
                mean_rtf=("rtf", "mean"),
                mean_audio_seconds=("audio_seconds", "mean"),
                total_synth_seconds=("synthesis_seconds", "sum"),
                n=("text", "count"),
            )
            .round(4)
            .reset_index()
        )


def benchmark(
    engine: TTSEngine,
    texts: List[str],
    transcriber: Optional[WhisperTranscriber] = None,
    voice: str = "narrator_female",
    modes: Optional[List[str]] = None,
) -> EvalReport:
    """Run baseline and/or improved synthesis on each text, transcribe, score."""
    if transcriber is None:
        transcriber = WhisperTranscriber()
    modes = modes or ["baseline", "improved"]

    report = EvalReport()
    for i, text in enumerate(texts, 1):
        for mode in modes:
            preprocess = mode == "improved"
            logger.info("[%d/%d] mode=%s: synthesizing...", i, len(texts), mode)
            result: SynthesisResult = engine.synthesize(
                text, voice=voice, preprocess=preprocess
            )
            transcript = transcriber.transcribe(result.audio, result.sample_rate)
            # Compare against what was actually synthesized (post-normalization
            # chunks) rather than the raw input, so expanding "1865" -> "eighteen
            # sixty-five" isn't counted as an error against the improved path.
            reference = " ".join(result.chunks).strip() or text
            wer_score = compute_wer(reference, transcript)
            report.rows.append(
                EvalRow(
                    text=text,
                    mode=mode,
                    engine=result.engine,
                    voice=voice,
                    synthesis_seconds=round(result.synthesis_seconds, 3),
                    audio_seconds=round(result.duration_seconds, 3),
                    rtf=round(result.real_time_factor, 3),
                    num_chunks=result.num_chunks,
                    transcript=transcript,
                    wer=round(wer_score, 4),
                )
            )
    return report


__all__ = [
    "WhisperTranscriber",
    "compute_wer",
    "benchmark",
    "EvalReport",
    "EvalRow",
]
