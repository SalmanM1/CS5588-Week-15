"""SpeechT5 text-to-speech engine with multiple narrator voices.

Voices are backed by speaker x-vectors from the CMU Arctic dataset
(``Matthijs/cmu-arctic-xvectors``). A handful of indices are curated and
given human-friendly labels ("narrator_female", "deep_voice", ...).
"""

from __future__ import annotations

import logging
import time
import zipfile
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .synthesis_types import SynthesisResult
from .text_processing import chunk_text, normalize_text

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000

# SpeechT5's text encoder has a hard positional-encoding cap of 600 tokens.
# Older transformers releases silently sliced the position tensor when the
# input was longer; transformers >=4.48 raises a RuntimeError instead. We
# clip input_ids to this length before calling generate_speech() to restore
# the old "silently truncate" behavior on the baseline path, and we also
# use it as a sanity bound when chunking the improved path.
_SPEECHT5_MAX_INPUT_TOKENS = 600

# Curated speaker indices in Matthijs/cmu-arctic-xvectors. The dataset
# contains ~7931 x-vectors; these IDs were chosen to give distinct
# narrator voices without running the whole set through a preview.
VOICE_PRESETS: Dict[str, Dict[str, str | int]] = {
    "narrator_female": {
        "speaker_id": 7306,
        "description": "Clear, neutral female narrator (SLT).",
    },
    "narrator_male": {
        "speaker_id": 1284,
        "description": "Warm male narrator (BDL).",
    },
    "storyteller_warm": {
        "speaker_id": 4077,
        "description": "Warm, measured storytelling voice (CLB).",
    },
    "deep_voice": {
        "speaker_id": 5324,
        "description": "Deeper male voice, good for drama (RMS).",
    },
    "accented_male": {
        "speaker_id": 2271,
        "description": "Lightly accented male voice (KSP).",
    },
    "bright_female": {
        "speaker_id": 6799,
        "description": "Brighter, younger-sounding female voice.",
    },
}

DEFAULT_VOICE = "narrator_female"


class SpeechT5Engine:
    """Thin wrapper around SpeechT5 + HiFi-GAN vocoder + speaker x-vectors."""

    engine_id = "speecht5"

    def __init__(
        self,
        model_id: str = "microsoft/speecht5_tts",
        vocoder_id: str = "microsoft/speecht5_hifigan",
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.vocoder_id = vocoder_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None
        self._vocoder = None
        self._speaker_embeddings: Dict[int, torch.Tensor] = {}
        # Lazy-loaded list of .npy member names inside the CMU Arctic x-vectors zip,
        # plus a handle to the zip itself. We intentionally avoid `datasets.load_dataset`
        # here because `datasets>=4.0` dropped support for script-based datasets and
        # Matthijs/cmu-arctic-xvectors is script-backed.
        self._xvector_zip: Optional[zipfile.ZipFile] = None
        self._xvector_members: Optional[List[str]] = None

    # -- lazy loading -------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

        logger.info("Loading SpeechT5 processor + model + vocoder (first call only)...")
        self._processor = SpeechT5Processor.from_pretrained(self.model_id)
        self._model = SpeechT5ForTextToSpeech.from_pretrained(self.model_id).to(self.device)
        self._vocoder = SpeechT5HifiGan.from_pretrained(self.vocoder_id).to(self.device)
        self._model.eval()
        self._vocoder.eval()

    def _ensure_xvectors_loaded(self) -> None:
        """Download + open the CMU Arctic x-vectors zip from the Hugging Face Hub.

        We mirror what the (now-removed) dataset script did: download
        ``spkrec-xvect.zip`` from ``Matthijs/cmu-arctic-xvectors`` and treat the
        sorted list of ``.npy`` members as the ordered speaker list. The
        ``speaker_id`` values in ``VOICE_PRESETS`` are indices into that list --
        the exact same mapping the old ``load_dataset(..., split='validation')``
        call produced, so existing voice presets keep working.
        """
        if self._xvector_zip is not None and self._xvector_members is not None:
            return
        from huggingface_hub import hf_hub_download

        logger.info("Downloading CMU Arctic x-vectors zip (first call only)...")
        zip_path = hf_hub_download(
            repo_id="Matthijs/cmu-arctic-xvectors",
            filename="spkrec-xvect.zip",
            repo_type="dataset",
        )
        zf = zipfile.ZipFile(zip_path, "r")
        members = sorted(
            name for name in zf.namelist() if name.lower().endswith(".npy")
        )
        if not members:
            zf.close()
            raise RuntimeError(
                "CMU Arctic x-vectors zip did not contain any .npy speaker files."
            )
        self._xvector_zip = zf
        self._xvector_members = members

    def _get_speaker_embedding(self, speaker_id: int) -> torch.Tensor:
        if speaker_id in self._speaker_embeddings:
            return self._speaker_embeddings[speaker_id]
        self._ensure_xvectors_loaded()
        assert self._xvector_zip is not None and self._xvector_members is not None
        max_idx = len(self._xvector_members) - 1
        safe_id = min(max(speaker_id, 0), max_idx)
        with self._xvector_zip.open(self._xvector_members[safe_id]) as f:
            arr = np.load(BytesIO(f.read()))
        vector = torch.tensor(arr).unsqueeze(0).to(self.device)
        self._speaker_embeddings[speaker_id] = vector
        return vector

    # -- public API ---------------------------------------------------------
    @staticmethod
    def list_voices() -> List[Tuple[str, str]]:
        """Return ``(voice_id, description)`` pairs for UI dropdowns."""
        return [(name, str(cfg["description"])) for name, cfg in VOICE_PRESETS.items()]

    def synthesize(
        self,
        text: str,
        voice: str = DEFAULT_VOICE,
        preprocess: bool = True,
    ) -> SynthesisResult:
        """Synthesize speech for ``text`` using ``voice``.

        ``preprocess=False`` is the *baseline* path: raw text in, one SpeechT5
        forward pass, no chunking. Long inputs will be silently truncated --
        that's the behavior we want to expose in the comparison.

        ``preprocess=True`` normalizes text, chunks on sentence boundaries,
        synthesizes each chunk, and concatenates with small silences.
        """
        if voice not in VOICE_PRESETS:
            raise ValueError(
                f"Unknown voice '{voice}'. Available: {list(VOICE_PRESETS)}"
            )

        self._ensure_loaded()
        speaker_id = int(VOICE_PRESETS[voice]["speaker_id"])
        speaker_embedding = self._get_speaker_embedding(speaker_id)

        start = time.perf_counter()
        if preprocess:
            clean_text = normalize_text(text)
            chunks = chunk_text(clean_text, max_chars=400)
            if not chunks:
                chunks = [clean_text or " "]
            audio_segments: List[np.ndarray] = []
            silence = np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)
            for chunk in chunks:
                audio_segments.append(self._synthesize_chunk(chunk, speaker_embedding))
                audio_segments.append(silence)
            audio = np.concatenate(audio_segments) if audio_segments else np.zeros(0, dtype=np.float32)
        else:
            chunks = [text]
            audio = self._synthesize_chunk(text, speaker_embedding)

        elapsed = time.perf_counter() - start

        return SynthesisResult(
            audio=audio.astype(np.float32),
            sample_rate=SAMPLE_RATE,
            synthesis_seconds=elapsed,
            num_chunks=len(chunks),
            used_preprocessing=preprocess,
            voice=voice,
            chunks=chunks,
            engine=self.engine_id,
        )

    # -- internals ----------------------------------------------------------
    @torch.inference_mode()
    def _synthesize_chunk(self, text: str, speaker_embedding: torch.Tensor) -> np.ndarray:
        assert self._processor is not None and self._model is not None and self._vocoder is not None
        if not text.strip():
            return np.zeros(0, dtype=np.float32)
        inputs = self._processor(text=text, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        # Clip to SpeechT5's positional-encoding cap (600 tokens). transformers
        # >=4.48 raises on overflow instead of silently slicing; we restore the
        # old behavior so baseline mode produces partial-but-playable audio
        # rather than crashing the whole request. The improved path chunks on
        # sentence boundaries so it should never trip this in practice.
        if input_ids.shape[1] > _SPEECHT5_MAX_INPUT_TOKENS:
            logger.warning(
                "Input is %d tokens, exceeds SpeechT5 cap of %d. Truncating "
                "(this is expected for the baseline path on long inputs).",
                input_ids.shape[1],
                _SPEECHT5_MAX_INPUT_TOKENS,
            )
            input_ids = input_ids[:, :_SPEECHT5_MAX_INPUT_TOKENS]
        speech = self._model.generate_speech(
            input_ids,
            speaker_embedding,
            vocoder=self._vocoder,
        )
        return speech.detach().cpu().numpy().astype(np.float32)


__all__ = [
    "SpeechT5Engine",
    "SynthesisResult",
    "VOICE_PRESETS",
    "DEFAULT_VOICE",
    "SAMPLE_RATE",
]
