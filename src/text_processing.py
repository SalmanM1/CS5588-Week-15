"""Text normalization + sentence-aware chunking for TTS.

The *baseline* path feeds raw text straight to the TTS model. The *improved*
path expands numbers, currency, and common abbreviations, normalizes
punctuation, and chunks long inputs into sentence-sized pieces so that
SpeechT5 (token-limited) doesn't silently truncate.
"""

from __future__ import annotations

import re
from typing import List

from num2words import num2words


ABBREVIATIONS = {
    r"\bDr\.": "Doctor",
    r"\bMr\.": "Mister",
    r"\bMrs\.": "Missus",
    r"\bMs\.": "Miss",
    r"\bProf\.": "Professor",
    r"\bSt\.": "Saint",
    r"\bJr\.": "Junior",
    r"\bSr\.": "Senior",
    r"\bvs\.": "versus",
    r"\be\.g\.": "for example",
    r"\bi\.e\.": "that is",
    r"\betc\.": "etcetera",
    r"\bcf\.": "compare",
    r"\bincl\.": "including",
    r"\bapprox\.": "approximately",
    r"\bRd\.": "Road",
    r"\bAve\.": "Avenue",
    r"\bBlvd\.": "Boulevard",
    r"\bNo\.": "Number",
    r"\bvol\.": "volume",
    r"\bCh\.": "Chapter",
    r"\bp\.": "page",
    r"\bpp\.": "pages",
}

UNIT_WORDS = {
    "ft": "feet",
    "lb": "pounds",
    "lbs": "pounds",
    "oz": "ounces",
    "kg": "kilograms",
    "km": "kilometers",
    "mph": "miles per hour",
    "%": "percent",
}

# Small ambient acronyms the TTS struggles with; spelled letter-by-letter
# sounds more natural than reading "NASA" as a word? Actually NASA reads
# fine. Keep this list tight so we don't over-correct.
SPELL_OUT_ACRONYMS = {"AI", "TTS", "WER", "RTF", "GPU", "CPU", "API", "LLM"}


def _currency_to_words(match: re.Match) -> str:
    amount = match.group(1).replace(",", "")
    if "." in amount:
        dollars_str, cents_str = amount.split(".", 1)
        cents_str = cents_str[:2].ljust(2, "0")
        dollars = int(dollars_str) if dollars_str else 0
        cents = int(cents_str)
        parts = []
        if dollars:
            parts.append(f"{num2words(dollars)} dollar{'s' if dollars != 1 else ''}")
        if cents:
            parts.append(f"{num2words(cents)} cent{'s' if cents != 1 else ''}")
        return " and ".join(parts) if parts else "zero dollars"
    dollars = int(amount)
    return f"{num2words(dollars)} dollar{'s' if dollars != 1 else ''}"


def _year_to_words(match: re.Match) -> str:
    year = int(match.group(0))
    try:
        return num2words(year, to="year")
    except NotImplementedError:
        return num2words(year)


def _number_to_words(match: re.Match) -> str:
    raw = match.group(0).replace(",", "")
    try:
        if "." in raw:
            return num2words(float(raw))
        return num2words(int(raw))
    except (ValueError, OverflowError):
        return match.group(0)


def expand_abbreviations(text: str) -> str:
    for pattern, replacement in ABBREVIATIONS.items():
        text = re.sub(pattern, replacement, text)
    return text


def expand_units(text: str) -> str:
    # "$24.99" -> words
    text = re.sub(r"\$(\d[\d,]*(?:\.\d+)?)", _currency_to_words, text)
    # "50%" -> "fifty percent"
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: f"{num2words(float(m.group(1)))} percent", text)
    # Plain unit tokens ("30 mph", "5 kg"). Require a digit before the unit.
    for unit, word in UNIT_WORDS.items():
        if unit == "%":
            continue
        text = re.sub(rf"(\d)\s*{re.escape(unit)}\b", rf"\1 {word}", text)
    return text


def expand_numbers(text: str) -> str:
    # 4-digit years first, then generic numbers.
    text = re.sub(r"\b(1[0-9]{3}|20[0-9]{2}|21[0-9]{2})\b", _year_to_words, text)
    text = re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", _number_to_words, text)
    return text


def space_out_acronyms(text: str) -> str:
    def repl(match: re.Match) -> str:
        token = match.group(0)
        if token in SPELL_OUT_ACRONYMS:
            return " ".join(list(token))
        return token

    return re.sub(r"\b[A-Z]{2,5}\b", repl, text)


def normalize_punctuation(text: str) -> str:
    # Smart quotes -> straight quotes.
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    # Em/en dashes -> comma pauses.
    text = text.replace("\u2014", ", ").replace("\u2013", ", ")
    # Ellipsis -> period + space (encourages a pause).
    text = text.replace("\u2026", ". ")
    # Multiple whitespace -> single space.
    text = re.sub(r"\s+", " ", text)
    # Ensure space after sentence terminators (missing-space typos).
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)
    return text.strip()


def normalize_text(text: str) -> str:
    """Full improved preprocessing pipeline."""
    text = normalize_punctuation(text)
    text = expand_abbreviations(text)
    text = expand_units(text)
    text = expand_numbers(text)
    text = space_out_acronyms(text)
    # Collapse any whitespace introduced by substitutions.
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Sentence-aware chunking
# ---------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(])")


def split_sentences(text: str) -> List[str]:
    """Regex-based sentence splitter. Good enough for audiobook prose."""
    text = text.strip()
    if not text:
        return []
    # If author didn't end with terminal punct, add a period so chunks merge cleanly.
    if text[-1] not in ".!?":
        text = text + "."
    sentences = _SENTENCE_END.split(text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, max_chars: int = 400) -> List[str]:
    """Group sentences into chunks under ``max_chars``.

    SpeechT5 supports ~600 input tokens. 400 characters keeps us comfortably
    below that while preserving sentence boundaries (better prosody).
    """
    sentences = split_sentences(text)
    chunks: List[str] = []
    buffer = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            # Oversized sentence (rare) — hard-split on commas then spaces.
            if buffer:
                chunks.append(buffer.strip())
                buffer = ""
            chunks.extend(_hard_split(sentence, max_chars))
            continue
        if len(buffer) + 1 + len(sentence) <= max_chars:
            buffer = f"{buffer} {sentence}".strip()
        else:
            if buffer:
                chunks.append(buffer.strip())
            buffer = sentence
    if buffer:
        chunks.append(buffer.strip())
    return chunks


def _hard_split(sentence: str, max_chars: int) -> List[str]:
    parts: List[str] = []
    current = ""
    for token in re.split(r"(,|;)", sentence):
        if len(current) + len(token) <= max_chars:
            current += token
        else:
            if current.strip():
                parts.append(current.strip())
            current = token
    if current.strip():
        parts.append(current.strip())
    # If a single piece is still too long, word-split it.
    out: List[str] = []
    for piece in parts:
        if len(piece) <= max_chars:
            out.append(piece)
            continue
        words = piece.split()
        buf = ""
        for word in words:
            if len(buf) + 1 + len(word) > max_chars:
                out.append(buf.strip())
                buf = word
            else:
                buf = f"{buf} {word}".strip()
        if buf:
            out.append(buf.strip())
    return out


__all__ = [
    "expand_abbreviations",
    "expand_numbers",
    "expand_units",
    "normalize_punctuation",
    "normalize_text",
    "space_out_acronyms",
    "split_sentences",
    "chunk_text",
]
