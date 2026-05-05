"""CLI: benchmark baseline vs improved TTS (Week 15 — Parler or SpeechT5).

Usage (from project root)::

    python evaluate.py
    python evaluate.py --engine parler --limit 2
    python evaluate.py --engine speecht5 --voice deep_voice --limit 5

Writes:
    outputs/evaluation_results.csv
    outputs/evaluation_summary.csv
    outputs/samples/*.wav  (first N pairs)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Set

import soundfile as sf

from src.evaluator import WhisperTranscriber, benchmark
from src.parler_engine import PARLER_VOICE_PRESETS
from src.tts_engine import VOICE_PRESETS
from src.tts_factory import get_tts_engine


def _all_voice_keys() -> Set[str]:
    return set(VOICE_PRESETS.keys()) & set(PARLER_VOICE_PRESETS.keys())


def _load_sentences(path: Path) -> List[str]:
    lines: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            lines.append(line)
    return lines


def _parse_args() -> argparse.Namespace:
    voices = sorted(_all_voice_keys())
    parser = argparse.ArgumentParser(description="AudioBookAI evaluation harness (Week 15)")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("test_data/test_sentences.txt"),
        help="Path to newline-delimited test sentences.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSVs and sample audio.",
    )
    parser.add_argument(
        "--engine",
        choices=("parler", "speecht5"),
        default="parler",
        help="TTS backend (default: parler).",
    )
    parser.add_argument(
        "--voice",
        default="narrator_female",
        choices=voices,
        help="Narrator voice preset (shared keys across engines).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of sentences.",
    )
    parser.add_argument(
        "--save-samples",
        type=int,
        default=2,
        help="How many sentences to save baseline+improved audio for.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    if not args.input.exists():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2

    sentences = _load_sentences(args.input)
    if args.limit is not None:
        sentences = sentences[: args.limit]
    if not sentences:
        print("ERROR: no sentences loaded.", file=sys.stderr)
        return 2

    print(f"Loaded {len(sentences)} test sentences from {args.input}")
    print(f"Engine: {args.engine} | Voice: {args.voice}")
    print("Loading models (first run may download weights)...\n")

    engine = get_tts_engine(args.engine)
    transcriber = WhisperTranscriber()

    report = benchmark(
        engine=engine,
        texts=sentences,
        transcriber=transcriber,
        voice=args.voice,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = args.out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    details = report.to_dataframe()
    summary = report.summary()

    details_path = args.out_dir / "evaluation_results.csv"
    summary_path = args.out_dir / "evaluation_summary.csv"
    details.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n================= Per-sentence results =================")
    cols = ["engine", "mode", "wer", "rtf", "audio_seconds", "num_chunks", "text"]
    with_short = details[cols].copy()
    with_short["text"] = with_short["text"].str.slice(0, 55) + "..."

    print(with_short.to_string(index=False))

    print("\n================= Mode-level summary =================")
    print(summary.to_string(index=False))

    print(f"\nSaving {args.save_samples} baseline/improved audio pairs to {samples_dir}/")
    for i, text in enumerate(sentences[: args.save_samples], 1):
        for mode in ("baseline", "improved"):
            result = engine.synthesize(text, voice=args.voice, preprocess=(mode == "improved"))
            out_path = samples_dir / f"sent{i:02d}_{mode}_{args.engine}_{args.voice}.wav"
            sf.write(str(out_path), result.audio, result.sample_rate)
            print(f"  {out_path}  ({result.duration_seconds:.2f}s)")

    print("\nDone.")
    print(f"  details -> {details_path}")
    print(f"  summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
