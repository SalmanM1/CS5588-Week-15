"""AudioBookAI: Gradio demo (Week 15 final).

Tabs:
    1. Create Audiobook  – TTS with Parler-TTS Mini (default) or legacy SpeechT5
    2. Compare Modes     – baseline vs improved preprocessing (same engine)
    3. Evaluation       – benchmark + CSV-friendly aggregates
    4. About            – Week 15 changelog + responsible AI

Run::

    python app.py
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf


def _load_dotenv(path: Path) -> int:
    if not path.is_file():
        return 0
    loaded = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or not value:
            continue
        if key in os.environ and os.environ[key]:
            continue
        os.environ[key] = value
        loaded += 1
    return loaded


_DOTENV_COUNT = _load_dotenv(Path(__file__).parent / ".env")

if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGINGFACE_HUB_TOKEN"):
    os.environ["HUGGINGFACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]


import gradio as gr

from src.evaluator import WhisperTranscriber, benchmark, compute_wer
from src.parler_engine import PARLER_VOICE_PRESETS
from src.summarizer import Summarizer
from src.tts_factory import get_tts_engine
from src.tts_engine import DEFAULT_VOICE, VOICE_PRESETS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("audiobookai")

if _DOTENV_COUNT:
    logger.info(".env loaded: %d variable(s) applied to os.environ", _DOTENV_COUNT)
if os.environ.get("HF_TOKEN"):
    t = os.environ["HF_TOKEN"]
    logger.info(
        "Hugging Face auth: using HF_TOKEN (%s)",
        t[:4] + "..." + t[-4:] if len(t) > 10 else "***",
    )
else:
    logger.info("Hugging Face auth: no HF_TOKEN set.")


_TRANSCRIBER: WhisperTranscriber | None = None
_SUMMARIZER: Summarizer | None = None


def get_transcriber() -> WhisperTranscriber:
    global _TRANSCRIBER
    if _TRANSCRIBER is None:
        _TRANSCRIBER = WhisperTranscriber()
    return _TRANSCRIBER


def get_summarizer() -> Summarizer:
    global _SUMMARIZER
    if _SUMMARIZER is None:
        _SUMMARIZER = Summarizer()
    return _SUMMARIZER


def _voice_choices(engine: str) -> List[Tuple[str, str]]:
    eng = (engine or "parler").lower()
    if eng == "speecht5":
        return [
            (f"{name} — {cfg['description']}", name) for name, cfg in VOICE_PRESETS.items()
        ]
    return [(f"{name} — Parler conditioning", name) for name in PARLER_VOICE_PRESETS]


_ENGINE_LABELS = [
    ("Parler-TTS Mini (Week 15 — recommended)", "parler"),
    ("SpeechT5 + HiFi-GAN (Week 14 legacy)", "speecht5"),
]


def _format_metrics(
    synth_seconds: float,
    audio_seconds: float,
    rtf: float,
    num_chunks: int,
    wer_score: float | None,
    engine_id: str,
) -> str:
    wer_str = f"{wer_score * 100:.1f}%" if wer_score is not None else "n/a"
    eng_name = "Parler-TTS Mini" if engine_id == "parler" else "SpeechT5"
    return (
        f"**TTS engine:** {eng_name}  \n"
        f"**Synthesis time:** {synth_seconds:.2f}s  \n"
        f"**Audio duration:** {audio_seconds:.2f}s  \n"
        f"**Real-time factor:** {rtf:.2f}x (lower is faster)  \n"
        f"**Chunks synthesized:** {num_chunks}  \n"
        f"**Round-trip WER:** {wer_str}"
    )


def create_audiobook(
    text: str,
    engine_backend: str,
    voice: str,
    use_preprocessing: bool,
    summarize_first: bool,
    executive_listen: bool,
    summary_ratio: float,
    run_whisper: bool,
    export_wav: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[
    Tuple[int, np.ndarray],
    str,
    str,
    str,
    str | None,
]:
    if not text or not text.strip():
        raise gr.Error("Please paste some text to narrate.")

    if executive_listen:
        summarize_first = True

    progress(0.0, desc="Starting...")
    engine = get_tts_engine(engine_backend)

    working_text = text
    if summarize_first:
        progress(0.1, desc="Summarizing with DistilBART...")
        working_text = get_summarizer().summarize(text, ratio=summary_ratio)

    label = "Parler-TTS" if engine.engine_id == "parler" else "SpeechT5"
    progress(0.35, desc=f"Synthesizing speech ({label})...")
    result = engine.synthesize(working_text, voice=voice, preprocess=use_preprocessing)

    spoken_text = " ".join(result.chunks).strip() or working_text

    transcript = ""
    wer_score = None
    if run_whisper:
        progress(0.78, desc="Transcribing with Whisper for round-trip WER...")
        transcript = get_transcriber().transcribe(result.audio, result.sample_rate)
        wer_score = compute_wer(spoken_text, transcript)

    progress(0.95, desc="Finalizing...")
    metrics = _format_metrics(
        result.synthesis_seconds,
        result.duration_seconds,
        result.real_time_factor,
        result.num_chunks,
        wer_score,
        result.engine,
    )

    wav_path: str | None = None
    if export_wav and len(result.audio):
        fd, wav_path = tempfile.mkstemp(prefix="audiobookai_", suffix=".wav")
        os.close(fd)
        sf.write(wav_path, result.audio, result.sample_rate)

    progress(1.0, desc="Done.")
    return (
        (result.sample_rate, result.audio),
        spoken_text,
        transcript or "_(skipped)_",
        metrics,
        wav_path,
    )


def compare_modes(
    text: str,
    engine_backend: str,
    voice: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[
    Tuple[int, np.ndarray],
    Tuple[int, np.ndarray],
    str,
    str,
    str,
]:
    if not text or not text.strip():
        raise gr.Error("Please paste some text to narrate.")

    engine = get_tts_engine(engine_backend)
    transcriber = get_transcriber()

    progress(0.0, desc="Baseline synthesis...")
    baseline = engine.synthesize(text, voice=voice, preprocess=False)
    progress(0.3, desc="Baseline transcription...")
    baseline_tx = transcriber.transcribe(baseline.audio, baseline.sample_rate)
    baseline_ref = " ".join(baseline.chunks).strip() or text
    baseline_wer = compute_wer(baseline_ref, baseline_tx)

    progress(0.55, desc="Improved synthesis...")
    improved = engine.synthesize(text, voice=voice, preprocess=True)
    progress(0.85, desc="Improved transcription...")
    improved_tx = transcriber.transcribe(improved.audio, improved.sample_rate)
    improved_ref = " ".join(improved.chunks).strip() or text
    improved_wer = compute_wer(improved_ref, improved_tx)

    progress(1.0, desc="Done.")

    eng = "Parler-TTS Mini" if engine.engine_id == "parler" else "SpeechT5"
    comparison = (
        f"*Engine: **{eng}***\n\n"
        "| Metric | Baseline (raw) | Improved (normalized + chunked) |\n"
        "|---|---|---|\n"
        f"| Round-trip WER | **{baseline_wer * 100:.1f}%** | **{improved_wer * 100:.1f}%** |\n"
        f"| Synthesis time | {baseline.synthesis_seconds:.2f}s | {improved.synthesis_seconds:.2f}s |\n"
        f"| Audio duration | {baseline.duration_seconds:.2f}s | {improved.duration_seconds:.2f}s |\n"
        f"| RTF | {baseline.real_time_factor:.2f}x | {improved.real_time_factor:.2f}x |\n"
        f"| Chunks | {baseline.num_chunks} | {improved.num_chunks} |\n"
    )
    delta = (baseline_wer - improved_wer) * 100
    comparison += f"\n**WER delta:** {delta:+.1f} percentage points (positive = improved is better)\n"

    return (
        (baseline.sample_rate, baseline.audio),
        (improved.sample_rate, improved.audio),
        baseline_tx,
        improved_tx,
        comparison,
    )


def run_benchmark(
    engine_backend: str,
    voice: str,
    limit: int,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    test_path = Path("test_data/test_sentences.txt")
    if not test_path.exists():
        raise gr.Error(f"Test data file missing: {test_path}")

    with test_path.open("r", encoding="utf-8") as f:
        sentences = [
            line.strip()
            for line in f
            if line.strip() and not line.strip().startswith("#")
        ]
    if limit > 0:
        sentences = sentences[:limit]

    engine = get_tts_engine(engine_backend)
    progress(0.05, desc=f"Benchmarking {len(sentences)} sentences ({engine.engine_id})...")
    report = benchmark(
        engine=engine,
        texts=sentences,
        transcriber=get_transcriber(),
        voice=voice,
    )
    progress(1.0, desc="Done.")

    details = report.to_dataframe()
    summary = report.summary()
    sub = summary[summary["engine"] == engine.engine_id] if not summary.empty else summary

    headline = "### Benchmark complete (see tables below)."
    try:
        if not sub.empty:
            b_wer = float(sub.loc[sub["mode"] == "baseline", "mean_wer"].values[0])
            i_wer = float(sub.loc[sub["mode"] == "improved", "mean_wer"].values[0])
            delta_pp = (b_wer - i_wer) * 100
            headline = (
                f"### Benchmark — **{engine.engine_id}**\n"
                f"- **Mean WER (baseline):** {b_wer * 100:.1f}%\n"
                f"- **Mean WER (improved):** {i_wer * 100:.1f}%\n"
                f"- **Absolute improvement:** {delta_pp:+.1f} percentage points\n"
                f"- **Sentences evaluated:** {len(sentences)}"
            )
    except (KeyError, IndexError, ValueError):
        pass

    return details, summary, headline


def load_sample_book() -> str:
    path = Path("test_data/sample_book.txt")
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def load_stress_line() -> str:
    path = Path("test_data/test_sentences.txt")
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            return s
    return ""


ABOUT_MD = """
# AudioBookAI (Week 15 final)

**CS 5588 — Foundation Models for Speech, Music, and Sound AI**

## What changed since Week 14
- **Parler-TTS Mini** is now the default narrator: description-conditioned speech
  with stronger prosody than SpeechT5 on long-form prose.
- **SpeechT5 + HiFi-GAN** remains available as a **legacy** engine for A/B comparison.
- **Executive listen**: summarize with DistilBART, then narrate **only** the summary.
- **Export**: download the generated mix as a `.wav` from the Create tab.
- **Summarizer** uses `AutoModelForSeq2SeqLM` (compatible with **transformers 5.x**).

## Pipeline
1. *(Optional)* DistilBART summary.
2. Text normalization + sentence chunking (improved mode).
3. **Parler-TTS** or **SpeechT5** synthesis.
4. *(Optional)* Whisper round-trip WER.

## Responsible AI
- **Copyright:** you must have rights to any text you paste. Bundled samples are
  public domain (Alice in Wonderland).
- **Voice cloning:** this app uses **synthetic** speakers only (no user voice upload).
- **Misuse:** do not use generated audio to impersonate real people.

## AI tools disclosure
- **Cursor / Claude:** implementation and refactoring.
- **Hugging Face Hub:** Parler-TTS Mini, SpeechT5, Whisper, DistilBART, CMU x-vectors.
"""


def _map_engine_from_radio(pretty: str) -> str:
    for p, bid in _ENGINE_LABELS:
        if p == pretty:
            return bid
    return "parler"


def build_ui() -> gr.Blocks:
    default_engine = "parler"
    v0 = _voice_choices(default_engine)

    with gr.Blocks(title="AudioBookAI") as demo:
        gr.Markdown(
            "# AudioBookAI\n"
            "### Week 15 — Parler-TTS Mini by default · SpeechT5 legacy · executive listen · WAV export"
        )

        with gr.Tabs():
            with gr.Tab("Create Audiobook"):
                with gr.Row():
                    with gr.Column(scale=2):
                        engine_create = gr.Radio(
                            choices=[c[0] for c in _ENGINE_LABELS],
                            value=_ENGINE_LABELS[0][0],
                            label="TTS engine",
                            info="Parler = Week 15 default. SpeechT5 = Week 14 baseline for comparison.",
                        )
                        text_in = gr.Textbox(
                            label="Text to narrate",
                            placeholder="Paste a book chapter, article, or passage...",
                            lines=12,
                            value=load_sample_book(),
                        )
                        with gr.Row():
                            btn_alice = gr.Button("Load Alice sample", size="sm")
                            btn_stress = gr.Button("Load stress-test sentence", size="sm")
                        with gr.Row():
                            voice_dd = gr.Dropdown(choices=v0, value=DEFAULT_VOICE, label="Narrator")
                            preprocess_chk = gr.Checkbox(
                                value=True,
                                label="Improved preprocessing",
                                info="Expand numbers, currency, abbreviations; chunk for long text.",
                            )
                        executive_chk = gr.Checkbox(
                            value=False,
                            label="Executive listen (summarize, then narrate summary only)",
                            info="Forces summarization. Ideal for long docs → short spoken brief.",
                        )
                        with gr.Row():
                            summarize_chk = gr.Checkbox(
                                value=False,
                                label="Summarize first (preview mode)",
                            )
                            summary_ratio = gr.Slider(
                                minimum=0.1,
                                maximum=0.6,
                                value=0.3,
                                step=0.05,
                                label="Summary length ratio",
                            )
                        with gr.Row():
                            whisper_chk = gr.Checkbox(value=True, label="Whisper round-trip (WER)")
                            export_chk = gr.Checkbox(
                                value=False,
                                label="Offer WAV download",
                                info="Writes a temp file you can download after generation.",
                            )
                        generate_btn = gr.Button("Generate audiobook", variant="primary")
                    with gr.Column(scale=1):
                        audio_out = gr.Audio(label="Narration", type="numpy")
                        metrics_md = gr.Markdown("_Metrics will appear here._")
                        wav_file = gr.File(label="Download WAV")

                with gr.Accordion("Processed text (what the TTS saw)", open=False):
                    processed_out = gr.Textbox(
                        label="Processed text", lines=6, interactive=False
                    )
                with gr.Accordion("Whisper transcript", open=False):
                    transcript_out = gr.Textbox(label="Transcript", lines=4, interactive=False)

                def _on_engine_change(label: str):
                    bid = _map_engine_from_radio(label)
                    return gr.Dropdown(choices=_voice_choices(bid), value=DEFAULT_VOICE)

                engine_create.change(_on_engine_change, inputs=[engine_create], outputs=[voice_dd])

                btn_alice.click(lambda: load_sample_book(), outputs=[text_in])
                btn_stress.click(lambda: load_stress_line(), outputs=[text_in])

                def _gen_wrap(
                    text,
                    eng_lbl,
                    voice,
                    pre,
                    sum_first,
                    exec_l,
                    ratio,
                    whisper,
                    export,
                    progress=gr.Progress(track_tqdm=False),
                ):
                    return create_audiobook(
                        text,
                        _map_engine_from_radio(eng_lbl),
                        voice,
                        pre,
                        sum_first,
                        exec_l,
                        ratio,
                        whisper,
                        export,
                        progress,
                    )

                generate_btn.click(
                    _gen_wrap,
                    inputs=[
                        text_in,
                        engine_create,
                        voice_dd,
                        preprocess_chk,
                        summarize_chk,
                        executive_chk,
                        summary_ratio,
                        whisper_chk,
                        export_chk,
                    ],
                    outputs=[audio_out, processed_out, transcript_out, metrics_md, wav_file],
                )

            with gr.Tab("Compare Modes"):
                gr.Markdown(
                    "Same **engine**, two preprocessing modes. Whisper measures round-trip WER."
                )
                engine_cmp = gr.Radio(
                    choices=[c[0] for c in _ENGINE_LABELS],
                    value=_ENGINE_LABELS[0][0],
                    label="TTS engine",
                )
                compare_text = gr.Textbox(
                    label="Text",
                    value=(
                        "Dr. Smith met Mr. Jones on St. Patrick's Day in 2026. "
                        "The book cost $24.99 and was 15% off. NASA and the API "
                        "team celebrated with approximately 3 kg of cake."
                    ),
                    lines=5,
                )
                voice_cmp = gr.Dropdown(choices=v0, value=DEFAULT_VOICE, label="Narrator")
                engine_cmp.change(_on_engine_change, inputs=[engine_cmp], outputs=[voice_cmp])
                compare_btn = gr.Button("Run comparison", variant="primary")
                with gr.Row():
                    baseline_audio = gr.Audio(label="Baseline (raw)", type="numpy")
                    improved_audio = gr.Audio(label="Improved", type="numpy")
                with gr.Row():
                    baseline_tx = gr.Textbox(label="Baseline transcript", lines=3)
                    improved_tx = gr.Textbox(label="Improved transcript", lines=3)
                comparison_md = gr.Markdown()

                def _cmp_wrap(tx, eng_lbl, voc, progress=gr.Progress(track_tqdm=False)):
                    return compare_modes(tx, _map_engine_from_radio(eng_lbl), voc, progress)

                compare_btn.click(
                    _cmp_wrap,
                    inputs=[compare_text, engine_cmp, voice_cmp],
                    outputs=[baseline_audio, improved_audio, baseline_tx, improved_tx, comparison_md],
                )

            with gr.Tab("Evaluation"):
                gr.Markdown("Benchmark `test_data/test_sentences.txt` (baseline vs improved per sentence).")
                engine_ev = gr.Radio(
                    choices=[c[0] for c in _ENGINE_LABELS],
                    value=_ENGINE_LABELS[0][0],
                    label="TTS engine",
                )
                eval_voice = gr.Dropdown(choices=v0, value=DEFAULT_VOICE, label="Narrator")
                engine_ev.change(_on_engine_change, inputs=[engine_ev], outputs=[eval_voice])
                eval_limit = gr.Slider(minimum=1, maximum=20, value=5, step=1, label="Sentence limit")
                eval_btn = gr.Button("Run benchmark", variant="primary")
                eval_headline = gr.Markdown()
                eval_summary = gr.Dataframe(label="Summary (by engine × mode)", interactive=False)
                eval_details = gr.Dataframe(label="Per-sentence detail", interactive=False, wrap=True)

                def _ev_wrap(eng_lbl, voc, lim, progress=gr.Progress(track_tqdm=False)):
                    return run_benchmark(_map_engine_from_radio(eng_lbl), voc, lim, progress)

                eval_btn.click(
                    _ev_wrap,
                    inputs=[engine_ev, eval_voice, eval_limit],
                    outputs=[eval_details, eval_summary, eval_headline],
                )

            with gr.Tab("About"):
                gr.Markdown(ABOUT_MD)

    return demo


def main() -> None:
    demo = build_ui()
    demo.queue()
    demo.launch(
        server_name="127.0.0.1",
        inbrowser=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
