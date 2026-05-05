# AudioBookAI

**CS 5588 — Week 15**

**What’s new vs Week 14**

- **Parler-TTS Mini** (`parler-tts/parler-tts-mini-v1`) is the **default** narrator: description-conditioned speech with stronger prosody on long-form text.
- **SpeechT5 + HiFi-GAN** stays available as **Week 14 legacy** for A/B comparison on the same UI.
- **Executive listen**: DistilBART summarizes, then TTS reads **only** the summary.
- **WAV export** from the Create tab (optional checkbox).
- **Summarizer** uses `AutoModelForSeq2SeqLM` (works on **transformers 5.x**; the old `pipeline("summarization")` task id was removed).
- **`evaluate.py --engine parler|speecht5`** and CSV columns include **`engine`**.

Paste any text — book chapter, article, notes — and get narration plus optional **Whisper** round-trip **WER**. Runs on **CPU**; first Parler run downloads ~1 GB+ of weights.

---

## Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open the URL Gradio prints (often `http://127.0.0.1:7860`). Pick **Parler-TTS Mini** or **SpeechT5** on each tab.

### Benchmark

```bash
python evaluate.py --engine parler --limit 3
python evaluate.py --engine speecht5 --voice deep_voice --limit 5
```

Artifacts: `outputs/evaluation_results.csv`, `outputs/evaluation_summary.csv`, `outputs/samples/*.wav`.

---

## Pipeline

```
 text
   → (optional) DistilBART summary  [executive listen / preview]
   → normalize + sentence chunking  [improved mode]
   → Parler-TTS Mini  OR  SpeechT5 + HiFi-GAN
   → (optional) Whisper → WER
```

| Role | Model |
|------|--------|
| TTS (default) | [`parler-tts/parler-tts-mini-v1`](https://huggingface.co/parler-tts/parler-tts-mini-v1) via [`parler-tts`](https://pypi.org/project/parler-tts/) |
| TTS (legacy) | [`microsoft/speecht5_tts`](https://huggingface.co/microsoft/speecht5_tts) + [`speecht5_hifigan`](https://huggingface.co/microsoft/speecht5_hifigan) |
| SpeechT5 speakers | [`Matthijs/cmu-arctic-xvectors`](https://huggingface.co/datasets/Matthijs/cmu-arctic-xvectors) (zip download) |
| Summarizer | [`sshleifer/distilbart-cnn-12-6`](https://huggingface.co/sshleifer/distilbart-cnn-12-6) |
| ASR / WER | [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) |

Parler outputs **44.1 kHz** float audio; SpeechT5 outputs **16 kHz**. Whisper evaluation resamples as needed.

---

## Voices

Six shared preset **keys** (`narrator_female`, `narrator_male`, …): **Parler** uses a fixed natural-language **description** per key; **SpeechT5** uses a CMU Arctic **x-vector** index.

---

## Project layout

```
.
├── app.py
├── evaluate.py
├── requirements.txt
├── src/
│   ├── text_processing.py
│   ├── synthesis_types.py   # SynthesisResult + TTSEngine protocol
│   ├── tts_factory.py       # get_tts_engine("parler"|"speecht5")
│   ├── parler_engine.py
│   ├── tts_engine.py        # SpeechT5
│   ├── summarizer.py
│   └── evaluator.py
├── test_data/