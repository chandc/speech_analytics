# speech_analytics

Experiments evaluating **Google Gemma-4-12B-it** and lightweight ML on speech-analytics tasks —
automatic speech recognition (ASR), spoken intent classification, and embedding-based text
classification — benchmarked against dedicated specialist models.

## Notebooks

| Notebook | What it does |
|----------|--------------|
| [`gemma4_speech_recognition.ipynb`](gemma4_speech_recognition.ipynb) | ASR benchmark on **LibriSpeech**. Selectable backend (**distil-whisper** default, **Gemma-4** option), WER/CER with Whisper-style normalization, semantic-similarity analysis, and a multi-model comparison (distil-whisper / Whisper-large-v3 / Gemma-4) on **WER + speed (RTFx)**. |
| [`gemma4_minds14_intent.ipynb`](gemma4_minds14_intent.ipynb) | Zero-shot **spoken intent classification** on **MINDS-14** — Gemma-4 reads the audio and predicts 1 of 14 banking intents. Accuracy, per-intent report, confusion matrix, error analysis with audio playback. |
| [`gemma4_embedding_classifier.ipynb`](gemma4_embedding_classifier.ipynb) | **EmbeddingGemma features + classic ML** for MINDS-14 intents: multiple classifiers with cross-validation, UMAP, learning curve, and a fair **cascade vs end-to-end** comparison against Gemma-4 audio (with diagnostics). |

## Architecture

[`intent_classification_architecture.md`](intent_classification_architecture.md) — a one-page
production design for classifying ~20k telephone-call intents/day: cascade (telephony ASR →
EmbeddingGemma → calibrated classifier), with an abstention / monitoring / retraining plan.

## Key findings

- **Specialist beats generalist for fixed-label tasks:** a small supervised classifier on
  EmbeddingGemma text features rivals/beats zero-shot 12B Gemma-4 on intent — far cheaper and faster.
- **distil-whisper for ASR in production:** purpose-built ASR runs faster-than-real-time (RTFx ≫ 1);
  Gemma-4 (12B) is slower than real-time. Reserve the LLM for offline use (e.g., label bootstrapping).
- **ASR errors often preserve meaning:** semantic similarity between reference and hypothesis stays
  high even at non-trivial WER, which is why the ASR→embedding cascade is robust.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# System dependency for audio decoding (datasets / torchcodec):
#   macOS:  brew install ffmpeg
```

Notebooks use Hugging Face models/datasets (`distil-whisper/distil-large-v3`,
`openai/whisper-large-v3`, `google/gemma-4-12B-it`, `google/embeddinggemma-300m`,
`openslr/librispeech_asr`, `PolyAI/minds14`). Gemma-4-12B requires substantial GPU /
Apple-silicon memory.

> Models, virtualenvs, caches, and `.env` are intentionally excluded (see `.gitignore`).
