# Telephone-Call Intent Classification — Production Architecture

**Scale:** ~20,000 calls/day (~0.25/s avg, ~2–3/s peak) · **Task:** closed-set 14-intent banking classification · **Audio:** 8 kHz telephony
**Decision:** Cascade (ASR → embeddings → supervised head). **Not** an end-to-end 12B LLM — slower, costlier, and less accurate than a trained head on a fixed label set with labeled data available.

---

## Architecture

```
                 ┌──────────────────────────── offline ────────────────────────────┐
                 │  labeled calls → train classifier (sec) → calibrate → register   │
                 │  Gemma-4-12B (offline only): bootstrap labels for data-poor intents
                 └──────────────────────────────────┬───────────────────────────────┘
                                                     │ model artifact
   call audio (8 kHz)                                ▼
        │            ┌───────────┐     transcript   ┌──────────────┐   768-d   ┌────────────────┐
        └──────────► │  ASR      │ ───────────────► │ embeddinggemma│ ────────► │ classifier     │
                     │ (telephony│   (+ store for   │  -300m (frozen)│          │ LogReg/LinSVM  │
                     │  tuned)   │    audit/QA)     └──────────────┘          │ + calibration  │
                     └───────────┘                                            └───────┬────────┘
                                                                                      │ intent + p(conf)
                                                          ┌───────────────────────────┴───────────┐
                                                          ▼                                         ▼
                                                   p ≥ τ : auto-route                  p < τ : "needs_review"
                                                                                       → human / fallback queue
                                                                                      │
        logs (input, transcript, pred, conf, latency) ──────────────────────────────►  monitoring + retraining
```

---

## Component choices

| Stage | Recommended | Alternatives | Why |
|------|-------------|--------------|-----|
| **ASR** | `faster-whisper` (CTranslate2) on 1 GPU, telephony/8 kHz config | Managed: Google **Chirp 2** / Deepgram / AWS Transcribe; distil-whisper; NeMo | The real cost/latency driver; pick throughput- and telephony-tuned. On-prem favored for banking data residency. |
| **Features** | `embeddinggemma-300m`, **frozen** (Matryoshka 256-d optional) | E5/BGE-small | ~99% achievable already; no fine-tune needed; CPU-friendly, batchable; robust to ASR noise. |
| **Classifier** | Logistic Regression (or linear SVM) + probability calibration | small MLP, gradient boosting | Trains in seconds, sub-ms inference, interpretable, trivially retrained. |
| **Serving** | Batch (post-call analytics) or streaming ASR (live routing) | — | 20k/day is light; one GPU + CPU classifier suffices. |

> **Lean alternative (no transcripts needed):** fine-tune a speech encoder (wav2vec2 / Whisper-encoder) directly for 14-class audio→intent. Default to the cascade because transcripts are valuable for banking QA/audit/compliance.

---

## Abstention plan (closed-set models meet open-world calls)
- **Calibrate** classifier probabilities (Platt / isotonic on a held-out set).
- **Threshold τ**: `p ≥ τ` → auto-route; `p < τ` → `needs_review` queue (human / IVR fallback). Tune τ on the precision/coverage trade-off (e.g., target ≥95% precision on auto-routed).
- **Out-of-scope (OOS) detection:** low max-probability *and/or* low embedding cosine-similarity to all class centroids → OOS, not a forced 14-way guess.
- Track **coverage** (% auto-routed) as a first-class metric alongside accuracy.

## Monitoring plan
- **Log per call:** transcript, predicted intent, confidence, latency, ASR WER proxy, model version.
- **Quality:** weekly human-labeled sample → live accuracy / macro-F1; alert on regression.
- **Drift:** class-distribution shift (PSI), mean-confidence drift, OOS-rate spike, embedding-distribution drift.
- **System:** p50/p95 latency, throughput, GPU util, error/timeout rate, queue depth.
- **Dashboards + alerts** on each; page on accuracy/latency SLO breach.

## Retraining plan
- **Cadence:** scheduled monthly **+** triggered on drift/accuracy-drop alert.
- **Data:** accumulate human-reviewed calls (esp. `needs_review` and OOS) into the labeled pool; bootstrap rare-intent labels offline with Gemma-4-12B, then human-verify.
- **Pipeline:** re-embed → retrain head → re-calibrate → evaluate on a **frozen held-out test** (CV + confusion matrix) → **shadow / canary** vs current → promote only if it wins; keep prior version for instant rollback.
- **Versioning:** pin ASR model, embedder, classifier, and τ together as one release; log version on every prediction.

---

## Non-functional notes
- **Cost:** orders of magnitude below 12B inference; classifier inference effectively free at this scale.
- **Latency:** real-time (routing) → streaming ASR; batch (analytics) → optimize throughput.
- **Compliance:** PII in banking telephony — prefer on-prem ASR or a DPA/region-bound managed service; encrypt at rest/in transit; retention policy on stored audio/transcripts.
- **Reconsider the LLM when:** intents change frequently, labels are scarce, you need generated rationales/multi-intent extraction, or heavy multilingual with little per-language data.

*Blueprint notebook:* `gemma4_embedding_classifier.ipynb` (swap Gemma-4-as-ASR for the production ASR engine).
