# Evaluation Protocol

This document defines how Saiko evaluates **dictionary accuracy**, **neural fallback quality**, and **system performance**.

## 1. Dictionary Evaluation

| Metric | Method | Target / Baseline |
|---|---|---|
| Dictionary size | `SELECT COUNT(*) FROM dict` | 1,396,133 aligned entries |
| Direction coverage | Keys across `om\|en`, `en\|om`, `am\|en`, `en\|am`, `om\|am`, `am\|om` | All 6 directions |
| Exact hit confidence | `dictionary_exact` / `dictionary_phrase` | 100.0% |
| Robustness | 200 perturbed keys (case + punctuation) | 200/200 = 100.0% |
| Lookup latency | Execution monitor `inference_ms` | < 5 ms typical |

## 2. Neural Fallback Evaluation

Evaluated on unseen/held-out sentences that miss the dictionary.

| Metric | What it measures | Current Baseline (Epoch 9) |
|---|---|---|
| BLEU | n-gram similarity | 0.00 – 2.19 |
| chrF++ | Character + word n-gram quality | 3.38 – 10.94 |
| TER | Translation edit distance | tracked in `4_evaluate/metrics.py` |
| Neural confidence | Mean softmax token probability | ~22% – 31% |
| Fallback rate | % requests routed to `neural_model` | monitored via `ExecutionMonitor` |
| Failure rate | % requests returning `failed` | monitored via `ExecutionMonitor` |
| Latency | Neural inference time | ~900 – 1200 ms |

## 3. Execution & System Metrics

Recorded via `5_serve/monitoring.py` (`ExecutionMonitor`) and displayed in the UI **Translation execution report**:

- `direction`
- `selected_engine`
- `dictionary_match`
- `model_loaded`
- `model_invoked`
- `inference_ms`
- `output_generated`
- `error_status`

### Verifiable Evidence

- Dictionary path shows `Model invoked: False`, `Dictionary match: True`, latency **~0.4 – 2 ms**.
- Neural path shows `Model invoked: True`, `Dictionary match: False`, latency **~1000+ ms**.

## 4. Automated Testing Plan

| Test File | Purpose |
|---|---|
| `tests/test_dictionary.py` | Exact + partial dictionary lookups |
| `tests/test_neural_fallback.py` | Dictionary miss invokes neural model (mocked) |
| `tests/test_model_loading.py` | Model/vocab/dictionary loader checks |
| `tests/test_confidence.py` | Confidence caps, thresholds, script validation |
| `tests/test_translation_pipeline.py` | End-to-end routing labels |
| `tests/test_error_handling.py` | Empty input, same language, failed generation |

## 5. Human Evaluation (Optional)

For open-domain sentences, record:

- Fluency (1–5)
- Adequacy / meaning preservation (1–5)
- Script correctness (pass/fail)
- Whether a dictionary override would be preferred

## 6. Known Limitations & Next Steps

1. **Word-level 50,004 vocabulary** creates `<unk>` for inflected Oromo/Amharic words → planned switch to **subword BPE / SentencePiece (8k–16k)**.
2. **Domain skew** toward Biblical/MT560/HornMT text → need more daily conversational data.
3. **Low `<2om>` resource** (144k pairs vs 752k `<2en>`).
4. **Neural confidence is uncalibrated** → needs held-out calibration once training converges.
5. **Training still in progress** (Epoch 9, best loss 3.113).
