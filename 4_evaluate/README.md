# 4_evaluate — Evaluation Package

Metrics, held-out evaluation, confidence calibration, error analysis.

## Files

| File | Purpose |
|---|---|
| `metrics.py` | BLEU, chrF++, TER, exact match, bootstrap 95% CI |
| `evaluate.py` | Main held-out evaluation loop per direction |
| `confidence.py` | Mean softmax confidence + calibration |
| `error_analysis.py` | Automatic error category counts |
| `human_evaluation.py` | Human-eval sheet (adequacy 1–5 · fluency 1–5) |
| `benchmark.py` | Quick 10-per-direction benchmark |

## Metrics

| Metric | Range | Notes |
|---|---|---|
| **BLEU** | 0–100 | sacrebleu default (4-gram), bootstrap 95% CI (500 resamples, seed 42) |
| **chrF++** | 0–100 | word_order=2, better for Ethiopic morphology |
| **TER** | 0–100+ | lower is better |
| **Exact match** | 0–100% | punctuation-stripped equality |
| **Mean confidence** | 0–100% | mean softmax probability of chosen tokens |

## Held-out results (57 leakage-audited items)

| Direction | n | BLEU [95% CI] | chrF++ | TER | Mean conf |
|---|---|---|---|---|---|
| om → en | 10 | 2.35 [1.02–3.40] | 21.42 | 129.6 | 26.2% |
| en → om | 9 | 1.19 [0.89–1.52] | 19.37 | 168.6 | 27.1% |
| am → en | 10 | 3.88 [2.67–4.32] | 29.64 | 100.0 | 32.3% |
| en → am | 8 | 0.73 [0.40–1.01] | 15.26 | 468.8 | 24.2% |
| om → am | 10 | 0.25 [0.00–0.30] | 5.39 | 521.1 | 16.3% |
| am → om | 10 | 0.00 [0.00–0.00] | 10.02 | 200.0 | 25.6% |

## Seen vs held-out (memorization gap)

| Direction | Seen BLEU | Held-out BLEU | Gap |
|---|---|---|---|
| om → en | 33.72 | 2.35 | 31.37 |
| en → om | 36.37 | 1.19 | 35.18 |
| am → en | 23.40 | 3.88 | 19.52 |

## Calibration

Mean confidence tracks BLEU almost monotonically:
- am→en 3.88 ↔ 32.3 % confidence (highest)
- om→am 0.25 ↔ 16.3 % confidence (lowest)

Softmax probability is therefore a meaningful uncertainty signal.

## Error categories

`empty_output` · `punctuation_only` · `repeated_glyph` · `too_long` · `latin_in_amharic` · `ethiopic_in_latin`

## Human evaluation

30-item sheet (`human_eval_sheet.csv`) rated by 2–3 native speakers on:
- **adequacy** (meaning preserved) 1–5
- **fluency** (grammaticality) 1–5

## Known notes

- No held-out validation split during training → `best_loss = 3.1130` is in-domain.
- Held-out evaluation is post-hoc on 57 curated, leakage-audited items.
- Adding 5% validation split + epoch-average `best_val_loss` is the top improvement.
