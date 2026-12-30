# Evaluation

Saiko is evaluated with standard machine translation metrics plus robustness checks.

## Metrics

- **BLEU**
- **chrF++**
- **TER** (Translation Edit Rate)
- Exact match and length ratio for dictionary entries
- Confidence calibration

## Benchmarks

- Seen vs held-out splits
- Dictionary robustness test (200/200 = 100%)
- Garbage-output guards
- Script-banning masks (prevent wrong alphabet output)

## Scripts

- `4_evaluate/evaluate.py`
- `4_evaluate/metrics.py`
- `4_evaluate/error_analysis.py`
- `4_evaluate/confidence.py`
- `4_evaluate/human_evaluation.py`
- `4_evaluate/benchmark.py`

## Results

Reports and plots will be stored in:

- `4_evaluate/results/`
- `4_evaluate/plots/`
- `4_evaluate/reports/`
