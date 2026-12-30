# Evaluation

Saiko is evaluated across **dictionary accuracy**, **robustness**, and **neural baseline quality**.

## 1. Dictionary Evaluation

- **Total entries:** 505,653 aligned pairs in SQLite (`hybrid_dict_million.db`)
- **Directions:** 6 (`om|en`, `en|om`, `am|en`, `en|am`, `om|am`, `am|om`)
- **Confidence on hit:** 100.0%
- **Robustness test:** 200/200 = **100.0%** under case + punctuation perturbations
- **Source breakdown:**
  - 42,739 curated canonical entries
  - 34,932 English-pivot `om↔am` direct pairs
  - Everyday curated phrasebook (all 6 directions)
  - Cleaned corpus pairs without `<unk>` noise

## 2. Dataset Evaluation

- Raw aligned pairs: 1,652,398
- Noisy / `<unk>` pairs removed: 147,165
- Cleaned aligned pairs: **1,505,233**
- Routing tag distribution:
  - `<2en>`: 752,833
  - `<2am>`: 607,880
  - `<2om>`: 144,520

## 3. Neural Model Baseline

The custom PyTorch Seq2Seq model (81,391,188 params, word-level 50,004 vocab) is evaluated on unseen held-out sentences:

- **Training batch loss:** ~0.07 on memorized samples (overfitting)
- **Best validation/checkpoint loss:** ~3.113
- **Held-out BLEU:** 0.00–2.19
- **Held-out chrF++:** 3.38–10.94
- **Mean neural confidence:** ~22–30%

### Known Limitations (Honest Analysis)

1. **Word-level 50,004 vocab** is too sparse for morphologically rich Afaan Oromoo and Amharic; rare forms become `<unk>`.
2. **Domain skew:** corpus is heavily Biblical/MT560/HornMT; daily conversational sentences are underrepresented.
3. **Low resource for `<2om>`** (144k pairs vs 752k for `<2en>`).
4. **Training still in progress** (~Epoch 9); model is not yet converged for open-domain translation.

### Planned Improvements

- Switch from word-level to **subword tokenization (BPE / SentencePiece, 8k–16k vocab)**
- Remove source reversal during training (BiLSTM + attention does not need it)
- Remove target `<2xx>` tag from decoder target sequence
- Add general-domain Oromoo/Amharic data and stronger validation split
- Continue training until validation loss stabilizes

## 4. Evaluation Scripts

- `4_evaluate/evaluate.py`
- `4_evaluate/metrics.py`
- `4_evaluate/error_analysis.py`
- `4_evaluate/confidence.py`
- `4_evaluate/human_evaluation.py`
- `4_evaluate/benchmark.py`
