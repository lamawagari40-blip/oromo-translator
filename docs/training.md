# Training

Training is performed on Google Colab / Kaggle GPU and resumed from checkpoints stored on Hugging Face Hub.

## Dataset

- Training file: `lstm_trilingual_data_clean.pkl` (repo: `lwagari/saiko-data`)
- Cleaned aligned pairs: **1,505,233**
- Removed noisy / `<unk>` pairs: 147,165
- Vocabulary: **50,004** word-level tokens
- Batch size: **64**

## Hyperparameters

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | `1e-4` |
| Batch size | `64` |
| Dropout | `0.1` |
| Gradient clipping | `1.0` |
| Teacher forcing | `max(0.2, 0.4 - 0.05 * epoch)` (35% → 30% → 25% → 20% floor) |
| Loss | `CrossEntropyLoss(ignore_index=0)` |
| Max epochs | `10` (resumable from checkpoint epoch) |

## Loss Computation (`3_train/loss.py`)

- Position 0 (`<sos>`) is dropped from both logits and target before flattening:
  ```python
  output = output[:, 1:].reshape(-1, output.shape[-1])
  target = target[:, 1:].reshape(-1)
  return criterion(output, target)
