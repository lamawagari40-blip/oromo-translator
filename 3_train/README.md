# 3_train — Training Package

Full training loop for the Saiko Seq2Seq model (Bi-LSTM + Bahdanau attention).

## Files

| File | Purpose |
|---|---|
| `train_pivot.py` | Runnable entrypoint — loads dataset, resumes checkpoint, runs epochs |
| `trainer.py` | `train_one_epoch()` — forward, loss, clip, optimizer step, Smart Save |
| `loss.py` | `CrossEntropyLoss(ignore_index=0)` + `compute_loss()` helper |
| `optimizer.py` | Adam, learning rate **1e-4** |
| `scheduler.py` | Optional `ReduceLROnPlateau` (not used in main run) |
| `checkpoint.py` | Dual save (light 326 MB, heavy 977 MB) + Smart Save upload |
| `train_sample.py` | Smoke test on a tiny subset |
| `configs/training.yaml` | All hyperparameters |

## Hyperparameters

| Item | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | **1e-4** |
| Batch size | **64** |
| Epochs | **10** |
| Dropout | 0.1 |
| Gradient clipping | 1.0 |
| Loss | Cross-Entropy, `ignore_index = 0` (`<pad>`) |
| Teacher forcing | `max(0.2, 0.4 − 0.05×epoch)` → **35 → 30 → 25 → 20 %** |
| Parameters | **81,391,188** |

## MLOps — Dual checkpointing

| File | Size | Purpose |
|---|---|---|
| `lstm_trilingual.pt` | **326 MB** | weights only — Streamlit inference |
| `kaggle_checkpoint.pt` | **977 MB** | weights + Adam state + epoch + batch + best_loss |

**Smart Save:** both files upload to `lwagari/saiko-lstm-model` only when
`loss < best_loss`. This protects the best model from being overwritten.

**Resume:** on restart, the script reads the heavy checkpoint and skips
already-processed batches (`if i < start_batch: continue`).

## Training run facts

| Item | Value |
|---|---|
| Dataset | 1,652,398 aligned pairs |
| Vocabulary | 50,004 tokens |
| Best single-batch loss | **3.1130** |
| Epoch-2 average loss | **3.8815** |
| Current state | ~Epoch 8, Batch 14,100 |
| Hardware | Kaggle T4×2 / Colab T4 |

## Usage

```bash
python -m 3_train.train_pivot
