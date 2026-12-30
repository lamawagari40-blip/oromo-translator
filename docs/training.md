# Training

Training is done separately on Google Colab / Kaggle GPU and resumed from checkpoints stored on Hugging Face.

## Hyperparameters

- Optimizer: Adam
- Learning rate: `1e-4`
- Batch size: 64
- Dropout: 0.1
- Gradient clipping: 1.0
- Teacher forcing: 35% → 20%

## Checkpoints

- Light inference weights (`lstm_trilingual.pt`, ~326 MB)
- Heavy resume checkpoint (`kaggle_checkpoint.pt`, ~977 MB)
- Both stored on Hugging Face (`lwagari/saiko-lstm-model`)

## Resume / MLOps

- Dual checkpoints
- Smart Save (only keep improvements)
- Crash-proof resume (Epoch + Batch + optimizer state)
- Training logs uploaded every 5,000 batches

## Scripts

- `3_train/train_pivot.py`
- `3_train/trainer.py`
- `3_train/optimizer.py`
- `3_train/scheduler.py`
- `3_train/checkpoint.py`
