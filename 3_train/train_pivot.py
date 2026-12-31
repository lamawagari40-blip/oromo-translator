"""Training entrypoint — load data, resume checkpoint, run epochs.

Usage:
    python -m 3_train.train_pivot
"""

import pickle
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from huggingface_hub import hf_hub_download, HfApi

from backend.model import Vocab, Encoder, Attention, Decoder, Seq2Seq
from backend.config import (
    HF_DATA_REPO, HF_MODEL_REPO, MODEL_FILE, VOCAB_FILE,
    EMB_DIM, HID_DIM, N_LAYERS, DROPOUT,
)

from .loss import get_criterion
from .optimizer import get_optimizer
from .trainer import train_one_epoch
from .validation import make_val_loader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Use cleaned dataset uploaded to Hugging Face
DATASET_FILE = "lstm_trilingual_data_clean.pkl"
LIGHT_FILE = "lstm_trilingual.pt"
HEAVY_FILE = "kaggle_checkpoint.pt"
EPOCHS = 10
BATCH_SIZE = 64
VAL_RATIO = 0.05


class TrilingualDataset(Dataset):
    def __init__(self, src, tgt):
        self.src, self.tgt = src, tgt

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        return torch.tensor(self.src[idx]), torch.tensor(self.tgt[idx])


def collate_fn(batch):
    s, t = zip(*batch)
    return (
        pad_sequence(s, padding_value=0, batch_first=True),
        pad_sequence(t, padding_value=0, batch_first=True),
    )


def main():
    print(f"Using device: {DEVICE}")

    # 1. dataset
    data_path = hf_hub_download(
        HF_DATA_REPO, DATASET_FILE, repo_type="dataset"
    )
    with open(data_path, "rb") as f:
        data = pickle.load(f)

    src, tgt, vocab = data["src"], data["tgt"], data["vocab"]
    INPUT_DIM = OUTPUT_DIM = len(vocab.word2id)
    print(f"Vocab size: {INPUT_DIM} | Pairs: {len(src):,}")

    loader = DataLoader(
        TrilingualDataset(src, tgt),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )

    # 5% held-out validation loader
    val_loader = make_val_loader(
        src, tgt, batch_size=BATCH_SIZE, val_ratio=VAL_RATIO, seed=42
    )
    print(f"Train batches: {len(loader)} | Val batches: {len(val_loader)}")

    # 2. model
    attn = Attention(HID_DIM, HID_DIM)
    enc = Encoder(INPUT_DIM, EMB_DIM, HID_DIM, HID_DIM, DROPOUT)
    dec = Decoder(OUTPUT_DIM, EMB_DIM, HID_DIM, HID_DIM, DROPOUT, attn)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

    optimizer = get_optimizer(model, lr=1e-4)
    criterion = get_criterion(ignore_index=0)

    # 3. resume (heavy checkpoint preferred)
    start_epoch, best_loss = 1, float("inf")
    try:
        heavy_path = hf_hub_download(HF_MODEL_REPO, HEAVY_FILE)
        ck = torch.load(heavy_path, map_location=DEVICE)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = ck.get("epoch", 1)
        best_loss = ck.get("best_loss", float("inf"))
        print(
            f"Resumed: epoch={start_epoch} "
            f"batch={ck.get('batch')} best={best_loss:.4f}"
        )
    except Exception as e:
        print(f"Heavy checkpoint not available ({e}) — starting fresh.")

    # 4. train
    api = HfApi()
    for epoch in range(start_epoch, EPOCHS + 1):
        avg_loss, best_loss, val_loss = train_one_epoch(
            model, loader, optimizer, criterion, DEVICE, epoch,
            val_loader=val_loader,
            api=api, repo_id=HF_MODEL_REPO,
            best_loss=best_loss,
        )
        print(
            f"Epoch {epoch}: avg_loss={avg_loss:.4f} "
            f"| val_loss={val_loss:.4f} "
            f"| best_loss={best_loss:.4f}"
        )


if __name__ == "__main__":
    main()
