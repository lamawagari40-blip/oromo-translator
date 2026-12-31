"""Validation utilities — 5% held-out split + validation loss computation."""

import random
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


class TrilingualDataset(Dataset):
    def __init__(self, src, tgt):
        self.src, self.tgt = src, tgt

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return torch.tensor(self.src[i]), torch.tensor(self.tgt[i])


def collate_fn(batch):
    s, t = zip(*batch)
    return (
        pad_sequence(s, padding_value=0, batch_first=True),
        pad_sequence(t, padding_value=0, batch_first=True),
    )


def split_train_val(src, tgt, val_ratio=0.05, seed=42):
    """Reproducible 95/5 train/validation split."""
    random.seed(seed)
    n = len(src)
    idx = list(range(n))
    random.shuffle(idx)
    n_val = int(n * val_ratio)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return (
        [src[i] for i in train_idx], [tgt[i] for i in train_idx],
        [src[i] for i in val_idx],   [tgt[i] for i in val_idx],
    )


def make_val_loader(src, tgt, batch_size=64, val_ratio=0.05, seed=42):
    """Return only the validation DataLoader (for evaluation)."""
    _, _, va_src, va_tgt = split_train_val(src, tgt, val_ratio, seed)
    return DataLoader(
        TrilingualDataset(va_src, va_tgt),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )


def validation_loss(model, val_loader, criterion, device):
    """Token-weighted mean Cross-Entropy on the validation set (eval mode)."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for src, trg in val_loader:
            src, trg = src.to(device), trg.to(device)
            out = model(src, trg, teacher_forcing_ratio=1.0)
            out = out[:, 1:].reshape(-1, out.shape[-1])
            tgt = trg[:, 1:].reshape(-1)
            loss = criterion(out, tgt)
            n_tok = (tgt != 0).sum().item()
            total_loss += loss.item() * n_tok
            total_tokens += n_tok
    return total_loss / max(total_tokens, 1)
