"""Loss function — Cross-Entropy with padding masked (ignore_index=0)."""

import torch
import torch.nn as nn


def get_criterion(ignore_index=0):
    """Return the Cross-Entropy loss used in training."""
    return nn.CrossEntropyLoss(ignore_index=ignore_index)


def compute_loss(output, target, criterion):
    """Flatten logits + targets and compute the mean token loss.

    output : [B, T, V] logits (position 0 = <sos> prediction, dropped)
    target : [B, T]    token IDs (position 0 = <sos>, dropped)
    """
    output = output[:, 1:].reshape(-1, output.shape[-1])   # drop <sos>
    target = target[:, 1:].reshape(-1)
    return criterion(output, target)


if __name__ == "__main__":
    crit = get_criterion()
    logits = torch.randn(2, 5, 50004)
    trg = torch.randint(1, 50004, (2, 5))
    print("loss:", compute_loss(logits, trg, crit).item())
