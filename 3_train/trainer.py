"""Training loop — Seq2Seq with teacher forcing, gradient clipping, Smart Save,
and 5% held-out validation loss tracking.
"""

import torch
import torch.nn as nn

from .loss import get_criterion, compute_loss
from .optimizer import get_optimizer
from .checkpoint import smart_save
from .validation import validation_loss


def tf_ratio_for_epoch(epoch):
    """Teacher forcing ratio: 35% → 30% → 25% → 20% (floor)."""
    return max(0.2, 0.4 - (epoch * 0.05))


def train_one_epoch(model, loader, optimizer, criterion, device, epoch,
                    val_loader=None, api=None, repo_id=None,
                    best_loss=float("inf")):
    """Train for one full epoch.

    Returns:
        (avg_train_loss, best_loss, val_loss)
        val_loss is NaN if no val_loader was provided.
    """
    model.train()
    tf_ratio = tf_ratio_for_epoch(epoch)
    epoch_loss = 0.0
    n_batches = 0

    print(f"\n--- Epoch {epoch} | TF Ratio: {tf_ratio*100:.0f}% ---")

    for i, (src, trg) in enumerate(loader):
        src = src.to(device)
        trg = trg.to(device)

        optimizer.zero_grad()

        # Seq2Seq forward with teacher forcing
        outputs = model(src, trg, teacher_forcing_ratio=tf_ratio)

        loss = compute_loss(outputs, trg, criterion)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        epoch_loss += loss.item()
        n_batches += 1

        if i % 100 == 0:
            print(f"Epoch {epoch} | Batch {i} | Loss: {loss.item():.4f}")

        # Smart Save every 1000 batches
        if i % 1000 == 0 and i > 0:
            best_loss, saved = smart_save(
                model, optimizer, loss.item(), best_loss,
                epoch=epoch, batch=i + 1,
                api=api, repo_id=repo_id,
            )
            if not saved:
                print(f"  Loss {loss.item():.4f} > Best {best_loss:.4f} — skipped")

    avg_loss = epoch_loss / max(n_batches, 1)
    print(f"--- Epoch {epoch} Complete | Average Loss: {avg_loss:.4f} ---")

    # --- 5% held-out validation loss ---
    if val_loader is not None:
        val_loss = validation_loss(model, val_loader, criterion, device)
        print(f"--- Epoch {epoch} | Val Loss: {val_loss:.4f} ---")
    else:
        val_loss = float("nan")
        print(f"--- Epoch {epoch} | Val Loss: skipped (no val_loader) ---")

    return avg_loss, best_loss, val_loss
