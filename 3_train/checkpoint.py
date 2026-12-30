"""Checkpointing — dual save + Smart Save + Hugging Face upload.

Light checkpoint : lstm_trilingual.pt      (weights only, ~326 MB)
Heavy checkpoint : kaggle_checkpoint.pt    (weights + optimizer + state, ~977 MB)

Smart Save: upload when loss improves OR periodically so the live app
always receives updated light weights.
"""

import torch
from huggingface_hub import HfApi

LIGHT_FILE = "lstm_trilingual.pt"
HEAVY_FILE = "kaggle_checkpoint.pt"


def save_light(model, path=LIGHT_FILE):
    """Save weights only (for Streamlit inference)."""
    model_to_save = model.module if hasattr(model, "module") else model
    torch.save(model_to_save.state_dict(), path)
    return path


def save_heavy(model, optimizer, epoch, batch, best_loss, path=HEAVY_FILE):
    """Save full training state (for crash-proof resume)."""
    model_to_save = model.module if hasattr(model, "module") else model
    torch.save({
        "model_state_dict": model_to_save.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "batch": batch,
        "best_loss": best_loss,
    }, path)
    return path


def smart_save(model, optimizer, loss, best_loss, epoch, batch,
               light_path=LIGHT_FILE, heavy_path=HEAVY_FILE,
               api=None, repo_id=None):
    """Save light + heavy checkpoints.

    Improvements over previous version:
    - Saves whenever loss improves.
    - Also saves/uploaded light weights every 1000 batches so the live app
      is not stuck on an old checkpoint if loss fluctuates.
    """
    improved = loss < best_loss
    periodic = (batch % 1000 == 0)

    if not improved and not periodic:
        return best_loss, False

    new_best = min(best_loss, loss) if improved else best_loss

    save_light(model, light_path)
    save_heavy(model, optimizer, epoch, batch, new_best, heavy_path)

    if api is not None and repo_id is not None:
        api.upload_file(
            path_or_fileobj=light_path,
            path_in_repo=LIGHT_FILE,
            repo_id=repo_id,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=heavy_path,
            path_in_repo=HEAVY_FILE,
            repo_id=repo_id,
            repo_type="model",
        )

    return new_best, True


if __name__ == "__main__":
    import torch.nn as nn
    m = nn.Linear(10, 10)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    print("light:", save_light(m, "/tmp/test_light.pt"))
    print("heavy:", save_heavy(m, opt, 1, 1000, 3.113, "/tmp/test_heavy.pt"))
