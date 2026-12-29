"""Optional learning-rate scheduler.

The main training run used a *constant* LR = 1e-4.
A ReduceLROnPlateau scheduler is included for future runs — it halves
the LR if the epoch-average loss does not improve for 1 epoch.
"""

import torch.optim as optim


def get_scheduler(optimizer, mode="min", factor=0.5, patience=1):
    """ReduceLROnPlateau — halve LR after `patience` epochs without improvement."""
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=mode, factor=factor, patience=patience
    )


if __name__ == "__main__":
    import torch.nn as nn
    model = nn.Linear(10, 10)
    opt = optim.Adam(model.parameters(), lr=1e-4)
    sch = get_scheduler(opt)
    print("scheduler:", type(sch).__name__, "| current lr =", opt.param_groups[0]["lr"])
