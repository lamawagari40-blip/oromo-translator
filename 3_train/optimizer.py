"""Optimizer factory — Adam with the training learning rate (1e-4)."""

import torch.optim as optim


def get_optimizer(model, lr=1e-4):
    """Create Adam optimizer for all trainable parameters."""
    return optim.Adam(model.parameters(), lr=lr)


if __name__ == "__main__":
    import torch.nn as nn
    model = nn.Linear(10, 10)
    opt = get_optimizer(model)
    print("optimizer:", type(opt).__name__, "| lr =", opt.param_groups[0]["lr"])
