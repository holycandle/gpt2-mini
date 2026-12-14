# function to save and load the parameters of model and optimizer
from pathlib import Path

import torch

from config import PARAMETERS_DIR


# to save state_dict of model (and optionally the optimizer) plus metadata
def save_parameters(model, optimizer,
                    filename="gpt2_mini_model_and_optimizer_pretraining.pth",
                    include_optimizer=True,
                    extra=None):
    pth = PARAMETERS_DIR / filename
    pth.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {"model_state_dict": model.state_dict()}
    if include_optimizer and optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        checkpoint.update(extra)

    torch.save(checkpoint, pth)
    return pth


# to load state_dict of model and optimizer
def load_parameters(model, optimizer, pth):
    checkpoint = torch.load(pth)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
