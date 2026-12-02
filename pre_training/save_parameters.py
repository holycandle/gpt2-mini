# function to save and load the parameters of model and optimizer
from pathlib import Path

import torch

# to save state_dict of model and optimizer
def save_parameters(model, optimizer):
    ROOT = Path(__file__).resolve().parents[1]      # 项目根
    pth = ROOT / "parameters" / "model_and_optimizer.pth"
    pth.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, pth)
    return pth

# to load state_dict of model and optimizer
def load_parameters(model, optimizer, pth):
    checkpoint = torch.load(pth)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

