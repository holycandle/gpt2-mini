import torch

from bpe import batch
from config import GPT_CONFIG_124M
from model import GPTModel

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
logits = model(batch)
print("Output shape:", logits.shape)
print(logits)