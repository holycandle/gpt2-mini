import tiktoken
import torch
from torch.utils.data import DataLoader

from config import gpt_config, device
from data_processing.classify_data_processing import train_dataset, val_dataset, test_dataset
from generator import generate_sample
from model.model import GPTModel
from load_gpt_weights import load_weights_into_gpt, params

# load the dataset: train, validation and test
num_workers = 0
batch_size = 8
torch.manual_seed(123)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    drop_last=True
)
val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)
test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

# initialize the gpt model (gpt2-small by default)
cfg = gpt_config("gpt2-small (124M)")
gpt = GPTModel(cfg)
gpt.eval()
# load gpt weights
load_weights_into_gpt(gpt, params)
gpt.to(device)

tokenizer = tiktoken.get_encoding("gpt2") # the bpe tokenizer
start_context = "Every effort moves you"
print(generate_sample(gpt, tokenizer, device, start_context))