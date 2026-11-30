import tiktoken
import torch
from torch.utils.tensorboard import SummaryWriter

from config import GPT_CONFIG_124M
from data_processing.dataloader import create_dataloader_v1
from generator import generate_text_simple, text_to_token_ids, token_ids_to_text
from model.model import GPTModel
from pre_training.train_model import train_model_simple

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
# the optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
# the bpe tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

start_context = "Every effort moves you"

# load the pretraining text
file_path = "..//data//hegel_science_of_logic.txt"
with open(file_path, "r", encoding="utf-8") as file:
    text_data = file.read()
total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data))
print("Characters:", total_characters)
print("Tokens:", total_tokens)
train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

# dataloader for training
train_loader = create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

#dataloader for validation
val_loader = create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

# tensorboard writer
writer = SummaryWriter("../logs_train", comment="hegel_text")

# start training
num_epochs = 10
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs, eval_freq=5, eval_iter=1,
    start_context="Every effort moves you", tokenizer=tokenizer,
    writer=writer
)
writer.close()