import tiktoken
import torch
from torch.utils.tensorboard import SummaryWriter

from config import BASE_CONFIG, DATA_DIR, LOGS_DIR, ROOT, device
from data_processing.dataloader import create_dataloader_v1
from model.model import GPTModel
from pre_training.train_model import train_model

torch.manual_seed(123)
model = GPTModel(BASE_CONFIG)
model.to(device)
# the optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
# the bpe tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

start_context = "Every effort moves you"

# load the pretraining text
file_path = DATA_DIR / "hegel_science_of_logic.txt"
if not file_path.exists():
    raise FileNotFoundError(
        f"{file_path} not found: put the pretraining text in data/"
    )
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
    batch_size=12,
    max_length=BASE_CONFIG["context_length"],
    stride=BASE_CONFIG["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

#dataloader for validation
val_loader = create_dataloader_v1(
    val_data,
    batch_size=12,
    max_length=BASE_CONFIG["context_length"],
    stride=BASE_CONFIG["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

# tensorboard writer
writer = SummaryWriter(LOGS_DIR / "pre_training", comment="hegel_text")

# start training
num_epochs = 10
train_losses, val_losses, tokens_seen, lrs = train_model(model, train_loader, val_loader, optimizer, device,
                                                    num_epochs=num_epochs, eval_freq=50, eval_iter=5,
                                                    start_context="Every effort moves you", tokenizer=tokenizer,
                                                    warmup_steps=50, initial_lr=3e-05, min_lr=1e-6, writer=writer)
writer.close()

# export CSV + PNG/PDF figures from the TensorBoard run
# (wrapped so a plotting problem never discards a finished training run)
try:
    from pre_training.plot_metrics import plot_metrics
    png_path, pdf_path = plot_metrics(LOGS_DIR / "pre_training", ROOT / "figures" / "pre_training")
    print(f"Plots saved to {png_path} and {pdf_path}")
except Exception as exc:
    print(f"Plotting skipped: {exc}")