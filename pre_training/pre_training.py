import tiktoken
import torch

from config import BASE_CONFIG, DATA_DIR, device
from data_processing.dataloader import create_dataloader_v1
from model.model import GPTModel
from pre_training.train_model import train_model
from run_utils import start_run

# training hyperparameters
batch_size = 12
num_epochs = 10
eval_freq = 50
eval_iter = 5
warmup_steps = 50
peak_lr = 4e-4
initial_lr = 3e-5
min_lr = 1e-6

torch.manual_seed(123)
model = GPTModel(BASE_CONFIG)
model.to(device)
# the optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.1)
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
    batch_size=batch_size,
    max_length=BASE_CONFIG["context_length"],
    stride=BASE_CONFIG["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

# dataloader for validation
val_loader = create_dataloader_v1(
    val_data,
    batch_size=batch_size,
    max_length=BASE_CONFIG["context_length"],
    stride=BASE_CONFIG["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

# tensorboard writer: one timestamped directory per run, with config.json
run_name = (f"gpt2-small_ctx{BASE_CONFIG['context_length']}_bs{batch_size}"
            f"_lr{peak_lr:g}_warmup{warmup_steps}")
writer, run_dir = start_run("pretraining", run_name, config={
    "model": "GPT-2 small (BASE_CONFIG)",
    "model_config": BASE_CONFIG,
    "batch_size": batch_size,
    "context_length": BASE_CONFIG["context_length"],
    "stride": BASE_CONFIG["context_length"],
    "peak_lr": peak_lr,
    "initial_lr": initial_lr,
    "min_lr": min_lr,
    "warmup_steps": warmup_steps,
    "num_epochs": num_epochs,
    "eval_freq": eval_freq,
    "eval_iter": eval_iter,
    "train_ratio": train_ratio,
    "dataset": file_path.name,
    "tokens_total": total_tokens,
    "device": str(device),
})
print(f"TensorBoard run dir: {run_dir}")

# start training
train_losses, val_losses, tokens_seen, lrs = train_model(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs, eval_freq=eval_freq, eval_iter=eval_iter,
    start_context=start_context, tokenizer=tokenizer,
    warmup_steps=warmup_steps, initial_lr=initial_lr, min_lr=min_lr,
    writer=writer)
writer.close()

# export CSV + PNG/PDF figures from the TensorBoard run
# (wrapped so a plotting problem never discards a finished training run)
try:
    from pre_training.plot_metrics import plot_metrics
    png_path, pdf_path = plot_metrics(run_dir)
    print(f"Plots saved to {png_path} and {pdf_path}")
except Exception as exc:
    print(f"Plotting skipped: {exc}")
