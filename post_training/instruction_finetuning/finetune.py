import json
import re
import time

import tiktoken
import torch
from torch.utils.data import DataLoader

from config import DATA_DIR, ROOT, gpt_config, PARAMETERS_DIR, device
from data_processing.random_split import random_split
from generator import generate_sample
from model.model import GPTModel
from post_training.load_gpt_weights import load_weights_into_gpt
from post_training.gpt_weights_download import download_and_load_gpt2
from post_training.instruction_finetuning.collate import custom_collate_fn
from post_training.instruction_finetuning.format_input import format_input
from post_training.instruction_finetuning.instruction_data_download import download_and_load_file
from functools import partial

from post_training.instruction_finetuning.instruction_dataset import InstructionDataset
from pre_training.train_model import train_model
from run_utils import start_run

# define the device
print("Device:", device)

# download and load the instruction data
file_path = DATA_DIR / "instruction-data.json"
url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
data = download_and_load_file(file_path, url)
print("Number of entries:", len(data))

# partitioning the dataset
train_data, val_data, test_data = random_split(data, 0.85, 0.05)

# save the test split so evaluate.py can load it without importing this script
with open(DATA_DIR / "instruction-test-data.json", "w", encoding="utf-8") as file:
    json.dump(test_data, file, indent=4)

# customize the collate function
customized_collate_fn = partial(custom_collate_fn, device=device, allowed_max_length=1024)

# initializing the data loaders
num_workers = 0            
batch_size = 8

torch.manual_seed(123)

# the bpe tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

# load the data
train_dataset = InstructionDataset(train_data, tokenizer)
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=True,
    drop_last=True,
    num_workers=num_workers
)

val_dataset = InstructionDataset(val_data, tokenizer)
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers
)

test_dataset = InstructionDataset(test_data, tokenizer)
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers
)

# load the pretrained model
CHOOSE_MODEL = "gpt2-medium (355M)"
BASE_CONFIG = gpt_config(CHOOSE_MODEL)
model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
settings, params = download_and_load_gpt2(model_size=model_size, models_dir=str(ROOT / "gpt2"))

model = GPTModel(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.to(device)
model.eval()

if __name__ == "__main__":
    # tensorboard writer: one timestamped directory per run, with config.json
    torch.manual_seed(123)
    lr = 5e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    num_epochs = 2
    run_name = f"{CHOOSE_MODEL}_bs{batch_size}_lr{lr:g}_epochs{num_epochs}"
    writer, run_dir = start_run("instruction_finetuning", run_name, config={
        "model": CHOOSE_MODEL,
        "model_config": BASE_CONFIG,
        "dataset": "instruction-data.json (train/val/test = 935/55/110)",
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "lr": lr,
        "warmup_steps": 10,
        "initial_lr": 3e-5,
        "min_lr": 1e-6,
        "eval_freq": 5,
        "eval_iter": 5,
        "max_length": 1024,
        "device": str(device),
    })
    print(f"TensorBoard run dir: {run_dir}")
    try:
        # Instruction finetuning the pretrained LLM
        start_time = time.time()
        train_losses, val_losses, tokens_seen, lrs = train_model(model, train_loader, val_loader, optimizer, device,
                                                            num_epochs=num_epochs, eval_freq=5, eval_iter=5,
                                                            start_context=format_input(val_data[0]),
                                                            tokenizer=tokenizer, warmup_steps=10, initial_lr=3e-05,
                                                            min_lr=1e-6, writer=writer,
                                                            best_checkpoint="gpt2-medium355M-sft_best.pth",
                                                            final_checkpoint=None)
    finally:
        # save the model parameters together with the config,
        # so evaluate.py can rebuild the model without knowing CHOOSE_MODEL
        PARAMETERS_DIR.mkdir(parents=True, exist_ok=True)
        file_name = f"{re.sub(r'[ ()]', '', CHOOSE_MODEL) }-sft.pth"
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": BASE_CONFIG,
            "model_name": CHOOSE_MODEL,
        }, PARAMETERS_DIR / file_name)
        print(f"Model saved as {file_name}")
        writer.close()
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")