# the main process of finetuning for spam message classification task
import time

import tiktoken
import torch
from pathlib import Path

from torch.utils.data import DataLoader

from config import PARAMETERS_DIR, gpt_config, device, DATA_DIR, GPT2_DIR
from data_processing.spam_dataset import SpamDataset
from generator import generate_sample
from model.model import GPTModel
from post_training.classification_finetuning.cal_accuracy_loader import calc_accuracy_loader
from post_training.classification_finetuning.train_model import train_classifier_simple
from post_training.gpt_weights_download import download_and_load_gpt2
from post_training.load_gpt_weights import load_weights_into_gpt
from run_utils import start_run

tokenizer = tiktoken.get_encoding("gpt2") # the bpe tokenizer

# load the dataset: train, validation and test
num_workers = 0
batch_size = 8
torch.manual_seed(123)
train_dataset = SpamDataset(
    csv_file=DATA_DIR / "train.csv",
    max_length=None,
    tokenizer=tokenizer
)
val_dataset = SpamDataset(
    csv_file=DATA_DIR / "validation.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)
test_dataset = SpamDataset(
    csv_file=DATA_DIR / "test.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)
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
CHOOSE_MODEL = "gpt2-small (124M)"
BASE_CONFIG = gpt_config(CHOOSE_MODEL)
assert train_dataset.max_length <= BASE_CONFIG["context_length"], (
    f"Dataset length {train_dataset.max_length} exceeds model's context "
    f"length {BASE_CONFIG['context_length']}. Reinitialize data sets with "
    f"`max_length={BASE_CONFIG['context_length']}`"
)
model = GPTModel(BASE_CONFIG)

# load gpt weights
settings, params = download_and_load_gpt2(model_size="124M", models_dir=str(GPT2_DIR))
load_weights_into_gpt(model, params)
model.eval()

# frozen model parameters
for param in model.parameters():
    param.requires_grad = False

# replace the output layer for classification
torch.manual_seed(123)
num_classes = 2
model.out_head = torch.nn.Linear(
    in_features=BASE_CONFIG["emb_dim"],
    out_features=num_classes
)

# enables the lass LayerNorm and Transformer Block to be trained
for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True
for param in model.final_norm.parameters():
    param.requires_grad = True

model.to(device)

start_time = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
num_epochs = 5

# tensorboard writer: one timestamped directory per run, with config.json
run_name = f"{CHOOSE_MODEL}_spam_bs{batch_size}_lr5e-5_epochs{num_epochs}"
writer, run_dir = start_run("classification", run_name, config={
    "model": CHOOSE_MODEL,
    "model_config": BASE_CONFIG,
    "task": "spam classification",
    "trainable": "out_head + last transformer block + final_norm",
    "batch_size": batch_size,
    "num_epochs": num_epochs,
    "lr": 5e-5,
    "weight_decay": 0.1,
    "eval_freq": 50,
    "eval_iter": 5,
    "device": str(device),
})
print(f"TensorBoard run dir: {run_dir}")

# fine-tuning
if __name__ == "__main__":
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=50, eval_iter=5,
        tokenizer=tokenizer, writer=writer
    )
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    # calculate the whole accuracy
    train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=None)
    val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=None)
    test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=None)
    print(f"Train accuracy: {train_accuracy*100:.2f}%")
    print(f"Validation accuracy: {val_accuracy*100:.2f}%")
    print(f"Test accuracy: {test_accuracy*100:.2f}%")

    # save the model parameters
    torch.save(model.state_dict(), PARAMETERS_DIR / "spam_classifier.pth")

writer.close()