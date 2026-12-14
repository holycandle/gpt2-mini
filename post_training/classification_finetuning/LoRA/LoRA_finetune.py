# the main process of LoRA finetuning for spam message classification task
import time

import tiktoken
import torch
from torch.utils.data import DataLoader

from config import DATA_DIR, PARAMETERS_DIR, gpt_config, GPT2_DIR, device
from data_processing.spam_dataset import SpamDataset
from model.model import GPTModel
from post_training.classification_finetuning.LoRA.LoRALayer import replace_linear_with_lora
from post_training.classification_finetuning.cal_accuracy_loader import calc_accuracy_loader
from post_training.classification_finetuning.train_model import train_classifier_simple
from post_training.gpt_weights_download import download_and_load_gpt2
from post_training.load_gpt_weights import load_weights_into_gpt
from run_utils import start_run

# bpe tokenizer
tokenizer = tiktoken.get_encoding("gpt2") # the bpe tokenizer

# load datasets: train, validation and test (run classify_data_processing.py to prepare the data)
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
print(f"{len(train_loader)} training batches")
print(f"{len(val_loader)} validation batches")
print(f"{len(test_loader)} test batches")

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

# replace the output layer for classification
torch.manual_seed(123)
num_classes = 2
model.out_head = torch.nn.Linear(
    in_features=BASE_CONFIG["emb_dim"],
    out_features=num_classes
)

# frozen the original parameter
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters before: {total_params:,}")

for param in model.parameters():
    param.requires_grad = False

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters after: {total_params:,}")

# apply LinearWithLoRA Layer
rank, alpha = 16, 16
replace_linear_with_lora(model, rank=rank, alpha=alpha)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable LoRA parameters: {total_params:,}")
model.to(device)

# baseline accuracy before LoRA: the classifier head is a frozen random layer,
# so this should be close to chance level (~50%)
train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=10)
val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=10)
print(f"Baseline train accuracy: {train_accuracy*100:.2f}%")
print(f"Baseline val accuracy: {val_accuracy*100:.2f}%")

# main part of LoRA_finetune
start_time = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)

num_epochs = 5
# tensorboard writer: one timestamped directory per run, with config.json
run_name = (f"{CHOOSE_MODEL}_lora-r{rank}-a{alpha}_spam_bs{batch_size}"
            f"_lr5e-5_epochs{num_epochs}")
writer, run_dir = start_run("lora_classification", run_name, config={
    "model": CHOOSE_MODEL,
    "model_config": BASE_CONFIG,
    "task": "spam classification (LoRA)",
    "lora_rank": rank,
    "lora_alpha": alpha,
    "lora_scaling": alpha,   # older-book style: alpha * (xAB), not alpha/rank
    "trainable_lora_params": total_params,
    "batch_size": batch_size,
    "num_epochs": num_epochs,
    "lr": 5e-5,
    "weight_decay": 0.1,
    "eval_freq": 50,
    "eval_iter": 5,
    "baseline_train_acc": train_accuracy,
    "baseline_val_acc": val_accuracy,
    "device": str(device),
})
print(f"TensorBoard run dir: {run_dir}")
writer.add_scalar("accuracy/baseline_train", train_accuracy, 0)
writer.add_scalar("accuracy/baseline_val", val_accuracy, 0)
try:
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=50, eval_iter=5,
        tokenizer=tokenizer, writer=writer
    )

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes")

    # full-dataset accuracy after LoRA fine-tuning
    train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=None)
    val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=None)
    test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=None)
    print(f"Train accuracy: {train_accuracy*100:.2f}%")
    print(f"Validation accuracy: {val_accuracy*100:.2f}%")
    print(f"Test accuracy: {test_accuracy*100:.2f}%")
    writer.add_text("final_metrics",
                    f"train {train_accuracy*100:.2f}% | "
                    f"val {val_accuracy*100:.2f}% | "
                    f"test {test_accuracy*100:.2f}%")
finally:
    # save only the LoRA tensors (small); reload after re-applying LoRA layers
    lora_state = {k: v.detach().cpu() for k, v in model.state_dict().items()
                  if ".lora." in k}
    PARAMETERS_DIR.mkdir(parents=True, exist_ok=True)
    lora_path = PARAMETERS_DIR / "lora_spam_classifier.pth"
    torch.save({"lora_state_dict": lora_state, "rank": rank, "alpha": alpha}, lora_path)
    print(f"Saved {len(lora_state)} LoRA tensors to {lora_path.name}")
    writer.close()

