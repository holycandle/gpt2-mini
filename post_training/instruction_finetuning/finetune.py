import tiktoken
import torch
from torch.utils.data import DataLoader
from config import DATA_DIR, gpt_config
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

# define the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# download and load the instruction data
file_path = DATA_DIR / "instruction-data.json"
url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
data = download_and_load_file(file_path, url)
print("Number of entries:", len(data))

# partitioning the dataset
train_data, val_data, test_data = random_split(data, 0.85, 0.05)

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
settings, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

model = GPTModel(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.eval()

torch.manual_seed(123)
input_text = format_input(val_data[0])
print(input_text)

generate_sample(model, tokenizer, device, start_context="I love you")

