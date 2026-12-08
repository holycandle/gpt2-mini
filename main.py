import tiktoken
import torch
from torch.xpu import temperature

from config import BASE_CONFIG
from generator import generate, text_to_token_ids, token_ids_to_text
from model.model import GPTModel

torch.manual_seed(123)
model = GPTModel(BASE_CONFIG)
tokenizer = tiktoken.get_encoding("gpt2") # the bpe tokenizer

start_context = "Every effort moves you"
token_ids = generate(
    model=model,
    idx=text_to_token_ids(start_context, tokenizer),
    max_new_tokens=10,
    context_size=BASE_CONFIG["context_length"],
    temperature=1.5,
    top_k=3
)
print("Output text:\n", token_ids_to_text(token_ids, tokenizer))