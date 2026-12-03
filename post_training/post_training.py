import tiktoken

from config import gpt_config, device
from generator import generate_sample
from model.model import GPTModel
from load_gpt_weights import load_weights_into_gpt, params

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