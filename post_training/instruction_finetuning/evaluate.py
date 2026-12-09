# generating test set responses and evaluating them with an LLM judge
import json
import os

import tiktoken
import torch
from tqdm import tqdm

from config import DATA_DIR, PARAMETERS_DIR, device
from generator import generate, text_to_token_ids, token_ids_to_text
from model.model import GPTModel
from post_training.instruction_finetuning.format_input import format_input
from post_training.instruction_finetuning.judge import generate_model_scores

# 0) load the fine-tuned weights and the test split.
checkpoint_path = PARAMETERS_DIR / "gpt2-medium355M-sft.pth"
if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"{checkpoint_path} not found: run finetune.py first"
    )

checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
BASE_CONFIG = checkpoint["config"]
model = GPTModel(BASE_CONFIG)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

tokenizer = tiktoken.get_encoding("gpt2")

with open(DATA_DIR / "instruction-test-data.json", "r", encoding="utf-8") as file:
    test_data = json.load(file)

# 1) generate responses for the test set with the fine-tuned model
for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
    input_text = format_input(entry)

    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=256,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256,
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)
    response_text = generated_text[len(input_text):].replace("### Response:", "").strip()

    test_data[i]["model_response"] = response_text

responses_path = DATA_DIR / "instruction-data-with-response.json"
with open(responses_path, "w", encoding="utf-8") as file:
    json.dump(test_data, file, indent=4)
print(f"Saved responses to {responses_path}")

# 2) score the responses with the judge model
judge_model = os.getenv("JUDGE_MODEL")
judge_base_url = os.getenv("JUDGE_BASE_URL")
if not judge_model or not judge_base_url:
    raise RuntimeError(
        "JUDGE_MODEL / JUDGE_BASE_URL are not set: fill them in .env"
    )
judge_url = judge_base_url.rstrip("/") + "/chat/completions"

scores = generate_model_scores(test_data, "model_response", judge_model, judge_url)
print(f"Number of scores: {len(scores)} of {len(test_data)}")
if scores:
    print(f"Average score: {sum(scores)/len(scores):.2f}\n")
