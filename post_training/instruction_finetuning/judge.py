# LLM-as-a-judge: use an OpenAI-compatible chat endpoint to score responses
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

from post_training.instruction_finetuning.format_input import format_input

# load JUDGE_BASE_URL / JUDGE_API_KEY / JUDGE_MODEL from .env
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


# querying the judge model (any OpenAI-compatible /chat/completions endpoint)
def query_model(prompt, model, url):
    api_key = os.getenv("JUDGE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "JUDGE_API_KEY is not set: copy .env.sample to .env and fill it in"
        )

    data = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "seed": 123,
    }
    # send a POST request to the given URL
    response = requests.post(
        url,
        json=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        timeout=60,
    )
    response.raise_for_status()
    # convert the response to a dictionary
    response_dict = response.json()
    # return the generated message
    return response_dict["choices"][0]["message"]["content"]


# scoring the model responses with the judge
def generate_model_scores(json_data, json_key, model, url):
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model, url)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue

    return scores
