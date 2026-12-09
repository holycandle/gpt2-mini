# Downloading the dataset
import json
import urllib.request
from pathlib import Path


def download_and_load_file(file_path, url):
    file_path = Path(file_path)
    if not file_path.exists():
        # make sure the parent directory (data/) exists on a fresh clone
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    else:
        with open(file_path, "r", encoding="utf-8") as file:
            text_data = file.read()
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data
