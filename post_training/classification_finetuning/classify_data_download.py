# Downloading and unzipping the SMS spam dataset
import os
import time
import urllib.request
import zipfile
from pathlib import Path


def _download(url, dest, retries=3, timeout=60):
    """Download url to dest, retrying transient failures (e.g. TLS handshake EOF)."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                dest.write_bytes(response.read())
            return
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 2 ** attempt
            print(f"Download failed ({exc}); retrying in {wait}s ...")
            time.sleep(wait)


def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    zip_path = Path(zip_path)
    extracted_path = Path(extracted_path)
    data_file_path = Path(data_file_path)

    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    extracted_path.mkdir(parents=True, exist_ok=True)

    # reuse a previous, complete download if there is one
    if not (zip_path.exists() and zipfile.is_zipfile(zip_path)):
        _download(url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        corrupted = zip_ref.testzip()
        if corrupted is not None:
            raise zipfile.BadZipFile(f"Corrupted member: {corrupted}")
        zip_ref.extractall(extracted_path)

    original_file_path = extracted_path / "SMSSpamCollection"
    os.replace(original_file_path, data_file_path)
    print(f"File downloaded and saved as {data_file_path}")
