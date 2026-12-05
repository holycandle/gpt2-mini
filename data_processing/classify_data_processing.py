from pathlib import Path

import pandas as pd

from data_processing.classify_data_download import download_and_unzip_spam_data
from data_processing.create_balanced_dataset import create_balanced_dataset
from data_processing.random_split import random_split
from data_processing.spam_dataset import SpamDataset
from post_training.post_training import tokenizer

# anchor every data path to the project's data/ directory,
# independent of the current working directory
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
zip_path = DATA_DIR / "sms_spam_collection.zip"
extracted_path = DATA_DIR / "sms_spam_collection"
data_file_path = extracted_path / "SMSSpamCollection.tsv"

# download the data used for classify fine tuning
download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)

# read data with pandas
df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])

# balance the data
balanced_df = create_balanced_dataset(df)
print(balanced_df["Label"].value_counts())

# transform the label to integer
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

# divide the data into three part of train, validation and test respectfully
train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)

# save the data as csv
train_df.to_csv(DATA_DIR / "train.csv", index=None)
validation_df.to_csv(DATA_DIR / "validation.csv", index=None)
test_df.to_csv(DATA_DIR / "test.csv", index=None)
print(f"Saved train/validation/test csv to {DATA_DIR}")

# initialize the data set: train, validation and test
train_dataset = SpamDataset(
    csv_file="train.csv",
    max_length=None,
    tokenizer=tokenizer
)
val_dataset = SpamDataset(
    csv_file="validation.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)
test_dataset = SpamDataset(
    csv_file="test.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)
