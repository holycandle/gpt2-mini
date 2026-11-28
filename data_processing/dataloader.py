# A data loader to generate batches with input-with pairs
import tiktoken
from torch.utils.data import DataLoader

from data_processing.dataset import GPTDatasetV1


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")                       #A
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)      #B
    dataloader = DataLoader(
          dataset,
          batch_size=batch_size,
          shuffle=shuffle,
          drop_last=drop_last,                                        #C
          num_workers=0                                               #D
    )

    return dataloader