# Splitting the dataset (works for pandas DataFrame/Series, lists, tuples, ...)
import random


def random_split(data, train_frac, validation_frac, seed=123):
    # shuffle: keep pandas' original behavior for DataFrames,
    # fall back to a position shuffle for any other sequence type
    if hasattr(data, "sample"):         # pandas DataFrame / Series
        data = data.sample(frac=1, random_state=seed).reset_index(drop=True)
    else:                               # list, tuple, ...
        indices = list(range(len(data)))
        random.Random(seed).shuffle(indices)
        data = [data[i] for i in indices]

    # calculate the index of data division
    train_end = int(len(data) * train_frac)
    validation_end = train_end + int(len(data) * validation_frac)

    # divide the data
    train_data = data[:train_end]
    validation_data = data[train_end:validation_end]
    test_data = data[validation_end:]

    return train_data, validation_data, test_data
