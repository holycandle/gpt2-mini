# Splitting the dataset
def random_split(df, train_frac, validation_frac):
    # disorder the DataFrame
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)
    # calculate the index of data division
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    # divide DataFrame
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df





