import pandas as pd
# Creating a balanced dataset
def create_balanced_dataset(df):
    # count the number of the spam message
    num_spam = df[df["Label"] == "spam"].shape[0]
    # resize the normal message number to line with the spam message
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    # concatenate the normal message and spam message
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])
    return balanced_df
