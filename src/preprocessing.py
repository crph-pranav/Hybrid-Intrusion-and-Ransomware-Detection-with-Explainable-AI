import numpy as np


def clean_dataset(df, label_column):

    # Remove duplicates
    df = df.drop_duplicates()

    # Replace infinities
    df = df.replace([np.inf, -np.inf], np.nan)

    # Drop nulls
    df = df.dropna()

    # Clean label column if exists
    if label_column in df.columns:
        df[label_column] = df[label_column].astype(str).str.strip().str.upper()

    return df