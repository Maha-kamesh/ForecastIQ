# data_cleaner.py

import pandas as pd

def clean_data(df):

    # remove duplicates
    df = df.drop_duplicates()

    # remove empty rows
    df = df.dropna(how="all")

    # safe numeric conversion
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            pass

    # fill numeric missing values
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # fill text missing values
    txt_cols = df.select_dtypes(include=["object"]).columns

    for col in txt_cols:
        mode_vals = df[col].mode()
        if len(mode_vals) > 0:
            df[col] = df[col].fillna(mode_vals[0])

    return df