import numpy as np
import pandas as pd

def read_file(file_path):
    df = pd.read_csv(file_path)
    return df

if __name__ == "__main__":
    file_path = "./neuroshard_data.csv"
    df = read_file(file_path)
    print(df.head())
    print(df.shape)