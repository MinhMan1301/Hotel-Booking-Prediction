from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


# Read datasets
def read_raw_csv(path, **options):
    df = pd.read_csv(path, **options)
    return df

#Split datasets
def split_and_save(raw_path, target):
    df = read_raw_csv(ROOT / raw_path)
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[target]
    )
    train.to_csv(ROOT / "data/processed/train.csv", index=False)
    test.to_csv(ROOT / "data/processed/test.csv", index=False)
    return train, test