from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


# Read datasets
def read_raw_csv(path, **options):
    df = pd.read_csv(path, **options)
    return df

