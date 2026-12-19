from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# Columns to drop (from EDA)
ID_COLS = ["name", "email", "phone-number", "credit_card"]
LEAK_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes"]
MISSING_COLS = ["company"]
DROP_COLS = ID_COLS + LEAK_COLS + MISSING_COLS


# Read datasets
def read_raw_csv(path, **options):
    df = pd.read_csv(path, **options)
    return df

# Clean datasets (row-level rules only, no statistics -> no leakage)
def clean(df):
    df = df.drop(columns=DROP_COLS)

    # Invalid values
    total_guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[total_guests > 0]                       # 0 guests
    df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]  # negative / extreme adr
    df["meal"] = df["meal"].replace("Undefined", "SC")

    # Duplicates (after dropping identity & leakage cols)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return df

#Split datasets
def split_and_save(raw_path, target):
    df = clean(read_raw_csv(ROOT / raw_path))
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[target]
    )
    train.to_csv(ROOT / "data/processed/train.csv", index=False)
    test.to_csv(ROOT / "data/processed/test.csv", index=False)
    return train, test