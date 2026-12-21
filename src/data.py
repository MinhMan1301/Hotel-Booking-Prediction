from sklearn.model_selection import train_test_split
import pandas as pd
from src.config import RAW_PATH, TRAIN_PATH, TEST_PATH, TARGET, SEED, TEST_SIZE, DROP_COLS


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
def split_and_save(raw_path=RAW_PATH, target=TARGET):
    df = clean(read_raw_csv(raw_path))
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=df[target]
    )
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    return train, test
