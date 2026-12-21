from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TARGET = "is_canceled"

# Feature groups (from EDA, after data.clean)
NUM_COLS = [
    "lead_time", "arrival_date_year", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "days_in_waiting_list", "adr", "required_car_parking_spaces", "total_of_special_requests",
]
CAT_COLS = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type", "customer_type", "agent",
]
MIN_FREQ = 50  # groups with < 50 rows in train -> "infrequent" (rare agent/country)


# Row-level fixes (no statistics -> same result on train, test and API input)
def prepare(df):
    df = df.copy()
    # agent is an ID code -> categorical; missing = booked without agent
    df["agent"] = df["agent"].astype("Int64").astype(str).replace("<NA>", "none")
    df["country"] = df["country"].fillna("unknown")
    df["children"] = df["children"].fillna(0)
    return df


# Split features / target
def split_xy(df):
    df = prepare(df)
    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET] if TARGET in df else None
    return X, y


# Scale numerical + one-hot categorical
def build_preprocessor():
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_FREQ, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])


# Fit on train only, then save
def fit_and_save(train_path="data/processed/train.csv", out_path="models/preprocessor.joblib"):
    train_df = pd.read_csv(ROOT / train_path)
    X_train, y_train = split_xy(train_df)

    preprocessor = build_preprocessor().fit(X_train)

    out = ROOT / out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out)
    return preprocessor
