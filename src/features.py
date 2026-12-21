from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import TARGET, NUM_COLS, CAT_COLS, MIN_FREQ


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
