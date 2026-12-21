import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"      # hide TF info/warning logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # hide oneDNN message

from functools import lru_cache
import json
import joblib
import pandas as pd
import keras
from src.config import MODELS_DIR, TEST_PATH
from src.features import split_xy


# Load model + preprocessor + metadata once (cached -> the API does not reload per request)
@lru_cache(maxsize=1)
def load_artifacts(models_dir=MODELS_DIR):
    model = keras.models.load_model(models_dir / "model.keras")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    metadata = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))
    return model, preprocessor, metadata


# Predict on raw booking rows (DataFrame or list of dicts, same columns as the raw data)
def predict(rows):
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    model, preprocessor, metadata = load_artifacts()

    X, _ = split_xy(df)
    A = preprocessor.transform(X).astype("float32")
    proba = model.predict(A, verbose=0).ravel()

    result = pd.DataFrame({
        "cancel_proba": proba.round(4),
        "will_cancel": (proba >= metadata["threshold"]).astype(int),
    }, index=df.index)
    result.attrs["threshold"] = metadata["threshold"]
    result.attrs["model_version"] = metadata["model_version"]
    return result


# Quick check: python -m src.predict
if __name__ == "__main__":
    sample = pd.read_csv(TEST_PATH).head(5)
    print(predict(sample).join(sample["is_canceled"]))
