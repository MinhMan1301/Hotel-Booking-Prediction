from datetime import datetime, timezone
import numpy as np
import pandas as pd
from src.config import TRAIN_PATH, TEST_PATH, LOGS_DIR, NUM_COLS, PSI_ALERT
from src.features import prepare


# Append each prediction to logs/predictions.csv (input + output + time)
def log_predictions(rows, result, path=LOGS_DIR / "predictions.csv"):
    df = pd.DataFrame(rows).reset_index(drop=True)
    log = pd.concat([df, result.reset_index(drop=True)], axis=1)
    log.insert(0, "timestamp", datetime.now(timezone.utc).isoformat())
    log["model_version"] = result.attrs.get("model_version")
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, mode="a", header=not path.exists(), index=False)


# PSI: how much a numeric column's distribution moved vs train (0 = same)
def psi(reference, current, bins=10):
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # almost constant column -> skip
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference.dropna(), edges)[0] / reference.notna().sum()
    cur = np.histogram(current.dropna(), edges)[0] / current.notna().sum()
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


# Drift report: new data (e.g. logged API inputs) vs train
def drift_report(current_df, reference_path=TRAIN_PATH):
    reference = prepare(pd.read_csv(reference_path))
    current = prepare(current_df)
    report = pd.DataFrame({
        "feature": NUM_COLS,
        "psi": [round(psi(reference[c], current[c]), 4) for c in NUM_COLS],
    })
    report["drift"] = report["psi"] > PSI_ALERT
    return report.sort_values("psi", ascending=False, ignore_index=True)


# Quick check: python -m src.monitor  (test vs train -> expect no drift)
if __name__ == "__main__":
    print(drift_report(pd.read_csv(TEST_PATH)))
