import json
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, f1_score, fbeta_score, precision_score,
                             recall_score, accuracy_score, confusion_matrix)
from src.config import TEST_PATH, THRESHOLD_RULE, RECALL_TARGET


# Pick the threshold on CV predictions (never on test)
def best_threshold(y_true, proba, rule=THRESHOLD_RULE, recall_target=RECALL_TARGET):
    grid = np.arange(0.05, 0.81, 0.01)
    if rule == "recall":
        # highest threshold that still reaches the recall target -> fewest bookings to review
        ok = [t for t in grid if recall_score(y_true, proba >= t) >= recall_target]
        return float(max(ok)) if ok else float(grid[0])
    scores = [fbeta_score(y_true, proba >= t, beta=2) for t in grid]
    return float(grid[np.argmax(scores)])


# Metrics for one set of predictions
def evaluate(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "f2": round(float(fbeta_score(y_true, pred, beta=2)), 4),
        "flagged_rate": round(float(pred.mean()), 4),  # share of bookings staff must review
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


# Re-check the saved model in models/ on test (no retraining)
if __name__ == "__main__":
    from src.predict import predict
    test_df = pd.read_csv(TEST_PATH)
    result = predict(test_df)
    print(json.dumps(evaluate(test_df["is_canceled"], result["cancel_proba"].values,
                              result.attrs["threshold"])))
