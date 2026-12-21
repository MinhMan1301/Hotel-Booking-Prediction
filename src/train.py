from pathlib import Path
from datetime import datetime, timezone
import json
import joblib
import numpy as np
import pandas as pd
import keras
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, f1_score, fbeta_score, precision_score,
                             recall_score, accuracy_score, confusion_matrix)
from src.features import split_xy, build_preprocessor, NUM_COLS, CAT_COLS

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
EPOCHS = 50
BATCH_SIZE = 512

# Threshold rule: staff review flagged bookings -> missing a cancel (FN) costs more than a false alarm (FP)
THRESHOLD_RULE = "recall"   # "recall" (reach RECALL_TARGET) or "f2" (F-beta with beta=2)
RECALL_TARGET = 0.90


# Keras MLP for binary classification
def build_model(n_inputs):
    model = keras.Sequential([
        keras.Input(shape=(n_inputs,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    return model


# Pick the threshold on CV predictions (never on test)
def best_threshold(y_true, proba, rule=THRESHOLD_RULE, recall_target=RECALL_TARGET):
    grid = np.arange(0.05, 0.81, 0.01)
    if rule == "recall":
        # highest threshold that still reaches the recall target -> fewest bookings to review
        ok = [t for t in grid if recall_score(y_true, proba >= t) >= recall_target]
        return float(max(ok)) if ok else float(grid[0])
    scores = [fbeta_score(y_true, proba >= t, beta=2) for t in grid]
    return float(grid[np.argmax(scores)])


# K-fold on train: preprocessor is fit inside each fold -> no leakage
def cross_validate(X_train, y_train, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X_train))  # out-of-fold predictions
    fold_scores, best_epochs = [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        pre = build_preprocessor().fit(X_tr)
        A_tr = pre.transform(X_tr).astype("float32")
        A_val = pre.transform(X_val).astype("float32")

        model = build_model(A_tr.shape[1])
        early = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5,
                                              restore_best_weights=True)
        hist = model.fit(A_tr, y_tr.values, validation_data=(A_val, y_val.values),
                         epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[early], verbose=0)

        proba = model.predict(A_val, verbose=0).ravel()
        oof[val_idx] = proba
        best_epochs.append(int(np.argmax(hist.history["val_auc"])) + 1)
        fold_scores.append({"fold": fold,
                            "auc": roc_auc_score(y_val, proba),
                            "f1": f1_score(y_val, proba >= 0.5)})
        print(f"Fold {fold}: AUC={fold_scores[-1]['auc']:.4f}  F1={fold_scores[-1]['f1']:.4f}  "
              f"best_epoch={best_epochs[-1]}")

    cv = pd.DataFrame(fold_scores)
    print(f"CV mean: AUC={cv['auc'].mean():.4f} ± {cv['auc'].std():.4f}  "
          f"F1={cv['f1'].mean():.4f} ± {cv['f1'].std():.4f}")
    return cv, oof, best_epochs


# Metrics on test (evaluated only once, at the end)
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


# Full pipeline: CV -> refit on full train -> test once -> save artifacts
def train_and_save(train_path="data/processed/train.csv",
                   test_path="data/processed/test.csv", out_dir="models"):
    keras.utils.set_random_seed(SEED)
    X_train, y_train = split_xy(pd.read_csv(ROOT / train_path))
    X_test, y_test = split_xy(pd.read_csv(ROOT / test_path))

    # 1. K-fold on train
    cv, oof, best_epochs = cross_validate(X_train, y_train)
    threshold = best_threshold(y_train, oof)
    n_epochs = int(np.mean(best_epochs))
    print(f"Threshold ({THRESHOLD_RULE}, from CV): {threshold:.2f} | epochs for final model: {n_epochs}")

    # 2. Refit preprocessor + model on the full train
    preprocessor = build_preprocessor().fit(X_train)
    A_train = preprocessor.transform(X_train).astype("float32")
    model = build_model(A_train.shape[1])
    model.fit(A_train, y_train.values, epochs=n_epochs, batch_size=BATCH_SIZE, verbose=0)

    # 3. Evaluate once on test
    A_test = preprocessor.transform(X_test).astype("float32")
    test_metrics = evaluate(y_test, model.predict(A_test, verbose=0).ravel(), threshold)
    print("Test:", json.dumps(test_metrics))

    # 4. Save artifacts (used by the API)
    out = ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    metadata = {
        "target": "is_canceled",
        "numeric_features": NUM_COLS,
        "categorical_features": CAT_COLS,
        "threshold": round(threshold, 2),
        "threshold_rule": THRESHOLD_RULE if THRESHOLD_RULE == "f2" else f"recall>={RECALL_TARGET}",
        "model_version": "v1-" + datetime.now(timezone.utc).strftime("%Y%m%d"),
        "cv": {"n_splits": len(cv),
               "auc_mean": round(float(cv["auc"].mean()), 4),
               "f1_mean": round(float(cv["f1"].mean()), 4)},
        "test_metrics": test_metrics,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model, preprocessor
