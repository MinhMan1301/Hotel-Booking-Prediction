import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"      # hide TF info/warning logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # hide oneDNN message

from datetime import datetime, timezone
import json
import joblib
import numpy as np
import pandas as pd
import keras
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from src.config import (TRAIN_PATH, TEST_PATH, MODELS_DIR, TARGET, SEED, N_SPLITS, EPOCHS,
                        BATCH_SIZE, NUM_COLS, CAT_COLS, THRESHOLD_RULE, RECALL_TARGET)
from src.data import split_and_save
from src.features import split_xy, build_preprocessor
from src.model import build_model
from src.evaluate import best_threshold, evaluate


# K-fold on train: preprocessor is fit inside each fold -> no leakage
def cross_validate(X_train, y_train, n_splits=N_SPLITS):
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


# Full pipeline: CV -> refit on full train -> test once -> save artifacts
def train_and_save(train_path=TRAIN_PATH, test_path=TEST_PATH, out_dir=MODELS_DIR):
    keras.utils.set_random_seed(SEED)
    X_train, y_train = split_xy(pd.read_csv(train_path))
    X_test, y_test = split_xy(pd.read_csv(test_path))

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

    # 4. Save artifacts (used by predict.py and the API)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")
    metadata = {
        "target": TARGET,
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
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model, preprocessor


# Entry point: python -m src.train  (raw -> split -> train -> models/)
if __name__ == "__main__":
    split_and_save()
    train_and_save()
