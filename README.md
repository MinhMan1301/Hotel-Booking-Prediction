# StayGuard: notes for the final README

A running summary of what has been done, updated after each step. The final README will be written from this file.

## 0. Overview
- Problem: predict whether a hotel booking will be canceled (`is_canceled`, binary classification).
- Data: Kaggle mojtaba142/hotel-booking (~119k rows, 36 columns), ~37% canceled.
- Goal: a full ML lifecycle covering EDA, model selection, a Keras MLP, FastAPI, and AWS deployment.
- Repo: github.com/MinhMan1301/Hotel-Booking-Prediction

## 1. Data split (`src/data.py`)
- Load the raw data and drop identity columns (name, email, phone-number, credit_card), leakage columns (reservation_status, reservation_status_date, assigned_room_type, booking_changes), and `company` (94% missing).
- Fix invalid values: drop bookings with 0 guests and rows with adr < 0 or ≥ 1000, and map meal "Undefined" to "SC". Then drop duplicate rows.
- 80/20 split stratified on `is_canceled` (random_state=42), saved to `data/processed/train.csv` and `test.csv`.

## 2. EDA (`notebooks/explore.ipynb`, train only)
- Covers the data dictionary, structure, missing values, target distribution, outliers (IQR, z-score), correlation (6.1 numerical, 6.2 categorical by cancel rate), identity and leakage columns, duplicates, and invalid values.
- Key findings: deposit_type "Non Refund" has a 99.4% cancel rate, the Groups market segment 61%, and City Hotel 42% vs Resort 28%. `agent` (327 values) and `country` (172 values) have high cardinality. `agent` is 13.6% missing, meaning the booking had no agent, so it is filled with "none". About 27% of rows are duplicates once the columns are dropped.

## 3. Preprocessing (`src/features.py`)
- `prepare`: casts `agent` to string (missing becomes "none"), fills missing `country` with "unknown" and missing `children` with 0.
- `build_preprocessor`: a ColumnTransformer. Numerical columns use SimpleImputer(median) and StandardScaler. Categorical columns use SimpleImputer and OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"). The output has 182 features.
- The preprocessor is fit on train only and test is only transformed. It is saved as `preprocessor.joblib` and reused by the API.

## 4. Model selection (`experiments/experiments.ipynb`, train only, 5-fold CV)
| Model | AUC | F1 | Fit time (s) |
|---|---|---|---|
| HistGradientBoosting | 0.9076 | 0.696 | 2.1 |
| Keras MLP | 0.9054 | 0.693 | 11.5 |
| RandomForest | 0.9032 | 0.693 | 3.1 |
| ExtraTrees | 0.8849 | 0.675 | 5.8 |
| LogisticRegression | 0.8495 | 0.573 | 1.8 |
- Keras MLP was chosen because it matches the project goal and is on par with HistGB (within about 1 std). HistGB is kept as the baseline.
- ROC AUC is the selection metric because it is threshold-independent, robust to the 37/63 class imbalance, and comparable across all models.

## 5. Keras MLP training (`src/train.py`, `src/model.py`, `src/evaluate.py`)
- Architecture: Dense 128 ReLU, Dropout 0.3, Dense 64 ReLU, Dropout 0.3, Dense 1 sigmoid. Adam (1e-3), binary crossentropy, batch size 512.
- StratifiedKFold with 5 folds. The preprocessor is refit inside each fold to avoid leakage, and EarlyStopping monitors val_auc (patience 5).
- Threshold: flagged bookings are reviewed by staff, so recall comes first. The threshold is the highest one that keeps out-of-fold recall ≥ 0.9, which gives about 0.20–0.21. It can be switched to F2 in the config.
- The final model is trained on the full train set for the mean best epoch across folds (~21). Test is evaluated only once.
- Results: CV AUC 0.905 ± 0.002. Test AUC 0.908, recall 0.90, precision 0.56, F1 0.69, F2 0.80, with ~44–46% of bookings flagged. The CV and test scores are close, so there is no sign of overfitting.
- Artifacts in `models/`: `model.keras`, `preprocessor.joblib`, and `metadata.json` (features, threshold, version, metrics). All three come from the same training run and always ship together.

## 6. Code structure (after refactor)
```
data/raw, data/processed
notebooks/explore.ipynb
experiments/experiments.ipynb, model_comparison.csv
src/config.py     constants: paths, seed, columns, params, threshold rule
src/data.py       load, clean, split
src/features.py   prepare + preprocessor
src/model.py      MLP architecture
src/train.py      CV, full train, test, save   (python -m src.train)
src/evaluate.py   metrics + threshold          (python -m src.evaluate)
src/predict.py    load models/, predict        (python -m src.predict)
src/monitor.py    prediction log + PSI drift   (python -m src.monitor)
models/           model.keras, preprocessor.joblib, metadata.json
```
- `.gitattributes` contains `*.ipynb linguist-documentation`, so GitHub leaves notebooks out of the language stats.

## 7. Web UI design resources
- Mositionsite: visual style reference for the pages.
- AnimMasterLib: animations.
- Uiverse.io and Lucian UX/UI: ready-made UI elements (buttons, cards, inputs).
- NameThatUI: identifying UI component names.
- Pages: `app/templates/homepage.html` + `app/static/homepage.css` (hotel introduction), served by FastAPI (Jinja2Templates + StaticFiles).

## Next steps
- Optional tuning: feature engineering (total_nights, total_guests, adr_per_person) and hyperparameter tuning.
- Step 5: FastAPI prediction endpoint built on `src.predict` (homepage already served by `app/main.py`; run `python -m uvicorn app.main:app --reload`).
- Step 6: AWS deployment (EC2 + ECR + S3 + IAM + CloudWatch).