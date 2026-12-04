# Telco Customer Churn Prediction API

A machine learning service that predicts the probability a telecom customer will churn, served as a validated REST API (FastAPI), packaged with Docker, and deployed publicly.

**Live API:** https://churn-prediction-api-5jzb.onrender.com  (interactive docs at `/docs`)

> The free-tier instance may sleep when idle, so the first request after a pause can be slow (cold start).

[![CI](https://github.com/TheDarkKnight2508/churn-prediction-api/actions/workflows/ci.yaml/badge.svg)](https://github.com/TheDarkKnight2508/churn-prediction-api/actions/workflows/ci.yaml)

---

## Problem statement

A subscription business loses revenue when customers leave. If it can identify customers likely to churn, it can target them with a retention offer. The costs of errors are asymmetric:

- **False negative** (missed churner): the customer's future revenue is lost.
- **False positive** (flagged loyal customer): a retention offer is wasted.

Only 26.5% of customers in this dataset churn, so **accuracy is misleading**. A model that always predicts "no churn" scores 73.5% accuracy and catches zero churners. This project evaluates with ROC-AUC, precision, and recall, and picks an explicit decision threshold.

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7,043 customers, 21 columns.

---

## Architecture

```
                OFFLINE (training time)
┌──────────┐   ┌───────────────┐   ┌──────────────┐   ┌─────────────────────┐
│ Raw CSV  │──▶│ preprocess.py │──▶│   train.py   │──▶│ artifacts/          │
│ (Kaggle) │   │ clean + build │   │ CV threshold │   │  model.joblib       │
└──────────┘   │ transformer   │   │ fit, evaluate│   │  (pipeline +        │
               └───────────────┘   └──────────────┘   │   threshold)        │
                                                      │  metrics.json       │
                                                      └──────────┬──────────┘
                                                                 │ copied into image
                ONLINE (request time)                            ▼
┌────────┐ JSON ┌──────────────────────────────────────────────────────────┐
│ Client │─────▶│ Docker container                                         │
│        │◀─────│  FastAPI ─▶ Pydantic validation (422 on bad input)       │
└────────┘ JSON │          ─▶ predict.py ─▶ pipeline ─▶ probability ≥ thr?  │
                └──────────────────────────────────────────────────────────┘
                                         │ deployed on
                                         ▼
                                Render (public URL)
```

Training and serving are separate phases connected by one artifact. The **entire scikit-learn pipeline** (imputation, scaling, encoding, model) is saved together with the **decision threshold**, so serving cannot drift from training.

---

## Results

All metrics are on a stratified 80/20 hold-out test set (1,409 customers, `random_state=42`). The test set was used once, for final evaluation.

**Model comparison** (5-fold cross-validated ROC-AUC on the training set):

| Model | CV ROC-AUC |
|---|---|
| Logistic regression (baseline) | 0.8462 ± 0.0126 |
| XGBoost | 0.8465 ± 0.0115 |

The difference (0.0003) is far smaller than the fold-to-fold spread, so **the two models are statistically indistinguishable on this dataset.** XGBoost was shipped for headroom if features or data grow, and to practice the tooling. Logistic regression remains the documented baseline.

**Test-set results:**

| Model | Threshold | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| Logistic regression | 0.5 (default) | 0.8420 | 0.657 | 0.559 |
| XGBoost | 0.5 (default) | 0.8464 | 0.659 | 0.532 |
| **XGBoost (shipped)** | **0.349** | **0.8464** | **0.556** | **0.719** |

Shipped model confusion matrix (threshold 0.349): TN 820, FP 215, FN 105, TP 269.

**Threshold selection.** The default 0.5 threshold catches only about half of churners. The shipped threshold (0.349) was chosen from **out-of-fold predictions on the training set only**, under an *illustrative* business rule of recall ≥ 0.70. That rule is an assumption for demonstration. A real company would set it from the cost of a retention offer versus the value of a retained customer. Lowering the threshold trades precision for recall: more churners caught, more false alarms.

---

## Example request

```bash
curl -X POST https://churn-prediction-api-5jzb.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
```

Response:

```json
{
  "churn_probability": 0.7064180970191956,
  "will_churn": true,
  "threshold": 0.3491453528404236
}
```

Other endpoints: `GET /health` (checks that the model artifact loads), `GET /docs` (interactive documentation).

**Validation.** Requests are validated by Pydantic before reaching the model. Invalid input returns HTTP `422` with the failing field named. Unknown category values, out-of-range numbers (e.g. negative tenure), missing fields, and unexpected extra fields are all rejected.

---

## Run locally

Requires Python 3.11.

```bash
git clone https://github.com/TheDarkKnight2508/churn-prediction-api.git
cd churn-prediction-api
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download the dataset (see below), then:

```bash
python -m churn.train      # trains, picks threshold, writes artifacts/
pytest -v                  # run the test suite
uvicorn churn.api:app --reload
```

Then open http://127.0.0.1:8000/docs.

## Run with Docker

The trained model is committed, so no data or training is needed to serve:

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

The container listens on the `PORT` environment variable if set (as on Render), otherwise 8000.

## Get the data

The dataset is not stored in this repo. Download `IBM-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in `data/raw/`. It is only needed for training and the notebook.

---

## Project structure

```
src/churn/
  config.py      paths and modeling constants (single source of truth)
  preprocess.py  cleaning + unfitted ColumnTransformer
  train.py       threshold selection, evaluation, artifact saving
  predict.py     cached model loading, single-customer prediction
  schemas.py     Pydantic request/response models
  api.py         FastAPI app
tests/           pytest suite (cleaning, threshold boundary, API contract, config)
notebooks/       EDA and model comparison
artifacts/       model.joblib, metrics.json
```

## Design decisions and tradeoffs

- **Whole pipeline saved, not just the model.** Prevents training-serving skew. The same `clean_features` function runs in training and serving.
- **Threshold stored with the model.** It is learned from data, so it lives next to the model that produced it, never in hand-written config.
- **Threshold chosen on out-of-fold training predictions**, keeping the test set untouched as an unbiased final check.
- **Strict input validation** (`Literal` categories, `extra="forbid"`). The encoder uses `handle_unknown="ignore"`, which would silently degrade predictions on an unseen category. The API rejects it instead.
- **Plain `def` endpoint.** The model call is blocking, so FastAPI runs it in a thread pool and other requests are not stalled.
- **Model artifact committed to git (~350 KB).** Simplest way to make `docker build` work on a clean machine. Tradeoff: a binary in git that can go stale, and this doesn't scale to large models. A model registry or object storage is the production alternative.
- **Paths via environment variable** (`CHURN_ARTIFACTS_DIR`), because the package location differs after a non-editable install.

## Limitations

- One dataset and one split. Differences between models of this size are within noise.
- XGBoost hyperparameters were set by convention, not tuned.
- The recall ≥ 0.70 target is illustrative, not a real business requirement.
- The model is baked into the image. Retraining without rebuilding silently serves the old model, and there is no model version in the API.
- `/health` checks that the artifact loads, not that inference works.
- 422 error responses echo the request body (`input`), which could leak sensitive data into client logs in a real deployment.
- No monitoring or drift detection.
- Free-tier cold starts: the first request after idle includes importing the ML libraries and loading the model.

## What I would do next

- Tune hyperparameters with cross-validation and report the effect honestly.
- Add model version/training date to `/health` and responses.
- Load the model at startup (FastAPI lifespan) and add a real readiness check.
- Strip `input` from validation errors.
- Add CI (lint, tests, Docker build) and experiment tracking (MLflow).
- Add monitoring for input drift and prediction distribution.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use and limitations.
