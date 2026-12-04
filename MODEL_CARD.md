# Model Card: Telco Customer Churn Classifier

## Model details

- **Type:** XGBoost binary classifier inside a scikit-learn `Pipeline` (impute, scale, one-hot encode, then model).
- **Version:** 0.1.0
- **Trained:** 2 December 2026 (artifact timestamp). Retraining regenerates `artifacts/model.joblib`.
- **Framework versions:** pinned in `requirements-api.txt`. Python 3.11.
- **Output:** churn probability (0 to 1), a yes/no decision, and the threshold used.
- **Baseline:** logistic regression on the same preprocessing (documented for comparison, not served).
- **Hyperparameters:** set by convention, **not tuned** (`n_estimators=300`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.8`, `colsample_bytree=0.8`, seed 42).

## Intended use

- Rank customers by churn risk so a retention team or campaign tool can prioritize outreach.
- Decision *support*: a person or a business rule decides what to do with the score.

## Out-of-scope uses

- Automated decisions that deny service, change prices, or otherwise materially affect an individual without human review.
- Use on customers of other companies, regions, or products. The model learned patterns from one public sample dataset and has not been validated elsewhere.
- Use as evidence of *why* a specific customer will leave. The model finds statistical associations, not causes.
- Any production use without monitoring (see Limitations).

## Training data

- **Source:** IBM Telco Customer Churn (public sample dataset, Kaggle).
- **Size:** 7,043 customers, 21 columns. Target `Churn`: 26.5% yes, 73.5% no (imbalanced).
- **Split:** stratified 80/20 (5,634 train, 1,409 test), `random_state=42`. The test set was used once for final evaluation.
- **Cleaning:** `TotalCharges` was stored as text because 11 rows were blank. All 11 have `tenure = 0` (new customers not yet billed). They are filled with 0 inside the pipeline. `customerID` is dropped.
- **Features include:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, services subscribed, contract type, payment method, tenure, and charges.

## Evaluation

**Test-set results for the served model** (threshold 0.349):

| Metric | Value |
|---|---|
| ROC-AUC | 0.846 |
| Precision | 0.556 |
| Recall | 0.719 |
| Confusion matrix | TN 820, FP 215, FN 105, TP 269 |

**Model comparison** (5-fold CV ROC-AUC, training set):

| Model | CV ROC-AUC |
|---|---|
| Logistic regression | 0.8462 ± 0.0126 |
| XGBoost | 0.8465 ± 0.0115 |

The difference is far smaller than the fold-to-fold spread, so the models are statistically indistinguishable on this dataset. Metrics come from a single test split, and differences of this size are within noise.

## Decision threshold

- Default 0.5 catches only about half of churners (XGBoost test recall 0.532 at 0.5).
- The served threshold (0.349) was chosen from **out-of-fold predictions on the training set only**, using an **illustrative** rule of recall ≥ 0.70. That rule is an assumption for demonstration, not a real business requirement.
- Lowering the threshold catches more churners at the cost of more false alarms (215 loyal customers flagged on the test set). A real deployment should set the threshold from the cost of a retention offer versus the value of a retained customer.
- The threshold is stored inside the model artifact and is specific to this model. Retraining requires recomputing it.

## Limitations

- One public dataset and one split. Performance on real, current customers is unknown.
- No hyperparameter tuning, no calibration analysis.
- **No drift monitoring.** Customer behavior and pricing change, and the model will degrade without detection.
- The model is baked into the container image. If retrained without rebuilding, the service silently serves the old model. There is no model version in API responses yet.
- Input validation is strict (fixed category lists). New plan or payment types will be rejected until the schema is updated.
- `/health` verifies the artifact loads, not that inference works.

## Ethical considerations

- The model uses **`gender` and `SeniorCitizen`** as inputs. Using attributes like these in decisions that affect customers raises fairness and legal questions that depend on jurisdiction and use case. This project has **not** assessed whether to include them.
- **No fairness analysis has been done.** Performance has not been measured separately across groups (for example by gender or age bracket), so it is unknown whether error rates differ between them.
- Retention offers based on risk scores could treat customers differently. Consider whether the actions taken on a high score are fair and transparent.
- Customer data is personal data in real settings. This project uses a public sample dataset. The API's validation errors currently echo the request body, which should be stripped before handling real customer data.

## Recommended next steps

- Evaluate performance across demographic groups and decide whether sensitive features should be removed.
- Tune hyperparameters with cross-validation.
- Add model version and training date to the API, and monitor input and prediction drift.
- Set the threshold from real cost estimates.

## Contact

Repository: https://github.com/TheDarkKnight2508/churn-prediction-api
