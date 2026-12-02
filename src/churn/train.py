"""Train the churn model, choose a threshold, evaluate, and save artifacts."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn import config
from churn.preprocess import load_data, build_preprocessor
import json
import joblib
from sklearn.metrics import (
    precision_score, recall_score, roc_auc_score, confusion_matrix,
)

def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Unfitted preprocessing + XGBoost pipeline."""
    model = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=config.RANDOM_SEED,
    )
    return Pipeline([
        ("preprocess", build_preprocessor(X)),
        ("model", model),
    ])


def choose_threshold(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> float:
    """Largest threshold whose out-of-fold recall >= TARGET_RECALL."""
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED
    )
    oof = cross_val_predict(
        clone(pipeline), X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    _, recall, thresholds = precision_recall_curve(y_train, oof)
    ok = recall[:-1] >= config.TARGET_RECALL
    return float(thresholds[ok].max())

def evaluate(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float
) -> dict:
    """Score a fitted pipeline on held-out data at the chosen threshold."""
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "threshold": threshold,
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=y,
    )

    pipeline = build_pipeline(X_train)
    threshold = choose_threshold(pipeline, X_train, y_train)
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test, threshold)

    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": threshold}, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()