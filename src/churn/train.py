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
from churn.preprocess import build_preprocessor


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