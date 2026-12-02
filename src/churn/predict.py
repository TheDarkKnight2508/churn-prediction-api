"""Load the saved model and predict churn for a single customer."""
from functools import lru_cache

import joblib
import pandas as pd

from churn import config
from churn.preprocess import clean_features


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    """Load the saved pipeline and threshold once, then reuse them."""
    return joblib.load(config.MODEL_PATH)


def predict_one(customer: dict) -> dict:
    """Return churn probability and the yes/no decision for one customer."""
    artifact = load_artifact()
    X = clean_features(pd.DataFrame([customer]))
    proba = float(artifact["pipeline"].predict_proba(X)[0, 1])
    return {
        "churn_probability": proba,
        "will_churn": proba >= artifact["threshold"],
        "threshold": artifact["threshold"],
    }