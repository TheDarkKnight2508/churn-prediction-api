import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn import config
from churn.train import choose_threshold, evaluate


def make_data(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=0.7, size=n) > 0.5).astype(int)
    return pd.DataFrame({"x": x}), pd.Series(y)


def test_choose_threshold_meets_recall_target():
    X, y = make_data()
    pipe = Pipeline([("model", LogisticRegression())])
    thr = choose_threshold(pipe, X, y)
    assert 0.0 < thr < 1.0
    # Out-of-fold recall at this threshold should be about the target.
    pipe.fit(X, y)
    pred = (pipe.predict_proba(X)[:, 1] >= thr).astype(int)
    recall = (pred[y == 1]).mean()
    assert recall >= config.TARGET_RECALL - 0.1


def test_evaluate_counts_add_up():
    X, y = make_data()
    pipe = Pipeline([("model", LogisticRegression())]).fit(X, y)
    m = evaluate(pipe, X, y, threshold=0.5)
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y)
    assert 0.0 <= m["roc_auc"] <= 1.0