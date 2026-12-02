import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from churn import predict

@pytest.fixture
def fake_artifact(monkeypatch):
    """A tiny trained pipeline + threshold, so no file is needed."""
    X = pd.DataFrame({
        "tenure": [1, 2, 30, 40],
        "MonthlyCharges": [90, 80, 20, 25],
        "TotalCharges": [90.0, 160.0, 600.0, 1000.0],
    })
    y = [1, 1, 0, 0]
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    pipe.fit(X, y)
    artifact = {"pipeline": pipe, "threshold": 0.5}
    monkeypatch.setattr(predict, "load_artifact", lambda: artifact)
    return artifact


HIGH_RISK = {"tenure": 1, "MonthlyCharges": 90, "TotalCharges": "90.0"}
MID_RISK = {"tenure": 10, "MonthlyCharges": 50, "TotalCharges": "500.0"}


def test_output_has_expected_keys_and_types(fake_artifact):
    out = predict.predict_one(HIGH_RISK)
    assert set(out) == {"churn_probability", "will_churn", "threshold"}
    assert isinstance(out["churn_probability"], float)
    assert isinstance(out["will_churn"], bool)
    assert 0.0 <= out["churn_probability"] <= 1.0


def test_high_risk_customer_flagged(fake_artifact):
    assert predict.predict_one(HIGH_RISK)["will_churn"] is True


def test_threshold_boundary_is_inclusive(fake_artifact):
    proba = predict.predict_one(MID_RISK)["churn_probability"]
    fake_artifact["threshold"] = proba          # exactly equal
    assert predict.predict_one(MID_RISK)["will_churn"] is True
    fake_artifact["threshold"] = proba + 1e-9   # just above
    assert predict.predict_one(MID_RISK)["will_churn"] is False