import pytest
from fastapi.testclient import TestClient

from churn import api, predict

VALID = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


@pytest.fixture
def client(monkeypatch):
    """Client with the model call replaced by a fixed answer."""
    fake = {"churn_probability": 0.7, "will_churn": True, "threshold": 0.35}
    monkeypatch.setattr(api, "predict_one", lambda customer: fake)
    monkeypatch.setattr(api, "load_artifact", lambda: {})
    return TestClient(api.app)


def test_health_ok(client):
    assert client.get("/health").status_code == 200


def test_predict_valid_returns_200_and_schema(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert set(r.json()) == {"churn_probability", "will_churn", "threshold"}


def test_negative_tenure_is_422(client):
    r = client.post("/predict", json={**VALID, "tenure": -5})
    assert r.status_code == 422


def test_unknown_category_is_422(client):
    r = client.post("/predict", json={**VALID, "Contract": "Gold"})
    assert r.status_code == 422


def test_missing_field_is_422(client):
    body = {k: v for k, v in VALID.items() if k != "tenure"}
    assert client.post("/predict", json=body).status_code == 422


def test_misspelled_field_is_422(client):
    body = {**{k: v for k, v in VALID.items() if k != "tenure"}, "Tenure": 1}
    assert client.post("/predict", json=body).status_code == 422

def test_unknown_extra_field_is_422(client):
    r = client.post("/predict", json={**VALID, "favourite_colour": "blue"})
    assert r.status_code == 422