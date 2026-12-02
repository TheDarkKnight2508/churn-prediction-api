import numpy as np
import pandas as pd
import pytest

from churn.preprocess import clean_features
from churn.preprocess import build_preprocessor, load_data
from churn import config

@pytest.mark.skipif(not config.RAW_DATA_PATH.exists(), reason="raw CSV not available")
def test_preprocessor_produces_45_features():
    X, _ = load_data()
    assert build_preprocessor(X).fit(X).get_feature_names_out().shape == (45,)

def make_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "customerID": ["a", "b"],
        "tenure": [1, 0],
        "TotalCharges": ["29.85", " "],
    })


def test_total_charges_becomes_numeric():
    out = clean_features(make_rows())
    assert pd.api.types.is_numeric_dtype(out["TotalCharges"])
    assert out["TotalCharges"].iloc[0] == 29.85


def test_blank_total_charges_becomes_nan():
    out = clean_features(make_rows())
    assert np.isnan(out["TotalCharges"].iloc[1])


def test_customer_id_is_dropped():
    out = clean_features(make_rows())
    assert "customerID" not in out.columns


def test_clean_features_does_not_mutate_input():
    rows = make_rows()
    clean_features(rows)
    assert rows["TotalCharges"].iloc[0] == "29.85"