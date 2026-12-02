"""Loading, cleaning, and preprocessing for the churn dataset."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn import config


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply fixed, data-independent cleaning to feature columns."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df.drop(columns=[config.ID_COL], errors="ignore")


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Read the raw CSV and return (features, target) with target as 0/1."""
    raw = pd.read_csv(config.RAW_DATA_PATH)
    y = (raw[config.TARGET_COL] == "Yes").astype(int)
    X = clean_features(raw.drop(columns=[config.TARGET_COL]))
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Return an UNFITTED ColumnTransformer for the given feature columns."""
    categorical_cols = [
        c for c in X.columns
        if c not in config.NUMERIC_COLS + config.BINARY_COLS
    ]
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=0)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, config.NUMERIC_COLS),
        ("bin", "passthrough", config.BINARY_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])