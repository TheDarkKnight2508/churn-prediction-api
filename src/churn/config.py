import os
from pathlib import Path

# Project root = two levels above this file (src/churn/config.py).
# Only valid for source checkouts / editable installs.
ROOT_DIR: Path = Path(__file__).resolve().parents[2]

RAW_DATA_PATH: Path = ROOT_DIR / "data" / "raw" / "IBM-Telco-Customer-Churn.csv"

# Deployment-specific: override with env vars (e.g. inside Docker).
ARTIFACTS_DIR: Path = Path(os.environ.get("CHURN_ARTIFACTS_DIR", ROOT_DIR / "artifacts"))
MODEL_PATH: Path = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH: Path = ARTIFACTS_DIR / "metrics.json"


RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
TARGET_RECALL: float = 0.70  # illustrative business rule

TARGET_COL: str = "Churn"
ID_COL: str = "customerID"
NUMERIC_COLS: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLS: list[str] = ["SeniorCitizen"]