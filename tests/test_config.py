import importlib

from churn import config


def test_artifacts_dir_overridable(monkeypatch, tmp_path):
    monkeypatch.setenv("CHURN_ARTIFACTS_DIR", str(tmp_path))
    importlib.reload(config)
    assert config.MODEL_PATH == tmp_path / "model.joblib"
    monkeypatch.delenv("CHURN_ARTIFACTS_DIR")
    importlib.reload(config)  # restore for other tests