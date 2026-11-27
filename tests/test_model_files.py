import numpy as np
import pytest

from house_price_prediction import inference


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    """Point the model file paths at a temp folder, keeping the real metadata."""
    monkeypatch.setattr(inference, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(inference, "MODEL_PATH", tmp_path / "final_model.joblib")
    monkeypatch.setattr(inference, "FINGERPRINT_PATH", tmp_path / "final_model.fingerprint")
    return tmp_path


def test_missing_model_is_refit_without_touching_metadata(model_dir):
    before = inference.METADATA_PATH.read_bytes()
    model = inference.load_or_train_model()
    assert inference.model_is_current()
    assert inference.METADATA_PATH.read_bytes() == before

    X, y = inference.load_features()
    _, X_test, _, y_test = inference.split(X, y)
    rmse = float(np.sqrt(np.mean((model.predict(X_test) - y_test) ** 2)))
    recorded = inference.load_metadata()["test_metrics"]["RMSE"]
    assert rmse == pytest.approx(recorded, rel=1e-6)


def test_stale_model_is_refit(model_dir):
    inference.load_or_train_model()
    inference.FINGERPRINT_PATH.write_text("built-from-older-code")
    assert not inference.model_is_current()
    inference.load_or_train_model()
    assert inference.model_is_current()
