from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, prepare_features

MODEL_PATH = Path("models/model.pkl")


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with preprocessor and model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "preprocessor" in step_names, "Pipeline missing 'preprocessor' stage"
    assert "model" in step_names, "Pipeline missing 'model' stage"


def test_single_row_inference(model):
    """Test inference on a typical NYC taxi trip."""
    sample = prepare_features(pd.DataFrame([{
        "passenger_count": 1.0,
        "trip_distance": 2.5,
        "pickup_hour": 14,
        "is_weekend": 0,
        "vendor_id": "2",
        "ratecode_id": "1",
        "store_and_fwd_flag": "N",
        "pu_location_id": "161",
        "do_location_id": "237",
        "time_period": "afternoon",
    }], columns=FEATURES))

    pred = model.predict(sample)
    assert len(pred) == 1
    assert np.isfinite(pred[0])
    assert 0.0 < pred[0] < 180.0


def test_batch_inference_and_unknown_categories(model):
    """Test batch inference including unseen location IDs and missing passenger_count."""
    batch = prepare_features(pd.DataFrame([
        [1.0, 1.2, 9, 0, "1", "1", "N", "229", "237", "morning"],
        [np.nan, 10.5, 22, 1, "2", "missing", "N", "99999", "88888", "evening"],
        [2.0, 4.0, 15, 0, "2", "1", "Y", "132", "161", "afternoon"],
    ], columns=FEATURES))

    preds = model.predict(batch)
    assert len(preds) == 3
    assert np.all(np.isfinite(preds))
    assert np.all((preds > 0.0) & (preds < 180.0))


def test_prediction_determinism(model):
    """Ensure identical inputs yield identical outputs (deterministic)."""
    sample = prepare_features(pd.DataFrame(
        [[1.0, 3.0, 12, 0, "2", "1", "N", "161", "237", "afternoon"]],
        columns=FEATURES,
    ))
    pred_1 = float(model.predict(sample)[0])
    pred_2 = float(model.predict(sample)[0])
    assert pred_1 == pred_2
