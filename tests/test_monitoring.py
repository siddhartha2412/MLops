import numpy as np
import pandas as pd

from src.config import FEATURES
from src.monitor_drift import (
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)


def test_log_inference_writes_record(tmp_path):
    """Verify that logging inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    input_sample = pd.DataFrame(
        [[1.0, 2.5, 14, 0, "2", "1", "N", "161", "237", "afternoon"]],
        columns=FEATURES,
    )

    log_inference(input_sample, 12.75, log_path=test_log)

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert logged_df.iloc[0]["predicted_duration_minutes"] == 12.75
    assert "timestamp" in logged_df.columns
    assert logged_df.iloc[0]["time_period"] == "afternoon"


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical distributions report no drift."""
    rng = np.random.RandomState(42)
    n = 150
    data = {
        "passenger_count": rng.choice([1.0, 2.0], size=n),
        "trip_distance": rng.normal(3.0, 1.0, size=n),
        "pickup_hour": rng.randint(0, 24, size=n),
        "is_weekend": rng.choice([0, 1], size=n),
        "vendor_id": rng.choice(["1", "2"], size=n),
        "ratecode_id": rng.choice(["1", "2"], size=n),
        "store_and_fwd_flag": rng.choice(["N", "Y"], size=n),
        "pu_location_id": rng.choice(["161", "237"], size=n),
        "do_location_id": rng.choice(["236", "237"], size=n),
        "time_period": rng.choice(["morning", "afternoon"], size=n),
    }
    ref_df = pd.DataFrame(data)
    curr_df = pd.DataFrame(data)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant shifts in numeric and categorical features are detected."""
    rng = np.random.RandomState(42)
    n = 200
    ref_df = pd.DataFrame({
        "passenger_count": rng.choice([1.0], size=n),
        "trip_distance": rng.normal(2.5, 0.5, size=n),
        "pickup_hour": rng.randint(8, 12, size=n),
        "is_weekend": np.zeros(n, dtype=int),
        "vendor_id": ["2"] * n,
        "ratecode_id": ["1"] * n,
        "store_and_fwd_flag": ["N"] * n,
        "pu_location_id": ["161"] * n,
        "do_location_id": ["237"] * n,
        "time_period": ["morning"] * n,
    })
    curr_df = pd.DataFrame({
        "passenger_count": rng.choice([4.0, 5.0], size=n),
        "trip_distance": rng.normal(18.0, 1.0, size=n),
        "pickup_hour": rng.randint(20, 24, size=n),
        "is_weekend": np.ones(n, dtype=int),
        "vendor_id": ["1"] * n,
        "ratecode_id": ["2"] * n,
        "store_and_fwd_flag": ["Y"] * n,
        "pu_location_id": ["132"] * n,
        "do_location_id": ["1"] * n,
        "time_period": ["evening"] * n,
    })

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(FEATURES)


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Verify that alert markdown is written with all tables and headers."""
    alert_path = tmp_path / "test_alert.md"
    report = {
        "timestamp": "2026-11-30T00:00:00+00:00",
        "reference_samples": 16000,
        "current_samples": 200,
        "total_features": 1,
        "drifted_features": 1,
        "drift_share_pct": 100.0,
        "dataset_drift_detected": True,
        "dataset_drift_threshold_pct": 50.0,
        "features": {
            "trip_distance": {
                "feature_type": "numeric",
                "test_type": "ks_2samp",
                "drift_detected": True,
                "p_value": 0.0,
                "statistic": 0.95,
                "summary": "ref=2.50 vs prod=18.00",
            }
        },
    }
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "Kolmogorov-Smirnov" in md_text


def test_send_drift_alert_graceful_without_webhook():
    """Verify send_drift_alert handles missing webhook without crashing."""
    report = {
        "dataset_drift_detected": True,
        "drifted_features": 8,
        "total_features": 10,
        "drift_share_pct": 80.0,
    }
    result = send_drift_alert(report, webhook_url=None)
    assert result is False
