"""Final evaluation of the automatically selected champion on the untouched
test set.

The champion is chosen in model_building.py using ONLY training data
(cross-validation + size/time criteria). This script never changes that choice;
test metrics for the other models are reported for comparison only.
"""
from pathlib import Path
import json
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from src.config import TARGET, prepare_features

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")
SELECTION_PATH = Path("reports/model_selection.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")
METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")

MODEL_NAMES = [
    "DecisionTree",
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "HistGradientBoosting",
]


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = float(mean_absolute_error(y_test, predictions))
    medae = float(median_absolute_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))
    return {
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "median_ae": medae,
    }


def residual_summary(model, X_test, y_test):
    predictions = model.predict(X_test)
    abs_errors = np.abs(y_test.to_numpy() - predictions)
    signed_errors = predictions - y_test.to_numpy()
    return {
        "count": int(len(abs_errors)),
        "mean_error_minutes": float(np.mean(signed_errors)),
        "std_error_minutes": float(np.std(signed_errors)),
        "p50_abs_error_minutes": float(np.percentile(abs_errors, 50)),
        "p90_abs_error_minutes": float(np.percentile(abs_errors, 90)),
        "p99_abs_error_minutes": float(np.percentile(abs_errors, 99)),
    }


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    X_test = prepare_features(pd.read_csv(X_TEST_PATH))
    y_test = pd.read_csv(Y_TEST_PATH)[TARGET].astype(float)

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_info = selection["champion"]
    champion_name = champion_info["model_name"]
    champion_path = Path(selection["champion_model_path"])
    champion = joblib.load(champion_path)
    criteria = champion_info["criteria"]
    policy = selection["selection_policy"]

    # Test metrics for ALL candidates are for comparison/reporting only.
    # They are never used to pick or change the champion.
    all_results = {}
    for model_name in MODEL_NAMES:
        model = joblib.load(Path("models") / f"{model_name}.pkl")
        all_results[model_name] = evaluate_model(model, X_test, y_test)

    champion_metrics = evaluate_model(champion, X_test, y_test)
    test_r2_pct = champion_metrics["r2"] * 100.0

    # Flat, numeric-only file so `dvc metrics show` stays readable.
    metrics = {
        "r2": champion_metrics["r2"],
        "mae": champion_metrics["mae"],
        "rmse": champion_metrics["rmse"],
        "median_ae": champion_metrics["median_ae"],
        "champion_cv_r2": champion_info["best_cv_r2"],
        "champion_training_r2_pct": criteria["training_r2_pct"],
        "champion_validation_r2_pct": criteria["validation_r2_pct"],
        "champion_r2_gap_pct": criteria["r2_gap_pct"],
        "champion_model_size_mb": criteria["model_size_mb"],
        "champion_training_time_seconds": criteria["training_time_seconds"],
        "champion_prediction_time_ms": criteria["prediction_time_ms"],
        "test_vs_validation_gap_pct": criteria["validation_r2_pct"] - test_r2_pct,
    }

    details = {
        "champion_model": champion_name,
        "selection_basis": (
            "automated multi-criteria selection: R2 gap strictly below "
            f"{policy['max_r2_gap_pct (strictly below)']} pp, then highest validation "
            "R2 (within tolerance), then smaller model size, lower training "
            "time and lower prediction time"
        ),
        "selection_explanation": champion_info["explanation"],
        "selection_policy": policy,
        "selection_comparison": {
            name: {
                k: selection[name][k]
                for k in (
                    "model_size_mb",
                    "training_time_seconds",
                    "prediction_time_ms",
                    "training_r2_pct",
                    "validation_r2_pct",
                    "r2_gap_pct",
                    "eligible",
                    "status",
                )
            }
            for name in MODEL_NAMES
        },
        "all_models_test_metrics": all_results,
        "champion_residual_summary": residual_summary(champion, X_test, y_test),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    with open(DETAILS_PATH, "w", encoding="utf-8") as file:
        json.dump(details, file, indent=4)

    default_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["experiment_name"])
    with mlflow.start_run(run_name="champion_evaluation"):
        mlflow.log_param("champion_model", champion_name)
        mlflow.log_param("selection_method", "multi_criteria_gap_r2_size_time")
        mlflow.log_metrics({
            "test_r2": champion_metrics["r2"],
            "test_mae": champion_metrics["mae"],
            "test_rmse": champion_metrics["rmse"],
            "test_median_ae": champion_metrics["median_ae"],
            "champion_training_r2_pct": criteria["training_r2_pct"],
            "champion_validation_r2_pct": criteria["validation_r2_pct"],
            "champion_r2_gap_pct": criteria["r2_gap_pct"],
            "champion_model_size_mb": criteria["model_size_mb"],
            "champion_training_time_seconds": criteria["training_time_seconds"],
            "champion_prediction_time_ms": criteria["prediction_time_ms"],
        })
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(DETAILS_PATH))
        mlflow.log_artifact(str(SELECTION_PATH))
        if COMPARISON_CSV_PATH.exists():
            mlflow.log_artifact(str(COMPARISON_CSV_PATH))

    print(f"Champion model: {champion_name}")
    print(f"Why: {champion_info['explanation']}")
    print(f"Validation R2: {criteria['validation_r2_pct']:.2f}%  "
          f"Gap: {criteria['r2_gap_pct']:.2f}pp")
    print(f"Test R2: {champion_metrics['r2']:.4f}")
    print(f"Test MAE: {champion_metrics['mae']:.4f} min  RMSE: {champion_metrics['rmse']:.4f} min")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
