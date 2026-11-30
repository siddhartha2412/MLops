from pathlib import Path
import tempfile
import time

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd

from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


# -----------------------------
# 1. Project and MLflow settings
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "nyc_taxi_processed.parquet"

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

mlflow.set_tracking_uri(MLFLOW_URI)

RANDOM_STATE = 42
SAMPLE_SIZE = 20_000
N_TRIALS = 20
N_SPLITS = 5


# -----------------------------
# 2. Features and target
# -----------------------------
NUMERIC_FEATURES = [
    "passenger_count",
    "trip_distance",
    "pickup_hour",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "vendor_id",
    "ratecode_id",
    "store_and_fwd_flag",
    "pu_location_id",
    "do_location_id",
    "time_period",
]

TARGET = "trip_duration_minutes"

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# -----------------------------
# 3. Load and prepare data
# -----------------------------
df = pd.read_parquet(DATA_PATH)

df = df[FEATURES + [TARGET]].copy()
df = df.dropna(subset=[TARGET])

# Keep categorical columns consistent, including missing values.
for column in CATEGORICAL_FEATURES:
    df[column] = df[column].fillna("missing").astype(str)

# Use a reproducible sample for tuning.
if len(df) > SAMPLE_SIZE:
    df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
)

print(f"Rows used: {len(df):,}")
print(f"Training rows: {len(X_train):,}")
print(f"Test rows: {len(X_test):,}")


# -----------------------------
# 4. Preprocessing
# -----------------------------
def create_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def create_pipeline(model):
    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("model", model),
        ]
    )


# -----------------------------
# 5. Model definitions
# -----------------------------
def get_model_and_params(model_name, trial):
    if model_name == "DecisionTree":
        model = __import__(
            "sklearn.tree", fromlist=["DecisionTreeRegressor"]
        ).DecisionTreeRegressor(
            random_state=RANDOM_STATE,
            max_depth=trial.suggest_int("max_depth", 3, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        )

    elif model_name == "RandomForest":
        model = RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 50, 200),
            max_depth=trial.suggest_int("max_depth", 5, 30),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical(
                "max_features", [1.0, "sqrt"]
            ),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    elif model_name == "ExtraTrees":
        model = ExtraTreesRegressor(
            n_estimators=trial.suggest_int("n_estimators", 50, 200),
            max_depth=trial.suggest_int("max_depth", 5, 30),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical(
                "max_features", [1.0, "sqrt"]
            ),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    elif model_name == "GradientBoosting":
        model = GradientBoostingRegressor(
            n_estimators=trial.suggest_int("n_estimators", 50, 200),
            learning_rate=trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            random_state=RANDOM_STATE,
        )

    elif model_name == "HistGradientBoosting":
        model = HistGradientBoostingRegressor(
            max_iter=trial.suggest_int("max_iter", 50, 200),
            learning_rate=trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 10, 40),
            l2_regularization=trial.suggest_float(
                "l2_regularization", 0.0, 1.0
            ),
            random_state=RANDOM_STATE,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


# -----------------------------
# 6. Tune and evaluate each model
# -----------------------------
MODEL_NAMES = [
    "DecisionTree",
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "HistGradientBoosting",
]

cv = KFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)
MODEL_IDS = {
    "DecisionTree": 1,
    "RandomForest": 2,
    "ExtraTrees": 3,
    "GradientBoosting": 4,
    "HistGradientBoosting": 5,
}
for model_name in MODEL_NAMES:
    print(f"\n{'=' * 60}")
    print(f"Starting HPT for: {model_name}")
    print(f"{'=' * 60}")

    experiment_name = f"NYC_Taxi_{model_name}"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"{model_name}_HPT") as parent_run:

        def objective(trial):
            model = get_model_and_params(model_name, trial)
            pipeline = create_pipeline(model)

            with mlflow.start_run(
                run_name=f"trial_{trial.number}",
                nested=True,
            ):
                mlflow.log_params(trial.params)

                cv_scores = cross_val_score(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring="r2",
                    n_jobs=1,
                )

                mean_cv_r2 = float(np.mean(cv_scores))
                mlflow.log_metric("cv_r2", mean_cv_r2)

                return mean_cv_r2

        study = optuna.create_study(
            direction="maximize",
            study_name=f"{model_name}_study",
        )

        study.optimize(objective, n_trials=N_TRIALS)

        print(f"Best CV R2: {study.best_value:.4f}")
        print(f"Best parameters: {study.best_params}")

        # Recreate the best model using Optuna's best parameters.
        best_trial = study.best_trial
        best_model = get_model_and_params(model_name, best_trial)
        best_pipeline = create_pipeline(best_model)

        # Fit and measure training time.
        fit_start = time.perf_counter()
        best_pipeline.fit(X_train, y_train)
        train_time_seconds = time.perf_counter() - fit_start

        # Predict and measure prediction time.
        predict_start = time.perf_counter()
        train_predictions = best_pipeline.predict(X_train)
        test_predictions = best_pipeline.predict(X_test)
        predict_time_seconds = time.perf_counter() - predict_start

        # Calculate regression metrics.
        metrics = {
            "model_id": MODEL_IDS[model_name],
            "best_cv_r2": float(study.best_value),
            "train_r2": float(r2_score(y_train, train_predictions)),
            "test_r2": float(r2_score(y_test, test_predictions)),
            "train_mae": float(mean_absolute_error(y_train, train_predictions)),
            "test_mae": float(mean_absolute_error(y_test, test_predictions)),
            "train_rmse": float(
                np.sqrt(mean_squared_error(y_train, train_predictions))
            ),
            "test_rmse": float(
                np.sqrt(mean_squared_error(y_test, test_predictions))
            ),
            "train_time_seconds": float(train_time_seconds),
            "prediction_time_seconds": float(predict_time_seconds),
        }

        # Measure serialized model size.
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            temp_model_path = Path(tmp.name)

        try:
            joblib.dump(best_pipeline, temp_model_path)
            model_size_mb = temp_model_path.stat().st_size / (1024 * 1024)
        finally:
            temp_model_path.unlink(missing_ok=True)

        metrics["model_size_mb"] = float(model_size_mb)

        mlflow.log_params(study.best_params)
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("sample_size", len(df))
        mlflow.log_param("n_trials", N_TRIALS)
        mlflow.log_param("cv_folds", N_SPLITS)
        mlflow.log_metrics(metrics)

        # Log the fitted pipeline to this model's experiment.
        signature = infer_signature(X_train, train_predictions)

        mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            artifact_path="model",
            signature=signature,
            serialization_format="cloudpickle",
        )

        print("Final test metrics:")
        print(f"  R2:   {metrics['test_r2']:.4f}")
        print(f"  MAE:  {metrics['test_mae']:.4f}")
        print(f"  RMSE: {metrics['test_rmse']:.4f}")
        print(f"  Fit time: {metrics['train_time_seconds']:.2f} sec")
        print(f"  Prediction time: {metrics['prediction_time_seconds']:.2f} sec")
        print(f"  Model size: {metrics['model_size_mb']:.2f} MB")

print("\nHPT completed. Check the experiments in the MLflow UI.")