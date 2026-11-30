from pathlib import Path
import pandas as pd

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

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

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "trip_duration_minutes"


def _assign_time_period(hours: pd.Series) -> pd.Series:
    return pd.cut(
        hours,
        bins=[-1, 5, 11, 17, 23],
        labels=["night", "morning", "afternoon", "evening"],
    ).astype(str)


def _format_categorical(series: pd.Series) -> pd.Series:
    def _clean(val):
        if pd.isna(val):
            return "missing"
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        s = str(val).strip()
        if s.endswith(".0") and s[:-2].isdigit():
            return s[:-2]
        return s if s else "missing"

    return series.map(_clean)


def transform_split(input_path: Path):
    data = pd.read_csv(input_path)

    required_input = {
        "vendor_id",
        "tpep_pickup_datetime",
        "passenger_count",
        "trip_distance",
        "ratecode_id",
        "store_and_fwd_flag",
        "pu_location_id",
        "do_location_id",
        TARGET,
    }
    missing = sorted(required_input - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns in {input_path}: {missing}")

    pickup_dt = pd.to_datetime(data["tpep_pickup_datetime"], errors="raise")
    data["pickup_hour"] = pickup_dt.dt.hour.astype(int)
    data["is_weekend"] = (pickup_dt.dt.dayofweek >= 5).astype(int)
    data["time_period"] = _assign_time_period(data["pickup_hour"])

    for col in CATEGORICAL_FEATURES:
        data[col] = _format_categorical(data[col])

    # Numeric imputation and categorical encoding stay inside the sklearn Pipeline
    # to prevent cross-validation and train/test leakage.
    X = data[FEATURES].copy()
    y = data[TARGET].astype(float).copy()

    return X, y


def main():
    X_train, y_train = transform_split(TRAIN_INPUT)
    X_test, y_test = transform_split(TEST_INPUT)

    X_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_frame(name=TARGET).to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame(name=TARGET).to_csv(Y_TEST_PATH, index=False)

    print("Feature engineering and target separation completed.")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Saved split files under: {X_TRAIN_PATH.parent}")


if __name__ == "__main__":
    main()
