"""Shared feature definitions and type-normalization helpers for NYC Taxi MLOps."""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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


def clean_categorical_series(series: pd.Series) -> pd.Series:
    """Normalize categorical values to consistent strings without trailing '.0'."""
    def _clean(val):
        if pd.isna(val):
            return "missing"
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        text = str(val).strip()
        if text == "" or text.lower() in {"nan", "none"}:
            return "missing"
        if text.endswith(".0") and text[:-2].isdigit():
            return text[:-2]
        return text

    return series.map(_clean)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df[FEATURES]` with canonical numeric and string dtypes."""
    out = df[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        out[col] = clean_categorical_series(out[col])
    return out
