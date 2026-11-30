from pathlib import Path
import numpy as np
import pandas as pd

RAW_PATH = Path("data/raw/yellow_tripdata_2025-01.csv")
OUTPUT_PATH = Path("data/ingested/nyc_taxi.parquet")

REQUIRED_RAW_COLUMNS = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
]

INGESTED_COLUMNS = [
    "vendor_id",
    "tpep_pickup_datetime",
    "passenger_count",
    "trip_distance",
    "ratecode_id",
    "store_and_fwd_flag",
    "pu_location_id",
    "do_location_id",
    "trip_duration_minutes",
]


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put the NYC Taxi CSV at this location."
        )

    data = pd.read_csv(RAW_PATH, usecols=REQUIRED_RAW_COLUMNS, low_memory=False)

    missing_columns = sorted(set(REQUIRED_RAW_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    pickup_dt = pd.to_datetime(data["tpep_pickup_datetime"], errors="coerce")
    dropoff_dt = pd.to_datetime(data["tpep_dropoff_datetime"], errors="coerce")

    data["trip_duration_minutes"] = (dropoff_dt - pickup_dt).dt.total_seconds() / 60.0
    data["tpep_pickup_datetime"] = pickup_dt

    # Rename raw TLC fields to canonical snake_case names and strip post-trip leakage columns.
    data = data.rename(
        columns={
            "VendorID": "vendor_id",
            "RatecodeID": "ratecode_id",
            "PULocationID": "pu_location_id",
            "DOLocationID": "do_location_id",
        }
    )

    # Filter out invalid durations and extreme outlier distances.
    valid_mask = (
        data["tpep_pickup_datetime"].notna()
        & (data["trip_duration_minutes"] > 0.0)
        & (data["trip_duration_minutes"] < 180.0)
        & (data["trip_distance"] >= 0.0)
        & (data["trip_distance"] <= 50.0)
    )
    data = data.loc[valid_mask, INGESTED_COLUMNS].copy()

    # Clean known sentinel values to NaN for leakage-free imputation downstream.
    data.loc[data["passenger_count"] == 0, "passenger_count"] = np.nan
    data.loc[data["ratecode_id"] == 99, "ratecode_id"] = np.nan

    if data.empty:
        raise ValueError("The ingested dataset is empty after validation filters.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]:,} rows, {data.shape[1]} columns")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
