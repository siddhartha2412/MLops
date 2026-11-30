from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/ingested/nyc_taxi.parquet")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
TARGET = "trip_duration_minutes"


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    data = pd.read_parquet(INPUT_PATH)

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    data = data.dropna(subset=[TARGET]).copy()

    # Remove exact duplicate records before sampling and splitting.
    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(data):,} duplicate rows.")

    sample_size = int(params["sample_size"])
    random_state = int(params["random_state"])
    if len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
        print(f"Sampled {len(data):,} rows (random_state={random_state}).")

    train, test = train_test_split(
        data,
        test_size=float(params["test_size"]),
        random_state=random_state,
    )

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print(f"Training data: {train.shape}")
    print(f"Testing data: {test.shape}")
    print(f"Saved: {TRAIN_PATH} and {TEST_PATH}")


if __name__ == "__main__":
    main()
