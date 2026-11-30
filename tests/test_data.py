from pathlib import Path
import pandas as pd

from src.config import FEATURES, TARGET

TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")
X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")


def test_processed_splits_exist_and_consistent():
    """Verify train/test splits exist, match 80/20 ratio, and contain valid targets."""
    for path in [TRAIN_DATA_PATH, TEST_DATA_PATH, X_TRAIN_PATH, X_TEST_PATH, Y_TRAIN_PATH, Y_TEST_PATH]:
        assert path.exists(), f"Missing processed split file: {path}"

    X_train = pd.read_csv(X_TRAIN_PATH)
    X_test = pd.read_csv(X_TEST_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET]
    y_test = pd.read_csv(Y_TEST_PATH)[TARGET]

    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert list(X_train.columns) == FEATURES
    assert list(X_test.columns) == FEATURES
    assert TARGET not in X_train.columns
    assert TARGET not in X_test.columns

    # Verify reasonable duration bounds and no NaNs in target
    assert y_train.isna().sum() == 0
    assert y_test.isna().sum() == 0
    assert (y_train > 0).all() and (y_train < 180).all()
    assert (y_test > 0).all() and (y_test < 180).all()

    test_ratio = len(X_test) / (len(X_train) + len(X_test))
    assert 0.19 <= test_ratio <= 0.21, f"Unexpected test split ratio: {test_ratio:.4f}"
