from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR, DATA_PATH, FEATURE_NAMES, TARGET_COLUMN


def _normalize_columns(features: pd.DataFrame) -> pd.DataFrame:
    data = features.copy()
    if data.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} predictor columns, got {data.shape[1]}."
        )
    data.columns = FEATURE_NAMES
    return data


def download_dataset() -> pd.DataFrame:
    """Download the South German Credit dataset from the UCI repository.

    The dataset contains 700 good and 300 bad credit cases. To avoid relying on
    version-specific target coding, the minority class is mapped to 1 (bad risk)
    and the majority class to 0 (good risk).
    """
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError(
            "ucimlrepo is not installed. Run: pip install -r requirements.txt"
        ) from exc

    last_error = None
    dataset = None
    for dataset_id in (522, 573):
        try:
            dataset = fetch_ucirepo(id=dataset_id)
            break
        except Exception as exc:  # network or repository version issue
            last_error = exc

    if dataset is None:
        raise RuntimeError(
            "Could not download the UCI South German Credit dataset. "
            "Check your internet connection and try again."
        ) from last_error

    X = _normalize_columns(dataset.data.features)
    y_raw = dataset.data.targets.iloc[:, 0]

    counts = y_raw.value_counts(dropna=False)
    if len(counts) != 2:
        raise ValueError(f"Expected a binary target, found {len(counts)} classes.")

    # The documented dataset has 700 good and 300 bad observations.
    # Therefore the minority raw label corresponds to bad credit risk.
    bad_raw_label = counts.idxmin()
    y_bad = (y_raw == bad_raw_label).astype(int)

    data = X.copy()
    data[TARGET_COLUMN] = y_bad.to_numpy()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA_PATH, index=False)
    return data


def load_dataset(force_download: bool = False) -> pd.DataFrame:
    if force_download or not DATA_PATH.exists():
        return download_dataset()

    data = pd.read_csv(DATA_PATH)
    expected = set(FEATURE_NAMES + [TARGET_COLUMN])
    missing = expected.difference(data.columns)
    if missing:
        raise ValueError(f"Local dataset is missing columns: {sorted(missing)}")
    return data


if __name__ == "__main__":
    df = load_dataset(force_download=True)
    print(f"Saved dataset to: {DATA_PATH}")
    print(f"Shape: {df.shape}")
    print(df[TARGET_COLUMN].value_counts().rename(index={0: "good", 1: "bad"}))
