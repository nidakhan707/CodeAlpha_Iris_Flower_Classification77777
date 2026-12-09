"""Loading and inspecting the Iris dataset."""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_iris

from .config import DATA_CSV, FEATURES, TARGET


def load_iris_dataframe() -> pd.DataFrame:
    """Return the Iris dataset as a tidy DataFrame with a text ``species`` column.

    The data ships inside scikit-learn (Fisher, 1936), so no download or internet
    connection is needed. The numeric class codes are mapped back to species names
    so that charts and predictions are human readable.
    """
    bunch = load_iris(as_frame=True)
    df = bunch.frame.copy()
    df[TARGET] = df["target"].map(dict(enumerate(bunch.target_names)))
    df = df.drop(columns="target")
    return df[FEATURES + [TARGET]]


def export_csv(df: pd.DataFrame, path=DATA_CSV) -> None:
    """Save the dataset as CSV so the repository contains an inspectable copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def data_quality_report(df: pd.DataFrame) -> dict:
    """Summarise basic data quality facts. Everything is computed from ``df``."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": df[TARGET].value_counts().sort_index().to_dict(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }


def feature_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Min, median and max of each feature, used to set sensible slider limits."""
    return df[FEATURES].agg(["min", "median", "max"]).T


def species_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Median measurements per species (used for the 'typical flower' presets)."""
    return df.groupby(TARGET)[FEATURES].median()
