"""Data layer: load the Heart Failure Prediction CSV, check it, clean it, split it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


class DataError(ValueError):
    """Raised when the dataset file is missing or does not have the expected format."""


def load_raw(path: Path | str = config.DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(
            f"Dataset not found at {path}. Download heart.csv (Kaggle: fedesoriano, "
            "'Heart Failure Prediction Dataset') and put it in the data/ folder."
        )
    df = pd.read_csv(path)
    missing = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise DataError(f"Dataset is missing columns: {missing}")
    return df[config.FEATURES + [config.TARGET]].copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Turn physically impossible zeros (RestingBP = 0, Cholesterol = 0) into NaN.

    In this dataset a zero means "not measured". Keeping it as 0 would let a model
    learn 0 as an extreme real value.
    """
    out = df.copy()
    for col in config.MISSING_ZERO:
        out[col] = out[col].astype(float).replace(0.0, np.nan)
    for col in config.CATEGORICAL:
        out[col] = out[col].astype(str)
    out["FastingBS"] = out["FastingBS"].astype(int)
    return out


def load_clean(path: Path | str = config.DATA_PATH) -> pd.DataFrame:
    return clean(load_raw(path))


def split(df: pd.DataFrame, seed: int = config.SEED, test_size: float = config.TEST_SIZE):
    """Stratified hold-out split. Returns X_train, X_test, y_train, y_test."""
    X = df[config.FEATURES]
    y = df[config.TARGET].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def describe(df: pd.DataFrame) -> dict:
    """Small summary used in the paper's dataset paragraph."""
    raw_zero = {c: int(df[c].isna().sum()) for c in config.MISSING_ZERO}
    return {
        "patients": int(len(df)),
        "positives": int(df[config.TARGET].sum()),
        "positive_rate": float(df[config.TARGET].mean()),
        "missing_after_cleaning": raw_zero,
    }
