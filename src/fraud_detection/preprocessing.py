"""Feature engineering, dataset splitting, and inference payload validation."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fraud_detection.config import FEATURES


def add_hour_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Derive cyclic hour-of-day (0-23) from elapsed transaction seconds."""
    result = df.copy()
    result["Hour"] = np.floor(result["Time"] / 3600.0) % 24.0
    return result


def split_train_val(
    df: pd.DataFrame,
    train_frac: float = 0.90,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split normal transactions for training and mix held-out normals with all frauds for validation."""
    df_normal = df[df["Class"] == 0].sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df_fraud = df[df["Class"] == 1].copy()

    n_train = int(len(df_normal) * train_frac)
    train_df = df_normal.iloc[:n_train].reset_index(drop=True)
    val_normal = df_normal.iloc[n_train:].reset_index(drop=True)
    val_df = (
        pd.concat([val_normal, df_fraud])
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    return train_df, val_df


def build_feature_matrix(df: pd.DataFrame, features: list[str] = FEATURES) -> np.ndarray:
    """Extract ordered float64 feature matrix matching model training order."""
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in DataFrame: {missing}")
    return df[features].to_numpy(dtype=np.float64)


def validate_payload(payload: Mapping[str, Any]) -> list[float]:
    """Validate and order a single transaction mapping into a 30-element float list."""
    if not isinstance(payload, Mapping):
        raise ValueError("Transaction payload must be a JSON object or mapping.")

    values: list[float] = []
    for name in FEATURES:
        if name not in payload or payload[name] is None or payload[name] == "":
            raise ValueError(f"Missing required feature: '{name}'.")

        raw_val = payload[name]
        if isinstance(raw_val, bool):
            raise ValueError(f"Feature '{name}' must be numeric, got boolean.")

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{name}' must be a valid number, got {raw_val!r}.") from exc

        if not math.isfinite(num_val):
            raise ValueError(f"Feature '{name}' must be finite, got {raw_val!r}.")

        if name == "Amount" and num_val < 0:
            raise ValueError(f"Feature 'Amount' must be non-negative, got {num_val}.")
        if name == "Hour" and not (0 <= num_val <= 23):
            raise ValueError(f"Feature 'Hour' must be between 0 and 23, got {num_val}.")

        values.append(num_val)

    return values
