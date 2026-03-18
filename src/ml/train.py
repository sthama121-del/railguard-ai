"""
src/ml/train.py
RailGuard AI — ML Training Module

Reusable training functions for failure prediction models.
Used by scripts/train_model.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)


NON_FEATURE_COLS = [
    "loco_id", "timestamp", "date", "failure_date",
    "failure_within_7d", "split", "is_failure_hour",
    "last_maintenance_date",
]

TARGET = "failure_within_7d"


def get_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return (X, y, feature_cols) from a training dataframe."""
    from sklearn.preprocessing import LabelEncoder
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols].copy().fillna(0)
    for col in X.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    X = X.astype(float)
    y = df[TARGET].astype(int)
    return X, y, feature_cols


def time_based_split(
    df: pd.DataFrame, split_date: str = "2024-09-01"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split on time — never random for time-series sensor data."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    split_ts = pd.Timestamp(split_date)
    return df[df["timestamp"] < split_ts], df[df["timestamp"] >= split_ts]


def precision_at_k(y_true: pd.Series, y_score: np.ndarray, k: int = 20) -> float:
    """Fleet-level Precision@K metric."""
    df = pd.DataFrame({"y_true": y_true, "y_score": y_score})
    top_k = df.nlargest(k, "y_score")
    return float(top_k["y_true"].mean())


def compute_metrics(
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.40,
    k: int = 20,
) -> dict:
    """Compute all evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "average_precision": round(float(average_precision_score(y_test, y_prob)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        f"precision_at_k_{k}": round(precision_at_k(y_test, y_prob, k=k), 4),
    }

