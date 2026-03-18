"""
tests/unit/test_etl.py
RailGuard AI — ETL Unit Tests
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.ml.train import (
    compute_metrics,
    get_feature_matrix,
    precision_at_k,
    time_based_split,
)


class TestTimeBasedSplit:
    def test_split_on_date(self):
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=100, freq="D"),
            "failure_within_7d": np.zeros(100),
            "feature_a": np.random.randn(100),
        })
        train, test = time_based_split(df, split_date="2024-04-10")
        assert len(train) > 0
        assert len(test) > 0
        assert len(train) + len(test) == 100

    def test_train_before_test(self):
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=100, freq="D"),
            "failure_within_7d": np.zeros(100),
        })
        train, test = time_based_split(df, split_date="2024-04-10")
        assert train["timestamp"].max() < test["timestamp"].min()


class TestMetrics:
    def test_roc_auc_range(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_prob = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.8])
        metrics = compute_metrics(pd.Series(y_true), y_prob)
        assert 0.0 <= metrics["roc_auc"] <= 1.0

    def test_precision_at_k(self):
        y_true = pd.Series([0, 0, 0, 1, 1, 0, 1, 0, 0, 0])
        y_score = np.array([0.9, 0.8, 0.7, 0.95, 0.85, 0.3, 0.92, 0.2, 0.1, 0.05])
        p_at_3 = precision_at_k(y_true, y_score, k=3)
        # Top 3 scores are 0.95, 0.92, 0.85 → indices 3, 6, 4 → all positive
        assert p_at_3 == 1.0

    def test_perfect_classifier(self):
        y_true = pd.Series([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        metrics = compute_metrics(y_true, y_prob)
        assert metrics["roc_auc"] == 1.0


class TestFeatureMatrix:
    def test_excludes_target(self):
        df = pd.DataFrame({
            "loco_id": ["L-100", "L-101"],
            "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "failure_within_7d": [0, 1],
            "engine_temp_c": [85.0, 92.0],
            "vibration_g": [0.5, 1.2],
        })
        X, y, cols = get_feature_matrix(df)
        assert "failure_within_7d" not in cols
        assert "loco_id" not in cols
        assert "engine_temp_c" in cols
        assert len(y) == 2

    def test_no_nulls_in_output(self):
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-01"]),
            "failure_within_7d": [0],
            "feature_a": [np.nan],
            "feature_b": [1.5],
        })
        X, y, cols = get_feature_matrix(df)
        assert not X.isnull().any().any()
