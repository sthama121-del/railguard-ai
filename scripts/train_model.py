"""
scripts/train_model.py
RailGuard AI — ML Model Training with MLflow Tracking

Trains failure prediction models and logs everything to MLflow.

Usage:
    python scripts/train_model.py --model xgboost --experiment railguard_v1
    python scripts/train_model.py --model lightgbm --experiment railguard_v1
    python scripts/train_model.py --model baseline --experiment railguard_v1
"""

import argparse
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config

cfg = load_config()

PROC_DIR = Path(cfg["paths"]["data_dir"]) / "processed"
MODELS_DIR = Path(cfg["paths"]["models_dir"])
MODELS_DIR.mkdir(exist_ok=True)

MLFLOW_TRACKING_URI = "mlruns"
TARGET = "failure_within_7d"

NON_FEATURE_COLS = [
    "loco_id", "timestamp", "date", "failure_date",
    "failure_within_7d", "split", "is_failure_hour",
    "last_maintenance_date"
]


def precision_at_k(y_true, y_score, k=20):
    """Fleet-level Precision@K: of top K scored locos, how many actually failed?"""
    df = pd.DataFrame({"y_true": y_true, "y_score": y_score})
    top_k = df.nlargest(k, "y_score")
    return top_k["y_true"].mean()


def get_feature_matrix(df: pd.DataFrame):
    """Extract features and target from training dataframe."""
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    # Encode categorical columns
    for col in feature_cols:
        if df[col].dtype == object:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
    X = df[feature_cols].fillna(0).astype(float)
    y = df[TARGET].astype(int)
    return X, y, feature_cols


def time_split(df: pd.DataFrame, split_date: str = "2024-09-01"):
    """Time-based train/test split — never random for time series data."""
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    split_ts = pd.Timestamp(split_date)
    train = df[df["timestamp"] < split_ts]
    test = df[df["timestamp"] >= split_ts]
    logger.info(f"Train: {len(train):,} rows | Test: {len(test):,} rows")
    logger.info(f"Train positive rate: {train[TARGET].mean():.3f}")
    logger.info(f"Test positive rate: {test[TARGET].mean():.3f}")
    return train, test


def train_baseline(X_train, y_train, X_test, y_test, feature_cols):
    """Train Logistic Regression baseline."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", random_state=42
    )
    model.fit(X_train_s, y_train)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    return model, y_prob, scaler


def train_xgboost(X_train, y_train, X_test, y_test, feature_cols):
    """Train XGBoost classifier."""
    params = cfg["models"]["xgboost"]["params"]
    model = XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    y_prob = model.predict_proba(X_test)[:, 1]
    return model, y_prob


def train_lightgbm(X_train, y_train, X_test, y_test, feature_cols):
    """Train LightGBM classifier."""
    from lightgbm import LGBMClassifier
    params = cfg["models"]["lightgbm"]["params"]
    model = LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
    )
    y_prob = model.predict_proba(X_test)[:, 1]
    return model, y_prob


def log_metrics(y_test, y_prob, threshold=0.40, k=20):
    """Compute and return all evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "average_precision": round(average_precision_score(y_test, y_prob), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "precision_at_k_20": round(precision_at_k(y_test, y_prob, k=k), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "xgboost", "lightgbm"], default="xgboost")
    parser.add_argument("--experiment", default="railguard_v1")
    parser.add_argument("--split-date", default="2024-09-01")
    args = parser.parse_args()

    logger.info("═" * 60)
    logger.info(f"RailGuard AI — Training {args.model.upper()} model")
    logger.info("═" * 60)

    # Load data
    df = pd.read_parquet(PROC_DIR / "training_dataset.parquet")
    logger.info(f"Training dataset: {len(df):,} rows, {df.shape[1]} columns")

    train_df, test_df = time_split(df, args.split_date)
    X_train, y_train, feature_cols = get_feature_matrix(train_df)
    X_test, y_test, _ = get_feature_matrix(test_df)
    logger.info(f"Feature matrix: {X_train.shape[1]} features")

    # MLflow tracking
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=f"{args.model}_{args.split_date}"):
        mlflow.log_param("model_type", args.model)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("split_date", args.split_date)
        mlflow.log_param("positive_rate_train", round(y_train.mean(), 4))

        # Train
        scaler = None
        if args.model == "baseline":
            model, y_prob, scaler = train_baseline(X_train, y_train, X_test, y_test, feature_cols)
            mlflow.sklearn.log_model(model, "model")
        elif args.model == "xgboost":
            mlflow.log_params(cfg["models"]["xgboost"]["params"])
            model, y_prob = train_xgboost(X_train, y_train, X_test, y_test, feature_cols)
            mlflow.xgboost.log_model(model, "model")
        elif args.model == "lightgbm":
            mlflow.log_params(cfg["models"]["lightgbm"]["params"])
            model, y_prob = train_lightgbm(X_train, y_train, X_test, y_test, feature_cols)
            mlflow.sklearn.log_model(model, "model")

        # Metrics
        metrics = log_metrics(y_test, y_prob)
        mlflow.log_metrics(metrics)

        # Log feature importance (XGBoost/LightGBM)
        if hasattr(model, "feature_importances_"):
            fi = pd.DataFrame({
                "feature": feature_cols,
                "importance": model.feature_importances_
            }).sort_values("importance", ascending=False)
            fi.to_csv(MODELS_DIR / f"feature_importance_{args.model}.csv", index=False)
            mlflow.log_artifact(str(MODELS_DIR / f"feature_importance_{args.model}.csv"))

        # Save model locally
        import joblib
        model_path = MODELS_DIR / f"{args.model}_model.pkl"
        joblib.dump(model, model_path)
        if scaler:
            joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

        # Log feature list
        pd.Series(feature_cols).to_csv(MODELS_DIR / "feature_cols.csv", index=False)
        mlflow.log_artifact(str(MODELS_DIR / "feature_cols.csv"))

        run_id = mlflow.active_run().info.run_id

    logger.info("═" * 60)
    logger.success(f"Training complete! MLflow run_id: {run_id}")
    logger.info(f"Metrics: {metrics}")
    logger.info("View results: mlflow ui --port 5000")
    logger.info("Next step: python scripts/run_inference.py --as-of today")


if __name__ == "__main__":
    main()


