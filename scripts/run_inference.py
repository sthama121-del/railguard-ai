"""
scripts/run_inference.py
RailGuard AI — Batch Inference (Score All Active Locomotives)

Loads the best trained model and scores all active locomotives,
writing results to DuckDB table locomotive_risk_scores.

Usage:
    python scripts/run_inference.py --as-of today
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import joblib
import mlflow
import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config

cfg = load_config()
PROC_DIR = Path(cfg["paths"]["data_dir"]) / "processed"
MODELS_DIR = Path(cfg["paths"]["models_dir"])
DB_PATH = cfg["etl"]["db_path"]


def load_model_and_features():
    """Load trained model and feature column list."""
    # Try XGBoost first, then LightGBM, then baseline
    for model_name in ["xgboost_model.pkl", "lightgbm_model.pkl", "baseline_model.pkl"]:
        model_path = MODELS_DIR / model_name
        if model_path.exists():
            model = joblib.load(model_path)
            features_path = MODELS_DIR / "feature_cols.csv"
            feature_cols = pd.read_csv(features_path).iloc[:, 0].tolist()
            logger.info(f"Loaded model: {model_name} ({len(feature_cols)} features)")
            return model, feature_cols

    raise FileNotFoundError("No trained model found. Run: python scripts/train_model.py first.")


def get_latest_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Get the most recent feature row per locomotive for scoring."""
    df = pd.read_parquet(PROC_DIR / "features_engineered.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Get last reading per locomotive
    latest = (
        df.sort_values("timestamp")
        .groupby("loco_id")
        .last()
        .reset_index()
    )

    # Join with maintenance lag
    maint = con.execute("""
        SELECT loco_id, MAX(date) as last_maintenance_date
        FROM maintenance_logs
        GROUP BY loco_id
    """).df()
    maint["last_maintenance_date"] = pd.to_datetime(maint["last_maintenance_date"])
    latest = latest.merge(maint, on="loco_id", how="left")
    latest["days_since_maintenance"] = (
        (latest["timestamp"] - latest["last_maintenance_date"]).dt.days.fillna(999)
    )

    logger.info(f"Loaded {len(latest)} locomotive feature rows for scoring")
    return latest


def generate_shap_top_features(model, X: pd.DataFrame, feature_cols: list) -> list[str]:
    """Generate top SHAP feature explanations for each locomotive."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X[feature_cols].fillna(0))

        top_features_list = []
        for i in range(len(X)):
            top_idx = np.argsort(np.abs(shap_values[i]))[-3:][::-1]
            top = [f"{feature_cols[j]}={X.iloc[i][feature_cols[j]]:.2f}" for j in top_idx]
            top_features_list.append(", ".join(top))

        return top_features_list
    except Exception as e:
        logger.warning(f"SHAP explanations failed: {e}. Using feature importance fallback.")
        return ["explanation_unavailable"] * len(X)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default="today")
    args = parser.parse_args()

    scored_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info("═" * 60)
    logger.info(f"RailGuard AI — Batch Inference (as of {scored_at})")
    logger.info("═" * 60)

    model, feature_cols = load_model_and_features()
    con = duckdb.connect(DB_PATH)
    latest_df = get_latest_features(con)

    # Filter to available feature columns
    # Encode categorical columns before scoring
    from sklearn.preprocessing import LabelEncoder
    for col in latest_df.select_dtypes(include=["object", "category"]).columns:
        if col != "loco_id":
            le = LabelEncoder()
            latest_df[col] = le.fit_transform(latest_df[col].astype(str))

    available_features = [c for c in feature_cols if c in latest_df.columns]
    X = latest_df[available_features].fillna(0)

    # Score
    risk_scores = model.predict_proba(X)[:, 1]
    logger.info(f"Score distribution: mean={risk_scores.mean():.3f}, max={risk_scores.max():.3f}")

    # SHAP explanations
    logger.info("Generating SHAP explanations...")
    top_features = generate_shap_top_features(model, latest_df, available_features)

    # Risk levels
    high_threshold = cfg["inference"]["risk_threshold_high"]
    med_threshold = cfg["inference"]["risk_threshold_medium"]
    risk_levels = [
        "HIGH" if s >= high_threshold
        else "MEDIUM" if s >= med_threshold
        else "LOW"
        for s in risk_scores
    ]

    # Build output
    results = pd.DataFrame({
        "loco_id": latest_df["loco_id"].values,
        "risk_score": np.round(risk_scores, 4),
        "risk_level": risk_levels,
        "top_features": top_features,
        "scored_at": scored_at,
        "days_since_maintenance": latest_df.get("days_since_maintenance", pd.Series([999] * len(latest_df))).values,
    })

    # Write to DuckDB
    con.execute("DROP TABLE IF EXISTS locomotive_risk_scores")
    con.execute("CREATE TABLE locomotive_risk_scores AS SELECT * FROM results")
    count = con.execute("SELECT COUNT(*) FROM locomotive_risk_scores").fetchone()[0]
    logger.success(f"✅ locomotive_risk_scores: {count} locomotives scored")

    # Summary
    by_level = results["risk_level"].value_counts()
    logger.info(f"Risk distribution: HIGH={by_level.get('HIGH', 0)} | MEDIUM={by_level.get('MEDIUM', 0)} | LOW={by_level.get('LOW', 0)}")

    top5 = results.nlargest(5, "risk_score")[["loco_id", "risk_score", "risk_level", "top_features"]]
    logger.info(f"Top 5 at-risk locomotives:\n{top5.to_string(index=False)}")

    # Save parquet
    results.to_parquet(PROC_DIR / f"risk_scores_{datetime.now().strftime('%Y%m%d')}.parquet", index=False)

    con.close()
    logger.success("Inference complete!")
    logger.info("Next: python scripts/ingest_rag.py --collection railguard_docs")


if __name__ == "__main__":
    main()
