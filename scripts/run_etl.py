"""
scripts/run_etl.py
RailGuard AI — ETL Pipeline

Reads raw CSVs → cleans → engineers features → loads to DuckDB
Creates ML-ready labeled training dataset with 7-day failure target.

Usage:
    python scripts/run_etl.py
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config, ensure_dirs, log_data_quality

cfg = load_config()
RAW_DIR = Path(cfg["paths"]["data_dir"]) / "raw"
PROC_DIR = Path(cfg["paths"]["data_dir"]) / "processed"
DB_PATH = cfg["etl"]["db_path"]

ROLLING_WINDOWS = [1, 6, 24, 168]   # hours
SENSORS = [
    "engine_temp_c", "oil_pressure_psi", "vibration_g",
    "brake_pressure_psi", "fuel_flow_gph", "coolant_temp_c",
    "traction_motor_temp_c", "axle_speed_rpm"
]


def load_raw(filename: str) -> pd.DataFrame:
    path = RAW_DIR / filename
    df = pd.read_csv(path)
    logger.info(f"Loaded {filename}: {len(df):,} rows")
    return df


def clean_telemetry(df: pd.DataFrame) -> pd.DataFrame:
    """Clean sensor telemetry data."""
    logger.info("Cleaning telemetry data...")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["loco_id", "timestamp"]).reset_index(drop=True)

    # Clip sensors to valid bounds
    bounds = cfg["etl"]["quality_checks"]["sensor_bounds"]
    for sensor, (lo, hi) in bounds.items():
        if sensor in df.columns:
            df[sensor] = df[sensor].clip(lo, hi)

    # Forward fill small gaps (max 3 hours)
    df[SENSORS] = df.groupby("loco_id")[SENSORS].transform(
        lambda x: x.fillna(method="ffill", limit=3)
    )

    null_rate = df[SENSORS].isnull().mean().max()
    logger.info(f"Post-clean max null rate: {null_rate:.4f}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer rolling statistics and derived features."""
    logger.info("Engineering features...")
    dfs = []

    for loco_id, group in df.groupby("loco_id"):
        group = group.sort_values("timestamp").copy()
        group = group.set_index("timestamp")

        for window in ROLLING_WINDOWS:
            rolled = group[SENSORS].rolling(f"{window}h", min_periods=max(1, window // 2))
            for stat in ["mean", "max", "std"]:
                suffix = f"_{stat}_{window}h"
                group[[s + suffix for s in SENSORS]] = getattr(rolled, stat)()

        # Lag features
        for lag in [1, 6, 24]:
            for sensor in ["engine_temp_c", "vibration_g", "traction_motor_temp_c", "brake_pressure_psi"]:
                group[f"{sensor}_lag_{lag}h"] = group[sensor].shift(lag)

        # Derived features
        group["engine_temp_delta_24h"] = group["engine_temp_c"] - group["engine_temp_c"].shift(24)
        group["vibration_trend_7d"] = group["vibration_g"].rolling("168h").apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 2 else 0, raw=True
        )
        group["brake_pressure_deviation"] = group["brake_pressure_psi"] - group["brake_pressure_psi"].rolling("24h").mean()
        group["anomaly_flag"] = (
            (group["engine_temp_c"] > 100) |
            (group["vibration_g"] > 2.0) |
            (group["brake_pressure_psi"] < 90) |
            (group["traction_motor_temp_c"] > 130)
        ).astype(int)
        group["consecutive_anomaly_count"] = group["anomaly_flag"].rolling("24h").sum()

        group = group.reset_index()
        group["loco_id"] = loco_id
        dfs.append(group)

    result = pd.concat(dfs, ignore_index=True)
    logger.info(f"Feature engineering complete: {result.shape[1]} features")
    return result


def create_training_labels(
    feature_df: pd.DataFrame, failure_df: pd.DataFrame
) -> pd.DataFrame:
    """Create 7-day ahead failure labels for ML training."""
    logger.info("Creating 7-day failure labels...")

    failure_df["failure_timestamp"] = pd.to_datetime(failure_df["failure_timestamp"])

    # For each row: did this loco have a failure in the next 7 days?
    failure_lookup = {}
    for _, f in failure_df.iterrows():
        lid = f["loco_id"]
        ft = f["failure_timestamp"]
        if lid not in failure_lookup:
            failure_lookup[lid] = []
        failure_lookup[lid].append(ft)

    def has_failure_next_7d(row):
        failures = failure_lookup.get(row["loco_id"], [])
        horizon = row["timestamp"] + pd.Timedelta(days=7)
        return int(any(row["timestamp"] < f <= horizon for f in failures))

    # Downsample to daily for ML (not hourly — too large)
    feature_df["date"] = feature_df["timestamp"].dt.date
    daily = (
        feature_df
        .sort_values("timestamp")
        .groupby(["loco_id", "date"])
        .last()
        .reset_index()
    )

    logger.info(f"Computing labels for {len(daily):,} daily rows...")
    daily["failure_within_7d"] = daily.apply(has_failure_next_7d, axis=1)

    pos_rate = daily["failure_within_7d"].mean()
    logger.info(f"Positive class rate: {pos_rate:.3f} ({pos_rate*100:.1f}%)")
    return daily


def load_to_duckdb(tables: dict):
    """Load all processed DataFrames into DuckDB."""
    logger.info(f"Loading {len(tables)} tables into DuckDB: {DB_PATH}")
    con = duckdb.connect(DB_PATH)
    for table_name, df in tables.items():
        con.execute(f"DROP TABLE IF EXISTS {table_name}")
        con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM df")
        count = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        logger.info(f"  ✅ {table_name}: {count:,} rows")
    con.close()


def main():
    ensure_dirs([PROC_DIR])

    logger.info("═" * 60)
    logger.info("RailGuard AI — ETL Pipeline")
    logger.info("═" * 60)

    # Load raw data
    loco_df = load_raw("locomotive_master.csv")
    telemetry_df = load_raw("sensor_telemetry.csv")
    failure_df = load_raw("failure_events.csv")
    maint_df = load_raw("maintenance_logs.csv")
    wo_df = load_raw("work_orders.csv")
    insp_df = load_raw("inspection_reports.csv")
    op_notes_df = load_raw("operator_notes.csv")
    gps_df = load_raw("gps_route_events.csv")

    # Clean
    telemetry_clean = clean_telemetry(telemetry_df)
    telemetry_clean.to_parquet(PROC_DIR / "telemetry_clean.parquet", index=False)
    logger.success("✅ telemetry_clean.parquet saved")

    # Feature engineering (this is the heavy step — 5–10 min on Ryzen 7)
    logger.info("Starting feature engineering (this takes a few minutes)...")
    features_df = engineer_features(telemetry_clean)
    features_df.to_parquet(PROC_DIR / "features_engineered.parquet", index=False)
    logger.success("✅ features_engineered.parquet saved")

    # Create labeled training set
    training_df = create_training_labels(features_df, failure_df)
    training_df.to_parquet(PROC_DIR / "training_dataset.parquet", index=False)
    logger.success("✅ training_dataset.parquet saved")

    # Add maintenance lag features
    maint_df["date"] = pd.to_datetime(maint_df["date"])
    latest_maint = (
        maint_df.sort_values("date")
        .groupby("loco_id")["date"]
        .max()
        .reset_index()
        .rename(columns={"date": "last_maintenance_date"})
    )
    training_df["timestamp"] = pd.to_datetime(training_df["timestamp"])
    training_df = training_df.merge(latest_maint, on="loco_id", how="left")
    training_df["days_since_maintenance"] = (
        (training_df["timestamp"] - training_df["last_maintenance_date"])
        .dt.days.fillna(999)
    )

    # Load into DuckDB
    load_to_duckdb({
        "locomotive_master": loco_df,
        "sensor_telemetry": telemetry_clean,
        "failure_events": failure_df,
        "maintenance_logs": maint_df,
        "work_orders": wo_df,
        "inspection_reports": insp_df,
        "operator_notes": op_notes_df,
        "gps_route_events": gps_df,
        "training_dataset": training_df,
    })

    logger.info("═" * 60)
    logger.success("ETL pipeline complete!")
    logger.info("Next step: python scripts/train_model.py --model xgboost --experiment railguard_v1")


if __name__ == "__main__":
    main()
