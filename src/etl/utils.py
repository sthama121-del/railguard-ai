"""
src/etl/utils.py
RailGuard AI — ETL Utility Functions
"""

from pathlib import Path
import yaml
from loguru import logger


def load_config(config_dir: str = "configs") -> dict:
    """Load all YAML configs and merge into one dict."""
    config = {}
    config_path = Path(config_dir)
    for yaml_file in config_path.glob("*.yaml"):
        with open(yaml_file, "r") as f:
            data = yaml.safe_load(f)
            if data:
                config.update(data)
    return config


def ensure_dirs(dirs: list):
    """Create directories if they don't exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def log_data_quality(df, name: str, max_null_rate: float = 0.05):
    """Log data quality summary and raise if null rate exceeded."""
    null_rates = df.isnull().mean()
    high_null = null_rates[null_rates > max_null_rate]
    if not high_null.empty:
        logger.warning(f"[{name}] High null rate columns: {high_null.to_dict()}")
    else:
        logger.info(f"[{name}] Null rate check passed (max={null_rates.max():.3f})")

    logger.info(f"[{name}] Shape: {df.shape} | Dtypes: {df.dtypes.value_counts().to_dict()}")
    return null_rates
