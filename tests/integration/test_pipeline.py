"""
tests/integration/test_pipeline.py
RailGuard AI — Integration Tests

These tests require the full pipeline to have been run first.
Run with: pytest tests/integration/ -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.etl.utils import load_config

cfg = load_config()
DB_PATH = Path(cfg["etl"]["db_path"])
PROC_DIR = Path(cfg["paths"]["data_dir"]) / "processed"
CHROMA_DIR = Path(cfg["paths"]["chromadb_dir"])


@pytest.mark.skipif(not DB_PATH.exists(), reason="DuckDB not created yet. Run ETL first.")
class TestDuckDBIntegrity:
    def test_all_tables_exist(self):
        import duckdb
        con = duckdb.connect(str(DB_PATH), read_only=True)
        tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
        con.close()
        required = [
            "locomotive_master", "sensor_telemetry", "failure_events",
            "maintenance_logs", "work_orders", "inspection_reports",
            "gps_route_events", "training_dataset",
        ]
        for t in required:
            assert t in tables, f"Missing table: {t}"

    def test_locomotive_master_row_count(self):
        import duckdb
        con = duckdb.connect(str(DB_PATH), read_only=True)
        count = con.execute("SELECT COUNT(*) FROM locomotive_master").fetchone()[0]
        con.close()
        assert count >= 100, f"Expected 100+ locos, got {count}"

    def test_positive_class_rate(self):
        import duckdb
        con = duckdb.connect(str(DB_PATH), read_only=True)
        result = con.execute(
            "SELECT AVG(failure_within_7d) FROM training_dataset"
        ).fetchone()[0]
        con.close()
        assert 0.01 < result < 0.30, f"Unexpected positive rate: {result}"


@pytest.mark.skipif(
    not (PROC_DIR / "training_dataset.parquet").exists(),
    reason="Training data not found. Run ETL first."
)
class TestTrainingData:
    def test_parquet_loadable(self):
        import pandas as pd
        df = pd.read_parquet(PROC_DIR / "training_dataset.parquet")
        assert len(df) > 1000
        assert "failure_within_7d" in df.columns

    def test_no_data_leakage(self):
        """Ensure target is not in feature columns."""
        import pandas as pd
        from src.ml.train import get_feature_matrix
        df = pd.read_parquet(PROC_DIR / "training_dataset.parquet").head(100)
        X, y, cols = get_feature_matrix(df)
        assert "failure_within_7d" not in cols
        assert "failure_date" not in cols


@pytest.mark.skipif(
    not CHROMA_DIR.exists(),
    reason="ChromaDB not created yet. Run ingest_rag.py first."
)
class TestRAGIngestion:
    def test_collection_has_documents(self):
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        coll = client.get_collection(cfg["agent"]["rag"]["collection_name"])
        count = coll.count()
        assert count > 100, f"Expected 100+ chunks, got {count}"

    def test_retrieval_returns_results(self):
        from src.rag.retriever import RailGuardRetriever
        retriever = RailGuardRetriever(
            chroma_dir=str(CHROMA_DIR),
            collection_name=cfg["agent"]["rag"]["collection_name"],
        )
        chunks = retriever.retrieve("traction motor overheating")
        assert len(chunks) > 0
        assert all("text" in c for c in chunks)
        assert all(c["similarity"] >= 0.0 for c in chunks)
