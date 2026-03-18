# RailGuard AI — Architecture Documentation

## System Components

### Layer 0: Simulation Engine (`scripts/simulate_data.py`)
Generates 8 synthetic CSV datasets mimicking real railroad operations:
- **150 locomotives** across 3 GE/EMD models with distinct failure profiles
- **1.3M hourly telemetry rows** with injected degradation ramps (72–168h before failure)
- **GPS route events** with stress factors per route
- **Maintenance logs, work orders, inspection reports, operator notes**

Failure injection uses a linear severity ramp so sensors show realistic pre-failure degradation rather than sudden spikes.

### Layer 1: ETL Pipeline (`scripts/run_etl.py`)
- **Ingestion**: Reads raw CSVs, validates against configured bounds
- **Cleaning**: Clips sensor values to valid ranges, forward-fills gaps ≤3h
- **Feature Engineering**: Rolling statistics (1h/6h/24h/7d windows), lag features, derived metrics
- **Storage**: DuckDB for all structured data; Parquet for ML-ready datasets
- **Labels**: Time-based 7-day forward-looking failure label per locomotive-day

### Layer 2: ML Prediction (`scripts/train_model.py`, `run_inference.py`)
- **Model**: XGBoost classifier with `tree_method=hist` for fast CPU training
- **Features**: ~180 engineered features from sensor rolling stats + maintenance lags
- **Training**: Time-based split (never random) to respect temporal ordering
- **Evaluation**: AUC-ROC, Average Precision, Precision@K=20 (fleet-relevant metric)
- **Explainability**: SHAP TreeExplainer for per-locomotive risk factor breakdown
- **Inference**: Batch scoring writes to `locomotive_risk_scores` table in DuckDB

### Layer 3: RAG Ingestion (`scripts/ingest_rag.py`)
- **Embedding model**: `all-MiniLM-L6-v2` (22M params, fast CPU inference, ~90MB)
- **Chunking**: RecursiveCharacterTextSplitter (512 tokens, 64 overlap)
- **Vector store**: ChromaDB persistent local store (~50-80MB for 15K chunks)
- **Metadata**: doc_type, loco_id, date, technician_id, component per chunk
- **Coverage**: maintenance_logs + work_orders + inspection_reports + operator_notes

### Layer 4: LangGraph Agent (`src/agent/graph.py`)
Five-node stateful graph:

```
START → classify_intent → [route] → run_sql_tool → [route] → run_rag_tool
                                  ↘ run_rag_tool ↗          ↓
                                                      combine_evidence
                                                             ↓
                                                    generate_response → END
```

- **classify_intent**: Keyword-based routing to structured/unstructured/hybrid
- **run_sql_tool**: Executes templated DuckDB queries for risk scores, anomalies, history
- **run_rag_tool**: Semantic search over ChromaDB maintenance documents
- **combine_evidence**: Merges structured + unstructured evidence into prompt context
- **generate_response**: Calls Ollama (mistral:7b-instruct-q4_K_M) with grounded prompt

### Layer 5: MLOps (`mlruns/`)
MLflow tracking for:
- All model training runs (hyperparameters, metrics, artifacts)
- Batch inference runs (score distributions, timestamps)
- RAG ingestion runs (chunk counts, model versions)
- Agent queries (latency, tools used, confidence)

### Layer 6: UI & API
- **Streamlit dashboard** (`app/dashboard.py`): Fleet overview, loco detail, NL Q&A
- **FastAPI server** (`app/api.py`): REST endpoints for programmatic access

## Data Flow Diagram

```
Raw CSVs (data/raw/)
    ↓ run_etl.py
DuckDB (data/railguard.duckdb)  ←→  Parquet (data/processed/)
    ↓ train_model.py                      ↓ ingest_rag.py
Models (models/)                    ChromaDB (data/chromadb/)
    ↓ run_inference.py                         ↓
locomotive_risk_scores table     ←→   LangGraph Agent
    ↓                                          ↓
Streamlit Dashboard / FastAPI          Ollama LLM Response
```

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Database | DuckDB | Zero-config, columnar, excellent for analytical queries, no server |
| ML framework | XGBoost | Best tabular ML, fast CPU training with hist method |
| Embeddings | all-MiniLM-L6-v2 | Lightweight, runs well on CPU, good quality for technical text |
| Vector store | ChromaDB | Local persistent, no server, simple Python API |
| LLM | mistral:7b-q4_K_M | Good reasoning at 4.1GB, fits comfortably in 32GB RAM |
| Agent framework | LangGraph | Stateful, auditable, easy to extend with new tools |
| Feature split | Time-based | Prevents data leakage — critical for predictive maintenance |
| Positive weighting | scale_pos_weight=11 | Handles ~8% positive class imbalance in XGBoost |
