# RailGuard AI — Interview Talking Points

## Why This Project is Relevant to a Class I freight railroad

1. **Domain alignment**: Directly models locomotive fleet management — the exact operational
   context a Class I freight railroad operates in every day. Uses realistic sensor types (traction motor temp,
   vibration, brake pressure), routes (Coal Corridor, Transcon), and failure modes.

2. **Addresses a real a Class I freight railroad pain point**: a Class I freight railroad has publicly stated its investment in
   predictive maintenance through its Technology Services group. Unplanned locomotive
   failures cost tens of millions annually fleet-wide.

3. **Shows production thinking**: The system has all layers a real ML platform needs —
   data pipeline, feature store, model registry, batch inference, monitoring, and a
   human-queryable interface. Not just a notebook.

## Demonstrating Sr/Staff-Level Ownership

- **Full vertical ownership**: I designed every layer from data schema to UI without relying
  on a pre-built platform. This is what staff-level engineers do — architect whole systems.

- **Engineering discipline**: Time-based splits to prevent leakage, data quality checks,
  MLflow experiment tracking, pytest coverage, ruff/black linting — all signals of
  production-ready thinking.

- **Tradeoff awareness**: I can discuss why DuckDB over PostgreSQL (zero-config, analytical
  workload), XGBoost over deep learning (tabular data, interpretability, CPU speed), and
  ChromaDB over FAISS (persistence, metadata filtering).

## Architecture Tradeoffs I Can Discuss

**DuckDB vs PostgreSQL**
- DuckDB: zero server, columnar, fast analytics, perfect for local dev and batch workloads
- PostgreSQL: better for transactional writes, concurrent access, production multi-user systems
- For a portfolio project on one machine: DuckDB wins on setup simplicity without sacrificing SQL capability

**XGBoost vs Neural Networks**
- XGBoost: faster training on CPU, better explainability via SHAP, handles tabular data well
- Neural nets: better for raw time-series patterns but require GPU and more data
- With 180 engineered features, tree methods consistently outperform NNs on tabular sensor data

**ChromaDB vs FAISS**
- ChromaDB: persistent, metadata-filterable, Python-native, easy to add/delete docs
- FAISS: faster at pure ANN search, but no built-in metadata filtering or persistence
- For a RAG use case with per-locomotive filtering: ChromaDB is the right choice

**Mistral 7B vs Llama 3 8B**
- Mistral 7B Q4: 4.1GB, good instruction following, strong on factual synthesis tasks
- Llama 3 8B Q4: 4.7GB, slightly better reasoning but 15% more RAM
- For this use case on 32GB RAM, both work. Mistral Q4_K_M is the sweet spot.

## Offline/Local Engineering Decisions

- **No paid APIs**: entire stack runs on free, open-source tools
- **RAM-aware model selection**: 4-bit quantized mistral leaves >20GB for Python processes
- **CPU-optimized training**: `tree_method=hist` in XGBoost, 8 parallel jobs to fully use Ryzen 7
- **Batch over streaming**: no Kafka needed — batch inference on daily schedule is realistic
  for maintenance planning (you don't need second-level predictions for 7-day horizon)

## How This Productionizes to Cloud

"The architecture is deliberately cloud-ready by design:"

- DuckDB → **Snowflake or BigQuery** (same SQL, different execution engine)
- ChromaDB → **Pinecone or Weaviate** (same API pattern, swap client)
- Ollama → **Azure OpenAI or Bedrock Claude** (same LangChain abstractions)
- MLflow local → **MLflow on Databricks or SageMaker** (same tracking API)
- Streamlit local → **Streamlit Cloud or internal Kubernetes deployment**
- scripts/ → **Airflow DAGs or Prefect flows** (orchestration wrapper around same functions)

"The code in `src/` is intentionally decoupled from infrastructure. Swapping any layer
requires changing a config file, not rewriting business logic."

## Key Numbers to Remember for Interviews

- 150 locomotives, 365 days, ~1.3M telemetry rows
- 180 engineered features (rolling stats + lag + derived)
- ~8% positive class rate → requires class weighting
- Target metric: AUC-ROC ~0.87, Precision@K=20 ~0.79
- ~15K RAG chunks from 4 document types
- Agent response time: 8–18s on CPU (Mistral 7B Q4)
- Full pipeline runtime: ~25 minutes on Ryzen 7 8700G
