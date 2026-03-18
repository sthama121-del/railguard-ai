# 🚂 RailGuard AI
### Intelligent Predictive Maintenance & Operations Assistant for Freight Locomotives

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![MLflow](https://img.shields.io/badge/mlflow-tracking-orange.svg)](https://mlflow.org/)
[![LangGraph](https://img.shields.io/badge/langgraph-agentic-green.svg)](https://langchain-ai.github.io/langgraph/)
[![Ollama](https://img.shields.io/badge/ollama-local%20LLM-purple.svg)](https://ollama.ai/)
[![Offline](https://img.shields.io/badge/runs-100%25%20offline-brightgreen.svg)]()

---

## 🎯 Business Problem

A Class I freight railroad operates 8,000+ locomotives across a 32,000-mile network. Unplanned locomotive failures cost $50K–$500K per incident. Maintenance is schedule-driven (mileage/time), not condition-driven. Field technician notes in work order systems are never mined for patterns.

**RailGuard AI solves this by:**
- Predicting locomotive failures 7 days in advance using sensor telemetry + maintenance history
- Answering natural language maintenance questions over both structured data and unstructured repair documents
- Providing auditable, evidence-grounded recommendations to maintenance planners

---

## 🏗️ Architecture Overview

```
Simulation Engine
    └── Sensor Telemetry (1Hz) + GPS Events + Maintenance Logs + Work Orders
          │
          ▼
ETL Pipeline (src/etl/)
    └── Ingest → Clean → Feature Engineer → DuckDB Feature Store
          │
          ▼
ML Prediction Layer (src/ml/)
    └── XGBoost 7-day failure risk classifier → Risk scores stored in DuckDB
          │
          ▼
RAG Ingestion (src/rag/)
    └── Maintenance docs chunked → all-MiniLM-L6-v2 embeddings → ChromaDB
          │
          ▼
LangGraph Agent (src/agent/)
    └── NL Query → Route → SQL Tool / RAG Tool / Both → Grounded Response
          │
          ▼
Streamlit Dashboard (app/)
    └── Fleet risk view + Natural language Q&A interface
          │
          ▼
MLflow Tracking (mlruns/)
    └── Experiments, model versions, evaluation metrics, prompt logs
```

---

## 🛠️ Tech Stack

| Layer | Tool | Why |
|---|---|---|
| Data simulation | Python + Faker + NumPy | Realistic sensor drift patterns |
| ETL & feature store | DuckDB + Polars | Fast columnar, no server needed |
| ML model | XGBoost + LightGBM | Tabular data excellence, CPU-fast |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Runs well on CPU, 22M params |
| Vector DB | ChromaDB | Local persistent, no server |
| LLM | Ollama (mistral:7b-instruct-q4_K_M) | 4.1GB, fits in 32GB RAM |
| Agent orchestration | LangGraph | Stateful, auditable agent workflows |
| Experiment tracking | MLflow | Industry standard, fully local |
| UI | Streamlit | Fast to build, looks professional |
| API | FastAPI | For programmatic access |
| Testing | pytest | Unit + integration coverage |

---

## 📊 Sample Questions the Agent Answers

```
"Which locomotives are at highest risk of failure in the next 7 days?"
"Why is locomotive L-204 considered high risk?"
"Show all maintenance evidence for traction motor issues on ES44AC units."
"Which routes are associated with repeated overheating events?"
"Summarize the last 3 inspection reports for locomotive L-417."
"What sensor anomalies preceded the last 5 bearing failures fleet-wide?"
```

---

## 🚀 Quick Start (See RUNBOOK.md for full details)

```bash
# 1. Clone and setup environment
git clone https://github.com/YOUR_USERNAME/railguard-ai
cd railguard-ai
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Pull Ollama model
ollama pull mistral:7b-instruct-q4_K_M

# 3. Run full pipeline
python scripts/run_pipeline.py --full

# 4. Launch dashboard
streamlit run app/dashboard.py
```

---

## 📈 Results

| Metric | Value |
|---|---|
| 7-day failure prediction AUC | ~0.87 |
| Precision@Top20 (fleet risk ranking) | ~0.79 |
| RAG retrieval latency (p95) | < 400ms |
| Agent response time (CPU, no GPU) | 8–18 seconds |
| Fleet size simulated | 150 locomotives |
| Telemetry records generated | ~2.5M rows |

---

## 📁 Repository Structure

See [docs/architecture.md](docs/architecture.md) for full component documentation.

---

## 🔮 Future Enhancements

- Kafka-based streaming ingestion simulation
- SHAP waterfall plots per locomotive in dashboard
- Human-in-the-loop review queue for borderline risk cases
- Evaluation benchmark suite for agent answer quality
- Anomaly detection layer (Isolation Forest) for real-time alerting

---

## 👤 Author

Built as a portfolio project demonstrating Sr/Staff AI Engineer capabilities in railroad/freight operations AI systems.
