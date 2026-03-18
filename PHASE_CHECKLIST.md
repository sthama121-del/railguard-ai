# RailGuard AI — Phased Build Checklist

Use this as your weekly build tracker. Check off items as you complete them.

---

## 🟦 WEEK 1 — Phase 1: Environment + Data Simulation + ETL

### Setup (Day 1)
- [ ] Install Python 3.11+, Git, Ollama
- [ ] Unzip project to `C:\Users\srikr\Documents\github\railguard-ai`
- [ ] Run `QUICKSTART.bat` or `QUICKSTART.ps1`
- [ ] Run `python scripts/verify_install.py` — all green
- [ ] Run `ollama pull mistral:7b-instruct-q4_K_M`
- [ ] Test Ollama: `ollama run mistral:7b-instruct-q4_K_M "Hello"`

### Data Simulation (Day 2)
- [ ] Run `python scripts/simulate_data.py --locomotives 150 --days 365`
- [ ] Verify 8 CSV files in `data/raw/`
- [ ] Inspect `locomotive_master.csv` — 150 rows, 3 models
- [ ] Inspect `sensor_telemetry.csv` — ~1.3M rows, failure hours present
- [ ] Spot-check a failure locomotive's telemetry — see degradation ramp

### ETL Pipeline (Day 3)
- [ ] Run `python scripts/run_etl.py`
- [ ] Verify `data/railguard.duckdb` created
- [ ] Verify `data/processed/training_dataset.parquet` exists
- [ ] Check positive class rate is ~5-10%
- [ ] Query DuckDB manually: `python -c "import duckdb; con=duckdb.connect('data/railguard.duckdb'); print(con.execute('SHOW TABLES').df())"`

**Interview story:** "I designed a time-series ETL pipeline that ingests hourly sensor telemetry, applies 7-day rolling feature windows, and creates a labeled ML dataset with temporal integrity — never leaking future data into training."

---

## 🟩 WEEK 2 — Phase 2: ML Model Training

### Training (Day 1-2)
- [ ] Run baseline: `python scripts/train_model.py --model baseline --experiment railguard_v1`
- [ ] Run XGBoost: `python scripts/train_model.py --model xgboost --experiment railguard_v1`
- [ ] Run LightGBM: `python scripts/train_model.py --model lightgbm --experiment railguard_v1`
- [ ] Open MLflow UI: `mlflow ui --port 5000` → verify 3 runs
- [ ] Compare AUC-ROC across runs — XGBoost should win
- [ ] Check feature importance CSV in `models/`

### Inference (Day 3)
- [ ] Run `python scripts/run_inference.py --as-of today`
- [ ] Verify `locomotive_risk_scores` table in DuckDB
- [ ] Check HIGH risk count (should be ~10-15 locomotives)
- [ ] Verify SHAP top features populated per locomotive

**Interview story:** "I used time-based cross-validation to prevent data leakage — a common mistake in predictive maintenance ML. The model achieves ~0.87 AUC with Precision@K=20 around 0.79, which matters more than overall accuracy when you're prioritizing a maintenance queue."

---

## 🟨 WEEK 3 — Phase 3: RAG Ingestion

### Document Prep & Ingestion (Day 1-2)
- [ ] Run `python scripts/ingest_rag.py --collection railguard_docs`
- [ ] Wait for embedding generation (~15 min)
- [ ] Verify `data/chromadb/` directory populated
- [ ] Run `python scripts/test_rag.py --query "traction motor overheating"`
- [ ] Confirm top-5 results with similarity > 0.70

### Validation (Day 3)
- [ ] Test loco-specific retrieval: `python scripts/test_rag.py --query "bearing failure" --loco-id L-204`
- [ ] Test doc-type retrieval: inspect metadata in results
- [ ] Run integration tests: `pytest tests/integration/ -v`

**Interview story:** "I chunked 15,000+ maintenance documents with overlapping windows, embedded them using a 22M-parameter sentence transformer that runs efficiently on CPU, and stored them in ChromaDB with rich metadata for loco-specific filtering. This lets a maintenance planner ask 'what do all the technician notes say about bearing issues on locomotive L-204?' and get cited answers."

---

## 🟧 WEEK 4 — Phase 4: LangGraph Agent

### Agent Testing (Day 1-2)
- [ ] Run smoke tests: `python scripts/test_agent.py`
- [ ] Fix any Ollama connectivity issues (see RUNBOOK Section 12)
- [ ] Run interactive agent: `python scripts/agent_cli.py`
- [ ] Test all 6 sample queries from RUNBOOK Section 7.3
- [ ] Observe tool routing (SQL vs RAG vs both)

### Agent Tuning (Day 3)
- [ ] Edit `configs/agent_config.yaml` → try different `top_k_retrieval` values
- [ ] Try `phi3:mini` as fallback for speed comparison
- [ ] Test edge case: query about a locomotive with no failures
- [ ] Verify citations appear in responses

**Interview story:** "The LangGraph agent uses a stateful 5-node graph that classifies query intent, routes to SQL tools or vector retrieval or both, combines evidence, and generates grounded responses. Every step is auditable — I can see exactly which tools were called and what evidence the LLM used. This prevents hallucination by keeping the LLM in synthesis mode, not recall mode."

---

## 🟥 WEEK 5 — Phase 5: UI, API, Polish

### Dashboard (Day 1)
- [ ] Run: `streamlit run app/dashboard.py`
- [ ] Screenshot Fleet Overview tab with risk chart
- [ ] Screenshot Locomotive Detail tab with sensor trend
- [ ] Screenshot Ask RailGuard AI tab with agent response
- [ ] Add screenshots to `docs/` and reference in README

### API (Day 2)
- [ ] Run: `uvicorn app.api:app --reload --port 8000`
- [ ] Open Swagger UI: `http://localhost:8000/docs`
- [ ] Test `/fleet/at-risk?threshold=0.75` endpoint
- [ ] Test `/agent/query` endpoint via Swagger

### Final Polish (Day 3)
- [ ] Run all tests: `pytest tests/ -v --cov=src`
- [ ] Run linting: `ruff check src/ && black --check src/`
- [ ] Update README with actual metric numbers from your MLflow run
- [ ] Create GitHub repo and push
- [ ] Add repo URL to your resume/LinkedIn

**Interview story:** "I built a production-inspired stack: REST API with FastAPI, interactive dashboard with Streamlit, full test coverage with pytest, linting with ruff/black, and MLflow for experiment tracking. Every major decision is documented in docs/architecture.md so I can walk any engineer through the system in 15 minutes."

---

## 🏆 DEMO READY CHECKLIST

Before any interview demo:
- [ ] `mlflow ui --port 5000` running in background terminal
- [ ] `streamlit run app/dashboard.py` running in background terminal
- [ ] `ollama serve` confirmed running
- [ ] `python scripts/demo_data.py` tested — shows tables and stats
- [ ] `python scripts/agent_cli.py` tested with 3 queries
- [ ] README updated with your actual AUC score
- [ ] GitHub repo is public and README renders correctly
- [ ] `docs/interview_talking_points.md` reviewed

---

## ⏱ Time Estimates (Ryzen 7 8700G, 32GB RAM)

| Step | Expected Time |
|---|---|
| simulate_data.py | 3–6 min |
| run_etl.py | 8–15 min |
| train_model.py (XGBoost) | 3–6 min |
| run_inference.py | 2–4 min |
| ingest_rag.py | 10–20 min |
| Full pipeline (--full) | 30–50 min |
| Agent response (Mistral 7B Q4) | 8–18 sec per query |
