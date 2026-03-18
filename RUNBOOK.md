# 📋 RUNBOOK — RailGuard AI
## Complete Setup, Execution, and Operations Guide

**System:** Windows 11 | AMD Ryzen 7 8700G | 32 GB RAM | No dedicated GPU  
**Project Root:** `C:\Users\srikr\Documents\github\railguard-ai`

---

## TABLE OF CONTENTS

1. [Prerequisites Installation](#1-prerequisites-installation)
2. [Project Setup](#2-project-setup)
3. [Ollama LLM Setup](#3-ollama-llm-setup)
4. [Phase 1 — Data Simulation & ETL](#4-phase-1--data-simulation--etl)
5. [Phase 2 — ML Model Training](#5-phase-2--ml-model-training)
6. [Phase 3 — RAG Ingestion](#6-phase-3--rag-ingestion)
7. [Phase 4 — LangGraph Agent](#7-phase-4--langgraph-agent)
8. [Phase 5 — Dashboard & API](#8-phase-5--dashboard--api)
9. [MLflow Tracking](#9-mlflow-tracking)
10. [Running Tests](#10-running-tests)
11. [Full Pipeline Run (One Command)](#11-full-pipeline-run-one-command)
12. [Troubleshooting](#12-troubleshooting)
13. [Interview Demo Script](#13-interview-demo-script)

---

## 1. Prerequisites Installation

### 1.1 Install Python 3.11+

```
Download: https://www.python.org/downloads/windows/
During install: CHECK "Add Python to PATH"
Verify:
  python --version   → should show 3.11.x or 3.12.x
```

### 1.2 Install Git

```
Download: https://git-scm.com/download/win
Use defaults during install
Verify:
  git --version
```

### 1.3 Install Ollama

```
Download: https://ollama.ai/download (Windows installer)
Run installer, accept defaults
Ollama runs as a background service on port 11434
Verify:
  ollama --version
  curl http://localhost:11434/api/tags    ← should return JSON
```

### 1.4 Install VS Code (recommended for editing)

```
Download: https://code.visualstudio.com/
Recommended extensions: Python, Pylance, GitLens
```

---

## 2. Project Setup

Open **Windows Terminal** or **PowerShell** as normal user (not admin).

### 2.1 Navigate to your GitHub folder

```powershell
cd C:\Users\srikr\Documents\github
```

### 2.2 Clone or unzip the project

**If unzipping this archive:**
```powershell
# After downloading railguard-ai.zip, extract it here:
Expand-Archive -Path "$env:USERPROFILE\Downloads\railguard-ai.zip" -DestinationPath "C:\Users\srikr\Documents\github\"
cd C:\Users\srikr\Documents\github\railguard-ai
```

**If cloning from GitHub:**
```powershell
git clone https://github.com/YOUR_USERNAME/railguard-ai
cd railguard-ai
```

### 2.3 Create and activate virtual environment

```powershell
python -m venv venv
venv\Scripts\activate

# You should see (venv) prefix in your prompt
# Example: (venv) PS C:\Users\srikr\Documents\github\railguard-ai>
```

### 2.4 Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 2.5 Install all dependencies

```powershell
pip install -r requirements.txt
```

**Expected install time:** 5–10 minutes (downloads ~2 GB of packages)  
**Note:** sentence-transformers will download the embedding model (~90MB) on first use.

### 2.6 Verify installation

```powershell
python scripts/verify_install.py
```

Expected output:
```
✅ Python 3.11+ OK
✅ DuckDB OK
✅ XGBoost OK
✅ LightGBM OK
✅ ChromaDB OK
✅ LangChain OK
✅ LangGraph OK
✅ MLflow OK
✅ Streamlit OK
✅ sentence-transformers OK
✅ Ollama reachable at localhost:11434
All checks passed. Ready to run RailGuard AI.
```

---

## 3. Ollama LLM Setup

### 3.1 Pull the primary model (mistral 7B quantized)

```powershell
ollama pull mistral:7b-instruct-q4_K_M
```

**Download size:** ~4.1 GB  
**RAM usage at inference:** ~5–6 GB  
**Expected time to pull:** 5–15 minutes depending on internet speed

### 3.2 Pull the embedding model (optional, for Ollama-based embeddings)

```powershell
ollama pull nomic-embed-text
```

**Download size:** ~274 MB  
**Note:** We use sentence-transformers by default (faster on CPU). This is optional.

### 3.3 Pull fallback fast model (optional)

```powershell
ollama pull phi3:mini
```

**Download size:** ~2.2 GB  
**Use case:** Faster responses when you need speed over quality

### 3.4 Verify Ollama is working

```powershell
ollama run mistral:7b-instruct-q4_K_M "Explain predictive maintenance in one sentence."
```

Expected: A coherent one-sentence response in ~5–15 seconds.

### 3.5 Test Ollama API directly

```powershell
curl -X POST http://localhost:11434/api/generate `
  -H "Content-Type: application/json" `
  -d '{"model": "mistral:7b-instruct-q4_K_M", "prompt": "Hello", "stream": false}'
```

---

## 4. Phase 1 — Data Simulation & ETL

### 4.1 Generate synthetic railroad data

```powershell
python scripts/simulate_data.py --locomotives 150 --days 365
```

**What this does:**
- Creates 150 locomotive records (mix of GE ES44AC, SD70ACe, AC4400CW models)
- Generates 1 year of hourly sensor telemetry (~1.3M rows)
- Generates GPS/route events for each locomotive
- Generates realistic maintenance logs, work orders, inspection reports
- Injects failure patterns: overheating, bearing wear, brake pressure drops
- Outputs to `data/raw/`

**Expected runtime:** 2–5 minutes  
**Output files:**
```
data/raw/
  locomotive_master.csv          (~150 rows)
  sensor_telemetry.csv           (~1.3M rows, ~200MB)
  gps_route_events.csv           (~180K rows)
  maintenance_logs.csv           (~8K rows)
  work_orders.csv                (~3K rows)
  inspection_reports.csv         (~2K rows)
  failure_events.csv             (~450 rows)
  operator_notes.csv             (~5K rows)
```

### 4.2 Run ETL pipeline

```powershell
python scripts/run_etl.py
```

**What this does:**
- Validates raw data (null checks, range checks, referential integrity)
- Cleans and normalizes sensor readings
- Engineers features: rolling windows (1h, 6h, 24h, 7d), lag features, route stress flags
- Loads everything into DuckDB at `data/railguard.duckdb`
- Creates a labeled training dataset with 7-day failure target

**Expected runtime:** 3–8 minutes  
**Output:**
```
data/processed/
  telemetry_clean.parquet
  features_engineered.parquet
  training_dataset.parquet        ← ML-ready labeled dataset
data/railguard.duckdb             ← Main database
logs/etl_run_YYYYMMDD.log
```

### 4.3 Verify ETL output

```powershell
python scripts/verify_data.py
```

Expected:
```
✅ locomotive_master: 150 rows
✅ sensor_telemetry: 1,296,000 rows
✅ feature matrix: 184 features, 126,000 rows
✅ training_dataset: positive class rate = 8.2%
✅ DuckDB tables: 9 tables loaded
ETL verification passed.
```

---

## 5. Phase 2 — ML Model Training

### 5.1 Train baseline model (Logistic Regression)

```powershell
python scripts/train_model.py --model baseline --experiment railguard_v1
```

### 5.2 Train primary model (XGBoost)

```powershell
python scripts/train_model.py --model xgboost --experiment railguard_v1
```

### 5.3 Train challenger model (LightGBM)

```powershell
python scripts/train_model.py --model lightgbm --experiment railguard_v1
```

**Expected runtime per model:** 2–5 minutes on CPU  
**MLflow tracking:** All runs logged automatically to `mlruns/`

**Expected metrics (XGBoost):**
```
AUC-ROC:         0.86–0.89
Precision@K=20:  0.75–0.82
Recall@K=20:     0.68–0.76
F1 (threshold=0.4): 0.72–0.78
```

### 5.4 View MLflow experiment results

```powershell
mlflow ui --port 5000
```

Open browser: `http://localhost:5000`  
Compare runs, view metrics, download artifacts.

### 5.5 Register the best model

```powershell
python scripts/register_model.py --experiment railguard_v1 --metric auc_roc
```

This registers the best-performing model to MLflow Model Registry under name `railguard_failure_predictor`.

### 5.6 Run batch inference (score all active locomotives)

```powershell
python scripts/run_inference.py --as-of today
```

**Output:** `data/processed/risk_scores_YYYYMMDD.parquet`  
Also writes risk scores into DuckDB table `locomotive_risk_scores`.

### 5.7 Generate SHAP explanations

```powershell
python scripts/explain_model.py --top-n 20
```

**Output:** `data/processed/shap_explanations.parquet`  
Top feature contributions per locomotive stored for agent retrieval.

---

## 6. Phase 3 — RAG Ingestion

### 6.1 Prepare unstructured documents

```powershell
python scripts/prepare_documents.py
```

**What this does:**
- Converts maintenance logs, operator notes, inspection reports to structured text chunks
- Generates synthetic "repair manual" sections for common failure modes
- Outputs text files to `data/documents/`

### 6.2 Ingest documents into ChromaDB

```powershell
python scripts/ingest_rag.py --collection railguard_docs
```

**What this does:**
- Loads all documents from `data/documents/`
- Chunks text using RecursiveCharacterTextSplitter (chunk_size=512, overlap=64)
- Generates embeddings using `sentence-transformers/all-MiniLM-L6-v2` (runs on CPU)
- Stores embeddings + metadata in ChromaDB at `data/chromadb/`
- Metadata includes: loco_id, doc_type, date, component, technician_id

**Expected runtime:** 5–15 minutes (embedding ~15K documents)  
**Output:** `data/chromadb/` directory (~50–80 MB)

### 6.3 Verify RAG retrieval

```powershell
python scripts/test_rag.py --query "traction motor overheating on ES44AC"
```

Expected output:
```
Top 5 retrieved chunks:
  [0.91] maintenance_log_L204_2024-08-14: "Traction motor TM-2 running 15°C above spec..."
  [0.88] inspection_report_L117_2024-09-02: "Found carbon brush wear on TM-1, TM-3..."
  [0.85] operator_note_L204_2024-08-10: "Engineer reported burning smell near cab..."
  [0.83] work_order_WO-4521: "Replaced TM-2 armature, cleaned cooling fins..."
  [0.81] inspection_report_L204_2024-07-28: "Pre-trip: all temps nominal, recommend watch..."
RAG test passed.
```

---

## 7. Phase 4 — LangGraph Agent

### 7.1 Start Ollama (if not already running)

Ollama starts automatically as a Windows service after installation.  
If needed, start manually:
```powershell
ollama serve
```

Keep this terminal open OR let it run in the background.

### 7.2 Test the agent with sample queries

```powershell
python scripts/test_agent.py
```

This runs 6 pre-defined test queries and shows the agent's reasoning trace + response.

### 7.3 Run the agent interactively (CLI)

```powershell
python scripts/agent_cli.py
```

Example session:
```
RailGuard AI Agent > Which locomotives are at highest risk in the next 7 days?

[Agent thinking...]
→ Classified as: STRUCTURED_QUERY
→ Calling SQL tool: SELECT loco_id, risk_score, top_features FROM locomotive_risk_scores...
→ Found 8 high-risk locomotives (score > 0.75)
→ Calling RAG tool for supporting evidence on top 3...
→ Retrieved 12 maintenance documents

Response:
The 3 highest-risk locomotives are:
1. L-204 (risk: 0.91) — Traction motor anomaly detected 6 of last 7 days...
2. L-117 (risk: 0.87) — Bearing vibration trending up 18% over 14 days...
3. L-389 (risk: 0.83) — Brake cylinder pressure 12% below baseline...

Supporting evidence from maintenance history: [3 citations shown]

RailGuard AI Agent > Why is L-204 high risk?
...
```

### 7.4 Agent node architecture

The LangGraph workflow has these nodes:
```
[START]
  ↓
[query_classifier]     ← Classifies intent: structured/unstructured/hybrid
  ↓
[tool_router]          ← Decides which tools to call
  ↓
[sql_tool]             ← Queries DuckDB for predictions, telemetry, history
[rag_tool]             ← Retrieves relevant documents from ChromaDB
  ↓
[evidence_combiner]    ← Merges structured + unstructured evidence
  ↓
[response_generator]   ← Calls Ollama to generate grounded final response
  ↓
[output_validator]     ← Checks for hallucination flags, formats citations
  ↓
[END]
```

---

## 8. Phase 5 — Dashboard & API

### 8.1 Launch Streamlit dashboard

```powershell
streamlit run app/dashboard.py
```

Open browser: `http://localhost:8501`

**Dashboard tabs:**
- **Fleet Overview** — Risk score map, top 20 at-risk locomotives, trend charts
- **Locomotive Detail** — Select any loco, see sensor history, risk score, SHAP features
- **Maintenance Evidence** — RAG-retrieved documents for selected locomotive
- **Ask RailGuard** — Natural language Q&A interface powered by LangGraph agent
- **MLflow Metrics** — Embedded model performance dashboard

### 8.2 Launch FastAPI server (programmatic access)

```powershell
uvicorn app.api:app --reload --port 8000
```

Open browser: `http://localhost:8000/docs` for Swagger UI

**Available endpoints:**
```
GET  /fleet/risk-scores              ← All locomotive risk scores
GET  /locomotive/{loco_id}/detail    ← Full detail for one locomotive
POST /agent/query                    ← Natural language query to agent
GET  /fleet/at-risk?threshold=0.75   ← Locomotives above risk threshold
GET  /health                         ← System health check
```

---

## 9. MLflow Tracking

### 9.1 Launch MLflow UI

```powershell
mlflow ui --port 5000 --backend-store-uri mlruns/
```

Open browser: `http://localhost:5000`

### 9.2 What is tracked

| Category | What's logged |
|---|---|
| Model training | Hyperparameters, metrics (AUC, F1, Precision@K), feature importance |
| Model artifacts | Trained model file, SHAP plots, confusion matrix |
| Batch inference | Run timestamp, records scored, score distribution |
| RAG ingestion | Number of docs, chunk count, embedding model version |
| Agent queries | Query text, tools used, response time, Ollama model version |
| Data pipeline | Row counts, null rates, feature stats per ETL run |

### 9.3 Model registry

```powershell
# List registered models
python -c "import mlflow; client = mlflow.tracking.MlflowClient(); [print(m.name) for m in client.search_registered_models()]"
```

---

## 10. Running Tests

### 10.1 Run all tests

```powershell
pytest tests/ -v
```

### 10.2 Run unit tests only

```powershell
pytest tests/unit/ -v
```

### 10.3 Run integration tests only

```powershell
pytest tests/integration/ -v
```

### 10.4 Run with coverage report

```powershell
pytest tests/ --cov=src --cov-report=html
# Open: htmlcov/index.html
```

### 10.5 Run linting

```powershell
ruff check src/
black --check src/
```

### 10.6 Auto-fix formatting

```powershell
black src/
ruff check src/ --fix
```

---

## 11. Full Pipeline Run (One Command)

After completing initial setup (Steps 1–3), you can run the entire pipeline:

```powershell
python scripts/run_pipeline.py --full
```

**What `--full` does (in order):**
1. Simulate data (150 locos, 365 days)
2. Run ETL pipeline
3. Train XGBoost model (primary) + log to MLflow
4. Run batch inference
5. Generate SHAP explanations
6. Prepare and ingest RAG documents
7. Run agent smoke tests
8. Print summary report

**Total expected runtime:** 20–40 minutes on your hardware  
**After completion:** Run `streamlit run app/dashboard.py` to see results.

**Incremental run (skip simulation if data exists):**
```powershell
python scripts/run_pipeline.py --skip-simulation
```

**ML only (retrain model, keep existing data):**
```powershell
python scripts/run_pipeline.py --ml-only
```

---

## 12. Troubleshooting

### Ollama not responding

```powershell
# Check if Ollama service is running
Get-Service -Name "ollama" -ErrorAction SilentlyContinue
# Or check process
Get-Process ollama

# Restart if needed
ollama serve
```

### Out of memory during inference

```powershell
# Use the smaller model
# Edit configs/agent_config.yaml:
#   llm_model: phi3:mini   (instead of mistral:7b-instruct-q4_K_M)
```

### ChromaDB lock error

```powershell
# Delete lock file if process was interrupted
Remove-Item data\chromadb\.lock -ErrorAction SilentlyContinue
```

### DuckDB "database is locked"

```powershell
# Make sure no other Python processes have the DB open
# Kill any hung processes:
Get-Process python | Stop-Process
```

### sentence-transformers slow first run

First run downloads the model (~90MB). Subsequent runs use cache at:
`C:\Users\srikr\.cache\huggingface\hub\`

### MLflow UI shows empty

```powershell
# Make sure you're in the project root when running mlflow ui
cd C:\Users\srikr\Documents\github\railguard-ai
mlflow ui --backend-store-uri mlruns/
```

### pip install fails on lightgbm

```powershell
# Install Visual C++ redistributable if needed
# Download: https://aka.ms/vs/17/release/vc_redist.x64.exe
# Then retry: pip install lightgbm
```

---

## 13. Interview Demo Script

### Recommended demo flow (15 minutes)

**Step 1 — Show the architecture (2 min)**
```
Open docs/architecture.md or show the README diagram.
Say: "This is a full end-to-end AI system with 5 integrated layers..."
```

**Step 2 — Show the data (2 min)**
```powershell
python scripts/demo_data.py
# Shows sample rows from each table, row counts, feature stats
```

**Step 3 — Show MLflow (2 min)**
```
Open http://localhost:5000
Walk through: experiment runs, metric comparison, best model AUC
Say: "Every model run is tracked. I can reproduce any result."
```

**Step 4 — Show the dashboard (3 min)**
```
Open http://localhost:8501
Fleet Overview tab → show top at-risk locomotives
Click into L-204 → show sensor trends + SHAP explanation
Switch to Maintenance Evidence tab → show RAG results
```

**Step 5 — Live agent query (4 min)**
```powershell
python scripts/agent_cli.py
```
Type: `Which locomotives are at highest risk in the next 7 days?`
Show the reasoning trace, tool calls, citations.
Then: `Why is L-204 high risk? Show me the maintenance evidence.`

**Step 6 — Code walkthrough (2 min)**
```
Open src/agent/graph.py → show LangGraph node definitions
Open src/ml/train.py → show feature engineering pipeline
Say: "The code is production-inspired: typed, tested, logged, configurable."
```

---

## 📁 Key File Reference

```
railguard-ai/
├── README.md                    ← Project overview
├── RUNBOOK.md                   ← This file
├── requirements.txt             ← All Python dependencies
├── configs/
│   ├── pipeline_config.yaml     ← ETL and simulation settings
│   ├── model_config.yaml        ← ML hyperparameters
│   └── agent_config.yaml        ← LLM model, RAG settings
├── scripts/
│   ├── run_pipeline.py          ← MASTER ORCHESTRATOR
│   ├── simulate_data.py         ← Data simulation
│   ├── run_etl.py               ← ETL pipeline
│   ├── train_model.py           ← ML training
│   ├── run_inference.py         ← Batch scoring
│   ├── ingest_rag.py            ← ChromaDB ingestion
│   ├── agent_cli.py             ← Interactive agent
│   ├── test_agent.py            ← Agent smoke tests
│   ├── verify_install.py        ← Environment check
│   └── demo_data.py             ← Interview demo helper
├── src/
│   ├── etl/                     ← ETL pipeline modules
│   ├── ml/                      ← ML training & inference
│   ├── rag/                     ← RAG ingestion & retrieval
│   └── agent/                   ← LangGraph agent
├── app/
│   ├── dashboard.py             ← Streamlit UI
│   └── api.py                   ← FastAPI server
├── data/
│   ├── raw/                     ← Simulated raw CSVs
│   ├── processed/               ← Cleaned parquet files
│   ├── documents/               ← Text docs for RAG
│   ├── chromadb/                ← Vector store
│   └── railguard.duckdb         ← Main database
├── tests/
│   ├── unit/                    ← Unit tests
│   └── integration/             ← Integration tests
├── mlruns/                      ← MLflow tracking data
├── models/                      ← Saved model artifacts
├── notebooks/
│   ├── 01_eda.ipynb             ← Exploratory analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_evaluation.ipynb
│   └── 04_rag_evaluation.ipynb
└── docs/
    ├── architecture.md          ← Detailed architecture docs
    ├── data_dictionary.md       ← Column-level documentation
    └── interview_talking_points.md
```

---

*RailGuard AI — Built for a Class I freight railroad-style Sr/Staff AI Engineer portfolio demonstration*  
*100% offline | No paid APIs | Runs on AMD Ryzen 7 8700G + 32GB RAM*
