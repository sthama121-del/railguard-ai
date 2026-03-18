# 🚀 YOUR FIRST CODING SESSION
## Start Here — What To Do Right After Unzipping

**Estimated time for this session: 60–90 minutes**  
**Goal: Get data simulated, ETL done, and your first risk scores generated**

---

## Step 1 — Unzip and Navigate (2 min)

Open **PowerShell** (search it in Start menu):

```powershell
# Extract the zip (adjust path if needed)
Expand-Archive -Path "$env:USERPROFILE\Downloads\railguard-ai.zip" -DestinationPath "C:\Users\srikr\Documents\github\"

# Navigate into the project
cd C:\Users\srikr\Documents\github\railguard-ai

# Confirm you see these files
ls
# Should show: README.md, RUNBOOK.md, requirements.txt, scripts/, src/, etc.
```

---

## Step 2 — Python Virtual Environment (3 min)

```powershell
# Create the virtual environment
python -m venv venv

# Activate it (you must do this every new terminal session)
venv\Scripts\activate

# You should see (venv) prefix in your prompt:
# (venv) PS C:\Users\srikr\Documents\github\railguard-ai>

# Upgrade pip
python -m pip install --upgrade pip
```

---

## Step 3 — Install Dependencies (5–10 min)

```powershell
pip install -r requirements.txt
```

☕ This installs ~2GB of packages. Get a coffee.  
Expected output ends with: `Successfully installed ...`

---

## Step 4 — Verify Everything Installed (1 min)

```powershell
python scripts/verify_install.py
```

**Expected output:**
```
✅ Python 3.11+ OK
✅ DuckDB OK
✅ XGBoost OK
... (all green)
✅ Ollama reachable at localhost:11434   ← needs Ollama running
All checks passed. Ready to run RailGuard AI.
```

**If Ollama check fails:**
- Download Ollama from https://ollama.ai/download
- Install it (it runs as a background service)
- Re-run `python scripts/verify_install.py`

---

## Step 5 — Pull the LLM Model (5–15 min, one-time)

```powershell
ollama pull mistral:7b-instruct-q4_K_M
```

This is ~4.1 GB. Pull it now while you read the rest of this doc.

---

## Step 6 — Simulate Railroad Data (3–6 min)

```powershell
python scripts/simulate_data.py --locomotives 150 --days 365
```

Watch the output — it shows each dataset being generated:
```
✅ locomotive_master.csv → 150 rows
✅ sensor_telemetry.csv → 1,314,000 rows
✅ failure_events.csv → 447 rows
... etc
```

After it finishes, peek at the data:
```powershell
# Quick look at what was generated
python -c "
import pandas as pd
loco = pd.read_csv('data/raw/locomotive_master.csv')
print('Locomotives:')
print(loco[['loco_id','model','failure_profile','age_years']].head(5))
print()
tele = pd.read_csv('data/raw/sensor_telemetry.csv', nrows=3)
print('Telemetry sample:')
print(tele[['loco_id','timestamp','engine_temp_c','vibration_g','is_failure_hour']])
"
```

---

## Step 7 — Run ETL Pipeline (8–15 min)

```powershell
python scripts/run_etl.py
```

This is the most important step — it cleans data, engineers 180+ features, and loads everything into DuckDB.

When it finishes:
```powershell
# Verify DuckDB was created
python -c "
import duckdb
con = duckdb.connect('data/railguard.duckdb', read_only=True)
tables = con.execute('SHOW TABLES').df()
print(tables)
counts = {}
for t in tables['name']:
    counts[t] = con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
print(counts)
"
```

You should see 9 tables with thousands of rows each.

---

## Step 8 — Train Your First Model (3–6 min)

```powershell
python scripts/train_model.py --model xgboost --experiment railguard_v1
```

When done, open MLflow to see results:
```powershell
# Open a NEW terminal (keep this one for running scripts)
# In the new terminal:
cd C:\Users\srikr\Documents\github\railguard-ai
venv\Scripts\activate
mlflow ui --port 5000
```

Open browser: **http://localhost:5000**  
Click on `railguard_v1` → click on the run → see your AUC score.

---

## Step 9 — Score All Locomotives (2–4 min)

```powershell
python scripts/run_inference.py --as-of today
```

Now check who's at risk:
```powershell
python -c "
import duckdb
con = duckdb.connect('data/railguard.duckdb', read_only=True)
high_risk = con.execute('''
    SELECT rs.loco_id, rs.risk_score, rs.risk_level, rs.top_features, lm.model
    FROM locomotive_risk_scores rs
    JOIN locomotive_master lm ON rs.loco_id = lm.loco_id
    WHERE rs.risk_level = 'HIGH'
    ORDER BY rs.risk_score DESC
    LIMIT 10
''').df()
print('Top HIGH RISK locomotives:')
print(high_risk.to_string(index=False))
"
```

**🎉 You now have a working predictive maintenance system!**

---

## What You've Built in ~60 Minutes

```
✅ 150 locomotives × 365 days of sensor data simulated
✅ ETL pipeline with 180+ engineered features
✅ XGBoost failure predictor trained (target: ~0.87 AUC)
✅ Batch inference scoring all 150 locomotives
✅ MLflow experiment tracking running
✅ High-risk fleet identified with SHAP explanations
```

---

## Your Next Session: RAG + Agent (Day 2)

```powershell
# Ingest maintenance documents into ChromaDB
python scripts/ingest_rag.py --collection railguard_docs

# Test retrieval
python scripts/test_rag.py --query "traction motor overheating"

# Run the full agent (make sure Ollama model is pulled first!)
python scripts/agent_cli.py
```

Then try asking:
```
Which locomotives are at highest risk in the next 7 days?
Why is locomotive L-204 high risk?
What do the inspection reports say about bearing issues?
```

---

## If Anything Goes Wrong

See **RUNBOOK.md Section 12 — Troubleshooting**  
Most common issues:
- `venv not activated` → run `venv\Scripts\activate` first
- `DuckDB locked` → close other Python processes
- `Ollama not responding` → run `ollama serve` in a separate terminal
- `pip install fails on lightgbm` → install Visual C++ redistributable from Microsoft

---

*Good luck! This project will impress any a Class I freight railroad-style Sr/Staff AI Engineer panel.*
