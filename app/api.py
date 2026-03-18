"""
app/api.py
RailGuard AI — FastAPI REST API

Usage:
    uvicorn app.api:app --reload --port 8000
    Then open: http://localhost:8000/docs
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config

cfg = load_config()
DB_PATH = cfg["etl"]["db_path"]

app = FastAPI(
    title="RailGuard AI API",
    description="Predictive maintenance API for freight locomotive fleet",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    response: str
    tools_used: list[str]
    confidence: str
    sources: int
    latency_ms: float


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "db": "connected" if Path(DB_PATH).exists() else "missing",
    }


@app.get("/fleet/risk-scores")
def get_all_risk_scores(threshold: float = 0.0, limit: int = 150):
    """Get risk scores for all locomotives."""
    try:
        con = duckdb.connect(DB_PATH, read_only=True)
        df = con.execute(f"""
            SELECT rs.loco_id, rs.risk_score, rs.risk_level, rs.top_features,
                   rs.scored_at, lm.model, lm.age_years, lm.home_yard
            FROM locomotive_risk_scores rs
            JOIN locomotive_master lm ON rs.loco_id = lm.loco_id
            WHERE rs.risk_score >= {threshold}
            ORDER BY rs.risk_score DESC
            LIMIT {limit}
        """).df()
        con.close()
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/fleet/at-risk")
def get_at_risk_fleet(threshold: float = 0.75):
    """Get locomotives above a risk threshold."""
    try:
        con = duckdb.connect(DB_PATH, read_only=True)
        df = con.execute("""
            SELECT loco_id, risk_score, risk_level, top_features, scored_at
            FROM locomotive_risk_scores
            WHERE risk_score >= ?
            ORDER BY risk_score DESC
        """, [threshold]).df()
        con.close()
        return {
            "threshold": threshold,
            "count": len(df),
            "locomotives": df.to_dict(orient="records"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/locomotive/{loco_id}/detail")
def get_locomotive_detail(loco_id: str):
    """Get full details for a single locomotive."""
    try:
        con = duckdb.connect(DB_PATH, read_only=True)

        # Master info
        master = con.execute(
            "SELECT * FROM locomotive_master WHERE loco_id = ?", [loco_id]
        ).df()
        if master.empty:
            raise HTTPException(status_code=404, detail=f"Locomotive {loco_id} not found")

        # Risk score
        risk = con.execute(
            "SELECT * FROM locomotive_risk_scores WHERE loco_id = ?", [loco_id]
        ).df()

        # Recent failures
        failures = con.execute("""
            SELECT failure_timestamp, component, severity, downtime_hours, repair_cost_usd
            FROM failure_events WHERE loco_id = ?
            ORDER BY failure_timestamp DESC LIMIT 5
        """, [loco_id]).df()

        con.close()

        return {
            "locomotive": master.to_dict(orient="records")[0],
            "risk": risk.to_dict(orient="records")[0] if not risk.empty else None,
            "recent_failures": failures.to_dict(orient="records"),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agent/query", response_model=QueryResponse)
def agent_query(request: QueryRequest):
    """Submit a natural language query to the RailGuard AI agent."""
    import time
    start = time.time()
    try:
        from src.agent.graph import build_agent
        agent = build_agent(
            db_path=cfg["etl"]["db_path"],
            chroma_dir=cfg["paths"]["chromadb_dir"],
            collection=cfg["agent"]["rag"]["collection_name"],
            llm_model=cfg["llm"]["primary_model"],
            system_prompt=cfg["agent"]["system_prompt"],
        )
        result = agent.invoke({
            "query": request.question, "intent": "unknown",
            "sql_results": "", "rag_results": "", "combined_evidence": "",
            "response": "", "citations": [], "tools_used": [], "confidence": "", "error": None,
        })
        elapsed_ms = (time.time() - start) * 1000
        return QueryResponse(
            question=request.question,
            response=result.get("response", ""),
            tools_used=result.get("tools_used", []),
            confidence=result.get("confidence", "UNKNOWN"),
            sources=len(result.get("citations", [])),
            latency_ms=round(elapsed_ms, 1),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")
