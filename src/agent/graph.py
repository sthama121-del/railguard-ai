"""
src/agent/graph.py
RailGuard AI — LangGraph Agentic Workflow

Implements a stateful agent that:
1. Classifies user query intent
2. Routes to SQL tool, RAG tool, or both
3. Combines structured + unstructured evidence
4. Generates a grounded, cited response via Ollama
"""

from __future__ import annotations

import re
from typing import Annotated, Literal, TypedDict

import chromadb
import duckdb
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from loguru import logger
from sentence_transformers import SentenceTransformer

# ── State Schema ───────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    intent: Literal["structured", "unstructured", "hybrid", "unknown"]
    sql_results: str
    rag_results: str
    combined_evidence: str
    response: str
    citations: list[str]
    tools_used: list[str]
    confidence: str
    error: str | None


# ── Tool Implementations ───────────────────────────────────────────────────

class SQLTool:
    """Query DuckDB for structured locomotive data."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def query_risk_scores(self, loco_id: str | None = None, top_n: int = 10) -> str:
        """Get current failure risk scores."""
        try:
            con = duckdb.connect(self.db_path, read_only=True)
            if loco_id:
                result = con.execute("""
                    SELECT loco_id, risk_score, risk_level, top_features,
                           scored_at, days_since_maintenance
                    FROM locomotive_risk_scores
                    WHERE loco_id = ?
                    ORDER BY scored_at DESC LIMIT 1
                """, [loco_id]).df()
            else:
                result = con.execute(f"""
                    SELECT rs.loco_id, rs.risk_score, rs.risk_level, rs.top_features,
                           lm.model, lm.age_years, lm.total_miles
                    FROM locomotive_risk_scores rs
                    JOIN locomotive_master lm ON rs.loco_id = lm.loco_id
                    ORDER BY rs.risk_score DESC
                    LIMIT {top_n}
                """).df()
            con.close()
            return result.to_string(index=False) if len(result) > 0 else "No risk scores found."
        except Exception as e:
            return f"SQL error in risk scores: {str(e)}"

    def query_sensor_anomalies(self, loco_id: str, days: int = 14) -> str:
        """Get recent sensor anomaly events for a locomotive."""
        try:
            con = duckdb.connect(self.db_path, read_only=True)
            result = con.execute("""
                SELECT DATE_TRUNC('day', timestamp) as date,
                       AVG(engine_temp_c) as avg_engine_temp,
                       MAX(engine_temp_c) as max_engine_temp,
                       MAX(vibration_g) as max_vibration,
                       MIN(brake_pressure_psi) as min_brake_pressure,
                       MAX(traction_motor_temp_c) as max_tm_temp,
                       SUM(anomaly_flag) as anomaly_hours
                FROM sensor_telemetry
                WHERE loco_id = ?
                  AND timestamp >= CURRENT_TIMESTAMP - INTERVAL (?) DAY
                GROUP BY 1
                ORDER BY 1 DESC
            """, [loco_id, days]).df()
            con.close()
            return result.to_string(index=False) if len(result) > 0 else f"No sensor data found for {loco_id}."
        except Exception as e:
            return f"SQL error in sensor anomalies: {str(e)}"

    def query_failure_history(self, loco_id: str) -> str:
        """Get failure history for a locomotive."""
        try:
            con = duckdb.connect(self.db_path, read_only=True)
            result = con.execute("""
                SELECT failure_id, failure_timestamp, component, severity,
                       downtime_hours, repair_cost_usd, failure_mode
                FROM failure_events
                WHERE loco_id = ?
                ORDER BY failure_timestamp DESC
                LIMIT 10
            """, [loco_id]).df()
            con.close()
            return result.to_string(index=False) if len(result) > 0 else f"No failure history for {loco_id}."
        except Exception as e:
            return f"SQL error in failure history: {str(e)}"

    def query_route_overheating(self) -> str:
        """Find routes associated with overheating events."""
        try:
            con = duckdb.connect(self.db_path, read_only=True)
            result = con.execute("""
                SELECT g.route,
                       COUNT(*) as overheating_events,
                       AVG(t.engine_temp_c) as avg_engine_temp,
                       COUNT(DISTINCT t.loco_id) as unique_locos
                FROM sensor_telemetry t
                JOIN gps_route_events g
                  ON t.loco_id = g.loco_id
                  AND t.timestamp BETWEEN g.departure_time::TIMESTAMP AND g.arrival_time::TIMESTAMP
                WHERE t.engine_temp_c > 100
                GROUP BY g.route
                ORDER BY overheating_events DESC
            """).df()
            con.close()
            return result.to_string(index=False) if len(result) > 0 else "No route overheating data found."
        except Exception as e:
            return f"SQL error in route analysis: {str(e)}"

    def general_query(self, sql: str) -> str:
        """Execute a general SQL query."""
        try:
            con = duckdb.connect(self.db_path, read_only=True)
            result = con.execute(sql).df()
            con.close()
            return result.head(20).to_string(index=False)
        except Exception as e:
            return f"SQL error: {str(e)}"


class RAGTool:
    """Retrieve relevant maintenance documents from ChromaDB."""

    def __init__(self, chroma_dir: str, collection_name: str, embed_model_name: str):
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.client.get_collection(collection_name)
        self.embed_model = SentenceTransformer(embed_model_name)

    def retrieve(
        self,
        query: str,
        loco_id: str | None = None,
        doc_types: list[str] | None = None,
        top_k: int = 5,
    ) -> tuple[str, list[str]]:
        """Retrieve relevant chunks and return formatted text + citations."""
        query_embedding = self.embed_model.encode(query).tolist()

        where_filter = {}
        if loco_id and doc_types:
            where_filter = {"$and": [{"loco_id": loco_id}, {"doc_type": {"$in": doc_types}}]}
        elif loco_id:
            where_filter = {"loco_id": loco_id}
        elif doc_types:
            where_filter = {"doc_type": {"$in": doc_types}}

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            kwargs["where"] = where_filter

        results = self.collection.query(**kwargs)

        formatted_chunks = []
        citations = []

        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            similarity = round(1 - dist, 3)
            if similarity < 0.50:
                continue

            citation = f"[{meta['doc_type'].upper()} {meta['doc_id']} | {meta['loco_id']} | {meta['date']} | sim={similarity}]"
            formatted_chunks.append(f"{citation}\n{doc}")
            citations.append(citation)

        if not formatted_chunks:
            return "No relevant maintenance documents found.", []

        return "\n\n---\n\n".join(formatted_chunks), citations


# ── LangGraph Nodes ────────────────────────────────────────────────────────

def build_agent(db_path: str, chroma_dir: str, collection: str, llm_model: str, system_prompt: str):
    """Build and compile the LangGraph agent."""

    sql_tool = SQLTool(db_path)
    rag_tool = RAGTool(chroma_dir, collection, "sentence-transformers/all-MiniLM-L6-v2")
    llm = ChatOllama(model=llm_model, temperature=0.1, base_url="http://localhost:11434")

    # ── Node: Classify Query Intent ────────────────────────────────────────

    def classify_intent(state: AgentState) -> AgentState:
        """Determine if query needs SQL, RAG, or both."""
        query = state["query"].lower()

        structured_signals = [
            "highest risk", "risk score", "at risk", "how many",
            "which locomotives", "failure rate", "worst", "top",
            "sensor", "temperature", "vibration", "pressure",
            "route", "overheating", "next 7 days", "statistics"
        ]
        unstructured_signals = [
            "maintenance history", "inspection", "technician",
            "work order", "operator note", "what did", "last time",
            "repair", "wrote", "found", "observed", "reported"
        ]

        has_structured = any(s in query for s in structured_signals)
        has_unstructured = any(s in query for s in unstructured_signals)

        if has_structured and has_unstructured:
            intent = "hybrid"
        elif has_structured:
            intent = "structured"
        elif has_unstructured:
            intent = "unstructured"
        else:
            intent = "hybrid"  # Default: try both

        logger.info(f"[classify_intent] Query intent: {intent}")
        return {**state, "intent": intent, "tools_used": []}

    # ── Node: SQL Query ────────────────────────────────────────────────────

    def run_sql_tool(state: AgentState) -> AgentState:
        """Execute appropriate SQL queries based on query content."""
        query = state["query"].lower()
        results_parts = []

        # Extract loco_id if mentioned
        loco_match = re.search(r'l-(\d+)', query, re.IGNORECASE)
        loco_id = f"L-{loco_match.group(1)}" if loco_match else None

        if "highest risk" in query or "at risk" in query or "next 7 days" in query:
            results_parts.append("=== TOP AT-RISK LOCOMOTIVES ===")
            results_parts.append(sql_tool.query_risk_scores(top_n=10))

        if loco_id:
            results_parts.append(f"=== RISK SCORE FOR {loco_id} ===")
            results_parts.append(sql_tool.query_risk_scores(loco_id=loco_id))
            results_parts.append(f"=== SENSOR ANOMALIES (14 days) — {loco_id} ===")
            results_parts.append(sql_tool.query_sensor_anomalies(loco_id, days=14))
            results_parts.append(f"=== FAILURE HISTORY — {loco_id} ===")
            results_parts.append(sql_tool.query_failure_history(loco_id))

        if "route" in query and "overheat" in query:
            results_parts.append("=== ROUTE OVERHEATING ANALYSIS ===")
            results_parts.append(sql_tool.query_route_overheating())

        sql_results = "\n\n".join(results_parts) if results_parts else "No structured data queried."
        tools_used = state.get("tools_used", []) + ["sql_tool"]

        logger.info(f"[run_sql_tool] Retrieved {len(sql_results)} chars of structured data")
        return {**state, "sql_results": sql_results, "tools_used": tools_used}

    # ── Node: RAG Retrieval ────────────────────────────────────────────────

    def run_rag_tool(state: AgentState) -> AgentState:
        """Retrieve relevant maintenance documents."""
        query = state["query"]

        loco_match = re.search(r'l-(\d+)', query, re.IGNORECASE)
        loco_id = f"L-{loco_match.group(1)}" if loco_match else None

        rag_text, citations = rag_tool.retrieve(
            query=query,
            loco_id=loco_id,
            top_k=5,
        )
        tools_used = state.get("tools_used", []) + ["rag_tool"]

        logger.info(f"[run_rag_tool] Retrieved {len(citations)} document chunks")
        return {**state, "rag_results": rag_text, "citations": citations, "tools_used": tools_used}

    # ── Node: Combine Evidence ─────────────────────────────────────────────

    def combine_evidence(state: AgentState) -> AgentState:
        """Merge structured and unstructured evidence."""
        parts = ["=== EVIDENCE SUMMARY ===\n"]

        if state.get("sql_results") and state["sql_results"] != "No structured data queried.":
            parts.append("── STRUCTURED DATA (Sensor Telemetry + ML Predictions) ──")
            parts.append(state["sql_results"])

        if state.get("rag_results") and "No relevant" not in state.get("rag_results", ""):
            parts.append("\n── UNSTRUCTURED EVIDENCE (Maintenance Docs) ──")
            parts.append(state["rag_results"])

        combined = "\n\n".join(parts)
        logger.info(f"[combine_evidence] Combined evidence: {len(combined)} chars")
        return {**state, "combined_evidence": combined}

    # ── Node: Generate Response ────────────────────────────────────────────

    def generate_response(state: AgentState) -> AgentState:
        """Call Ollama LLM to generate grounded final response."""
        evidence = state.get("combined_evidence", "No evidence available.")
        query = state["query"]

        prompt = f"""You are answering a maintenance planning question for a freight railroad.

USER QUESTION: {query}

RETRIEVED EVIDENCE:
{evidence[:4000]}  

Instructions:
- Answer ONLY based on the evidence above
- Cite specific document IDs, dates, and locomotive IDs
- Structure your answer clearly for a maintenance planner
- If evidence is insufficient, say so explicitly
- End with: "Confidence: [HIGH/MEDIUM/LOW] based on [N] evidence sources"
"""
        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt)
            ]
            response = llm.invoke(messages)
            response_text = response.content

            # Determine confidence
            n_sources = len(state.get("citations", []))
            has_sql = "locomotive_risk_scores" in state.get("sql_results", "").lower() or \
                      len(state.get("sql_results", "")) > 100
            if n_sources >= 3 and has_sql:
                confidence = "HIGH"
            elif n_sources >= 1 or has_sql:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"

        except Exception as e:
            response_text = f"Error generating response: {str(e)}. Check that Ollama is running: ollama serve"
            confidence = "LOW"

        logger.info(f"[generate_response] Response generated ({len(response_text)} chars)")
        return {**state, "response": response_text, "confidence": confidence}

    # ── Routing Logic ──────────────────────────────────────────────────────

    def route_by_intent(state: AgentState) -> Literal["run_sql", "run_rag", "run_both"]:
        intent = state.get("intent", "hybrid")
        if intent == "structured":
            return "run_sql"
        elif intent == "unstructured":
            return "run_rag"
        else:
            return "run_both"

    def after_sql(state: AgentState) -> Literal["run_rag", "combine"]:
        """After SQL, decide whether to also run RAG."""
        intent = state.get("intent", "hybrid")
        return "run_rag" if intent == "hybrid" else "combine"

    # ── Build Graph ────────────────────────────────────────────────────────

    workflow = StateGraph(AgentState)

    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("run_sql_tool", run_sql_tool)
    workflow.add_node("run_rag_tool", run_rag_tool)
    workflow.add_node("combine_evidence", combine_evidence)
    workflow.add_node("generate_response", generate_response)

    workflow.add_edge(START, "classify_intent")

    workflow.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "run_sql": "run_sql_tool",
            "run_rag": "run_rag_tool",
            "run_both": "run_sql_tool",
        }
    )

    workflow.add_conditional_edges(
        "run_sql_tool",
        after_sql,
        {
            "run_rag": "run_rag_tool",
            "combine": "combine_evidence",
        }
    )

    workflow.add_edge("run_rag_tool", "combine_evidence")
    workflow.add_edge("combine_evidence", "generate_response")
    workflow.add_edge("generate_response", END)

    return workflow.compile()
