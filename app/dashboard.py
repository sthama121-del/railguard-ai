"""
app/dashboard.py
RailGuard AI — Streamlit Fleet Risk Dashboard

Usage:
    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config

cfg = load_config()
DB_PATH = cfg["etl"]["db_path"]

st.set_page_config(
    page_title="RailGuard AI",
    page_icon="🚂",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .risk-high { color: #ff4444; font-weight: bold; }
    .risk-medium { color: #ffaa00; font-weight: bold; }
    .risk-low { color: #44ff88; font-weight: bold; }
    .metric-card { background: #1e1e2e; border-radius: 8px; padding: 16px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=60)
def load_risk_scores():
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("""
        SELECT rs.*, lm.model, lm.age_years, lm.total_miles, lm.home_yard
        FROM locomotive_risk_scores rs
        JOIN locomotive_master lm ON rs.loco_id = lm.loco_id
        ORDER BY rs.risk_score DESC
    """).df()
    con.close()
    return df


@st.cache_data(ttl=60)
def load_sensor_history(loco_id: str, days: int = 14):
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("""
        SELECT DATE_TRUNC('day', timestamp) as date,
               AVG(engine_temp_c) as engine_temp,
               MAX(engine_temp_c) as max_engine_temp,
               AVG(vibration_g) as vibration,
               AVG(brake_pressure_psi) as brake_pressure,
               AVG(traction_motor_temp_c) as tm_temp,
               SUM(anomaly_flag) as anomaly_count
        FROM sensor_telemetry
        WHERE loco_id = ?
          AND timestamp >= CURRENT_TIMESTAMP - INTERVAL (?) DAY
        GROUP BY 1
        ORDER BY 1
    """, [loco_id, days]).df()
    con.close()
    return df


@st.cache_data(ttl=60)
def load_maintenance_history(loco_id: str):
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("""
        SELECT date, maintenance_type, technician_id, components_inspected,
               parts_replaced, notes
        FROM maintenance_logs
        WHERE loco_id = ?
        ORDER BY date DESC
        LIMIT 15
    """, [loco_id]).df()
    con.close()
    return df


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://via.placeholder.com/200x60/1e1e2e/00d4ff?text=RailGuard+AI", width=200)
    st.markdown("---")
    tab_choice = st.radio(
        "Navigation",
        ["🗺️ Fleet Overview", "🔍 Locomotive Detail", "🤖 Ask RailGuard AI"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("RailGuard AI v1.0 | Offline | LangGraph + Ollama")


# ── Fleet Overview Tab ─────────────────────────────────────────────────────
if "Fleet Overview" in tab_choice:
    st.title("🚂 RailGuard AI — Fleet Risk Dashboard")
    st.caption("Predictive failure risk for next 7 days | Powered by XGBoost + Sensor Telemetry")

    try:
        risk_df = load_risk_scores()

        # KPI row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Locomotives", len(risk_df))
        col2.metric("High Risk (>0.75)", len(risk_df[risk_df.risk_level == "HIGH"]),
                    delta=f"{len(risk_df[risk_df.risk_level == 'HIGH'])/len(risk_df)*100:.0f}% of fleet",
                    delta_color="inverse")
        col3.metric("Medium Risk", len(risk_df[risk_df.risk_level == "MEDIUM"]))
        col4.metric("Avg Risk Score", f"{risk_df.risk_score.mean():.3f}")

        st.markdown("---")

        col_a, col_b = st.columns([2, 1])

        with col_a:
            st.subheader("Top 20 At-Risk Locomotives")
            top20 = risk_df.head(20)[["loco_id", "risk_score", "risk_level", "model", "age_years", "top_features"]]
            st.dataframe(
                top20.style.background_gradient(subset=["risk_score"], cmap="RdYlGn_r"),
                use_container_width=True,
                height=420,
            )

        with col_b:
            st.subheader("Risk Distribution")
            dist = risk_df["risk_level"].value_counts()
            fig_pie = px.pie(
                values=dist.values,
                names=dist.index,
                color=dist.index,
                color_discrete_map={"HIGH": "#ff4444", "MEDIUM": "#ffaa00", "LOW": "#44ff88"},
                hole=0.4,
            )
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font_color="white", height=300)
            st.plotly_chart(fig_pie, use_container_width=True)

            st.subheader("Risk by Model")
            by_model = risk_df.groupby("model")["risk_score"].mean().reset_index()
            fig_bar = px.bar(by_model, x="model", y="risk_score",
                             color="risk_score", color_continuous_scale="RdYlGn_r")
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font_color="white", height=280)
            st.plotly_chart(fig_bar, use_container_width=True)

    except Exception as e:
        st.error(f"Could not load risk data: {e}")
        st.info("Run the full pipeline first: `python scripts/run_pipeline.py --full`")


# ── Locomotive Detail Tab ──────────────────────────────────────────────────
elif "Locomotive Detail" in tab_choice:
    st.title("🔍 Locomotive Detail View")

    try:
        risk_df = load_risk_scores()
        loco_ids = risk_df["loco_id"].tolist()
        selected_loco = st.selectbox("Select Locomotive", loco_ids)

        if selected_loco:
            loco_row = risk_df[risk_df.loco_id == selected_loco].iloc[0]

            # Header
            risk_color = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Risk Score", f"{loco_row.risk_score:.3f}")
            col2.metric("Risk Level", f"{risk_color.get(loco_row.risk_level, '')} {loco_row.risk_level}")
            col3.metric("Model", loco_row["model"])
            col4.metric("Age", f"{loco_row.age_years} years")

            st.markdown(f"**Top Risk Drivers:** `{loco_row.top_features}`")
            st.markdown("---")

            # Sensor history
            st.subheader("Sensor History (Last 14 Days)")
            sensor_df = load_sensor_history(selected_loco)

            if len(sensor_df) > 0:
                tab1, tab2, tab3 = st.tabs(["Engine Temp", "Vibration", "Brake Pressure"])
                with tab1:
                    fig = px.line(sensor_df, x="date", y=["engine_temp", "max_engine_temp"],
                                  title="Engine Temperature (°C)")
                    fig.add_hline(y=100, line_dash="dash", line_color="red", annotation_text="Alert Threshold")
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                    st.plotly_chart(fig, use_container_width=True)
                with tab2:
                    fig = px.line(sensor_df, x="date", y="vibration", title="Vibration (g)")
                    fig.add_hline(y=2.0, line_dash="dash", line_color="orange", annotation_text="Watch Threshold")
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                    st.plotly_chart(fig, use_container_width=True)
                with tab3:
                    fig = px.line(sensor_df, x="date", y="brake_pressure", title="Brake Pressure (PSI)")
                    fig.add_hline(y=90, line_dash="dash", line_color="red", annotation_text="Min Threshold")
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                    st.plotly_chart(fig, use_container_width=True)

            # Maintenance history
            st.subheader("Recent Maintenance History")
            maint_df = load_maintenance_history(selected_loco)
            if len(maint_df) > 0:
                st.dataframe(maint_df, use_container_width=True)
            else:
                st.info("No maintenance records found.")

    except Exception as e:
        st.error(f"Error loading locomotive detail: {e}")


# ── Ask RailGuard AI Tab ───────────────────────────────────────────────────
elif "Ask RailGuard AI" in tab_choice:
    st.title("🤖 Ask RailGuard AI")
    st.caption("Natural language Q&A powered by LangGraph + Ollama (local LLM)")

    st.info("💡 Make sure Ollama is running: `ollama serve`")

    example_queries = [
        "Which locomotives are at highest risk in the next 7 days?",
        "Why is locomotive L-204 considered high risk?",
        "Which routes are associated with repeated overheating events?",
        "Summarize maintenance evidence for traction motor issues.",
    ]

    with st.expander("Example questions"):
        for q in example_queries:
            if st.button(q, key=q):
                st.session_state["query_input"] = q

    query = st.text_input(
        "Your question:",
        value=st.session_state.get("query_input", ""),
        placeholder="Which locomotives need immediate maintenance attention?",
    )

    if st.button("Ask RailGuard AI", type="primary") and query:
        with st.spinner("Thinking... (8–20 seconds on CPU)"):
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
                    "query": query, "intent": "unknown",
                    "sql_results": "", "rag_results": "",
                    "combined_evidence": "", "response": "",
                    "citations": [], "tools_used": [], "confidence": "", "error": None,
                })

                st.markdown("### Response")
                st.markdown(result["response"])
                st.caption(f"Tools used: {', '.join(result.get('tools_used', []))} | "
                           f"Intent: {result.get('intent')} | "
                           f"Sources: {len(result.get('citations', []))} documents")

            except Exception as e:
                st.error(f"Agent error: {e}")
                st.info("Is Ollama running? Run: `ollama serve` in a terminal.")
