"""
Cost and quality dashboard.

Run with:  streamlit run dashboard/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import pandas as pd
import streamlit as st

from src.storage import get_all_requests, get_stats

st.set_page_config(page_title="LLM Cost Autopilot", layout="wide")
st.title("💸 LLM Cost Autopilot — Dashboard")

stats = get_stats()

if stats["total_requests"] == 0:
    st.info(
        "No requests logged yet. Run `python -m src.simulate_load --n 500` for a demo dataset, "
        "or send real traffic to `POST /v1/completions`."
    )
    st.stop()

# --- Headline savings number --------------------------------------------------
st.markdown("### The money shot")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total requests", f"{stats['total_requests']:,}")
c2.metric("Actual cost", f"${stats['total_cost_usd']:.2f}")
c3.metric("Cost if all on GPT-4o", f"${stats['total_baseline_cost_usd']:.2f}")
c4.metric("Cost savings", f"{stats['savings_pct']:.1f}%", delta=f"${stats['savings_usd']:.2f} saved")

st.divider()

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Routing distribution")
    dist = stats["routing_distribution"]
    if dist:
        st.bar_chart(pd.Series(dist))
    st.caption("Which model handled what share of requests.")

with col_b:
    st.subheader("Cost by model")
    cost_by_model = stats["cost_by_model"]
    if cost_by_model:
        st.bar_chart(pd.Series(cost_by_model))
    st.caption("Where the actual dollars went.")

st.divider()

col_c, col_d = st.columns(2)
with col_c:
    st.metric("Avg quality score (LLM-as-judge, 1-5)", f"{stats['avg_quality_score']:.2f}")
with col_d:
    st.metric("Escalation rate", f"{stats['escalation_rate_pct']:.1f}%")

st.divider()

# --- Trend over time -----------------------------------------------------------
st.subheader("Cost and quality over time")
rows = get_all_requests()
df = pd.DataFrame([dict(r) for r in rows])
if not df.empty:
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    df["date"] = df["timestamp"].dt.date

    daily = df.groupby("date").agg(
        actual_cost=("cost_usd", "sum"),
        baseline_cost=("baseline_cost_usd", "sum"),
        avg_quality=("quality_score", "mean"),
        escalations=("escalated", "sum"),
        requests=("request_id", "count"),
    )
    st.line_chart(daily[["actual_cost", "baseline_cost"]])
    st.caption("Actual daily spend vs. what it would have cost sending everything to GPT-4o.")

    st.subheader("Quality score distribution")
    st.bar_chart(df["quality_score"].value_counts().sort_index())

    st.subheader("Escalation rate over time")
    st.line_chart(daily["escalations"] / daily["requests"] * 100)

st.divider()
st.subheader("Recent requests")
display_cols = [
    "timestamp", "complexity_tier", "routed_model_id", "cost_usd",
    "baseline_cost_usd", "quality_score", "escalated", "latency_ms",
]
st.dataframe(df[display_cols].sort_values("timestamp", ascending=False).head(200), use_container_width=True)
