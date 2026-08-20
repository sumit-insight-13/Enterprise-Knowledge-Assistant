"""
Streamlit usage dashboard.
"""

import pandas as pd
import streamlit as st

from monitoring.database import fetch_all, get_summary


def render_dashboard():
    st.markdown("## 📊 Usage & Cost Monitoring")

    summary = get_summary()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Requests", f"{summary['total_requests']}")
    col2.metric("Total Tokens", f"{int(summary['total_tokens']):,}")
    col3.metric("Total Cost (USD)", f"${summary['total_cost']:.4f}")
    col4.metric("Avg Latency", f"{summary['avg_latency_ms']:.0f} ms")

    rows = fetch_all(limit=200)

    if not rows:
        st.info("No usage logged yet. Ask a few questions first.")
        return

    df = pd.DataFrame(rows)

    st.markdown("### 📋 Request Logs")
    display_cols = [
        "timestamp", "model", "intent",
        "input_tokens", "output_tokens", "total_tokens",
        "total_cost", "latency_ms", "retrieval_score",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    st.markdown("### 📈 Trends")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.caption("Tokens per request")
        st.bar_chart(df.set_index("request_id")["total_tokens"])

    with chart_col2:
        st.caption("Latency per request (ms)")
        st.line_chart(df.set_index("request_id")["latency_ms"])


if __name__ == "__main__":
    st.set_page_config(page_title="Usage Dashboard", page_icon="📊", layout="wide")
    render_dashboard()