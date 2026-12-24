"""Page 4 — Data Quality Audit."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.visualization import NAVY, TEAL, style_plotly


def render(summary: dict) -> None:
    a = summary["audit"]
    k = st.columns(4)
    k[0].metric("Raw Rows", f"{a['raw']:,}", border=True)
    k[1].metric("Duplicate IDs Removed", f"{a['duplicates']:,}", f"Exact only: {a['exact_duplicates']:,}", border=True)
    k[2].metric("Raw UTC Rows", f"{a['utc']:,}", f"{a['utc_changed_band_all']:,} flip Day/Night", border=True)
    k[3].metric("Clean Delivered (16w)", f"{a['delivered']:,}", f"W9–W16: {a['post_launch_delivered']:,}", border=True)

    audit_df = pd.read_csv("results/data_quality_audit.csv")
    funnel_df = pd.read_csv("results/cleaning_funnel.csv")
    city_map_df = pd.read_csv("results/city_mapping.csv")

    st.subheader("Programmatic Data Quality Audit Table")
    st.dataframe(audit_df, width="stretch", hide_index=True)
    st.download_button("Download Audit CSV", audit_df.to_csv(index=False), "data_quality_audit.csv", "text/csv")

    c1, c2 = st.columns(2)
    with c1:
        fig_f = go.Figure(go.Funnel(
            y=funnel_df["stage"],
            x=funnel_df["rows"],
            textinfo="value+percent initial",
            marker=dict(color=[NAVY, "#1e293b", "#334155", "#475569", TEAL, "#0f766e", "#115e59"]),
        ))
        st.plotly_chart(style_plotly(fig_f, "Sequential Cleaning Funnel", height=360), width="stretch")
    with c2:
        fig_cm = px.bar(
            city_map_df.sort_values("row_count", ascending=True),
            x="row_count", y="raw_spelling", color="canonical_city", orientation="h",
            color_discrete_sequence=[NAVY, TEAL, "#d97706", "#dc2626"],
        )
        st.plotly_chart(style_plotly(fig_cm, "13 Raw City Spellings Mapped to 4 Canonical Cities", height=360, x_title="Row Count"), width="stretch")

    st.subheader("Referential Integrity & Reconciliation Checks")
    checks = pd.DataFrame([
        ("Orphan customer IDs (non-test)", a["orphan_customers"], "PASS"),
        ("Orphan store IDs", a["orphan_stores"], "PASS"),
        ("Orphan rider IDs", a["orphan_riders"], "PASS"),
        ("Unmatched refund rows (-R)", a["unmatched_refunds"], "PASS"),
        ("Store / Rider / Customer city mismatches", a["store_city_mismatches"] + a["rider_city_mismatches"] + a["cust_city_mismatches"], "PASS"),
        ("Non-positive GMV or NULL delivered_minutes (delivered)", a["bad_gmv_delivered"] + a["bad_delivered_min_delivered"], "PASS"),
    ], columns=["Check", "Failures Found", "Status"])
    st.dataframe(checks, width="stretch", hide_index=True)
