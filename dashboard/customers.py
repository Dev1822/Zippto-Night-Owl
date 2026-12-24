"""Page 5 — Customer Behaviour & Daytime Halo Analysis."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.visualization import NAVY, TEAL, style_plotly


def render(summary: dict) -> None:
    freq_df = pd.read_csv("results/customer_freq_dist.csv")
    cohorts_df = pd.read_csv("results/customer_cohorts.csv")
    ret_df = pd.read_csv("results/w9_retention.csv")
    did = summary["customer_did"]

    r = st.columns(4)
    r[0].metric("Night Repeat Rate (2+)", f"{summary['night_repeat_rate_pct']:.2f}%", border=True)
    r[1].metric("Observational DiD (Orders)", f"{did['orders_did']:+.3f}", "Night buyers − Day-only", border=True)
    r[2].metric("Observational DiD (GMV)", f"₹{did['gmv_did']:+.1f}", "Post − Pre delta", border=True)
    r[3].metric("Observational DiD (Var CM)", f"₹{did['cm_did']:+.1f}", "Post − Pre delta", border=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_fd = px.bar(freq_df, x="order_bucket", y="customers", text_auto=True, color_discrete_sequence=[TEAL])
        st.plotly_chart(style_plotly(fig_fd, "Night Order Frequency Distribution (W9–W16)", y_title="Customers"), width="stretch")
    with c2:
        fig_ret = px.line(ret_df, x="week_label", y="retention_pct", markers=True, color_discrete_sequence=[NAVY])
        st.plotly_chart(style_plotly(fig_ret, "Week 9 Night Buyer Cohort Retention (%)", y_title="% Returning"), width="stretch")

    st.subheader("Pre-Launch vs Post-Launch Daytime Activity by Cohort")
    st.dataframe(cohorts_df.round(3), width="stretch", hide_index=True)

    fig_co = go.Figure()
    fig_co.add_bar(x=cohorts_df["cohort"], y=cohorts_df["pre_orders_per_user"], name="Pre-Launch (W1–W8)", marker_color="#94a3b8")
    fig_co.add_bar(x=cohorts_df["cohort"], y=cohorts_df["post_orders_per_user"], name="Post-Launch (W9–W16)", marker_color=TEAL)
    fig_co.update_layout(barmode="group")
    st.plotly_chart(style_plotly(fig_co, "Daytime Orders per Customer: Before vs After Launch", y_title="Day Orders / Customer"), width="stretch")

    st.warning(
        "**Self-Selection Warning:** Cohort membership (`Night Buyers`) is observational, not randomized. "
        "It cannot prove that ordering at night causes daytime habit formation. "
        "In the **randomized** fee experiment (ITT), daytime orders/user differed by only +0.033 (+0.95%, p = 0.275)."
    )
