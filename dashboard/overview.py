"""Page 1 — Executive Overview."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.visualization import COLOR_MAP, NAVY, TEAL, format_inr, style_plotly


def render(dff: pd.DataFrame, cm_col: str, summary: dict) -> None:
    st.markdown(
        """
        <div class="exec-banner">
            <div style="font-size:1.15rem;font-weight:700;color:#ffffff;">Executive Recommendation</div>
            <div style="font-size:0.9rem;color:#ffffff;margin-top:4px;">
                <b>Company-wide baseline (W9–W16).</b> Dashboard filters update the KPIs below. The figures in this recommendation stay fixed.
            </div>
            <div style="font-size:0.9rem;color:#cbd5e1;margin-top:4px;">
                <b>Keep Night Owl, end the blanket free-delivery waiver immediately, and consolidate Hyderabad &amp; Gurugram from 4 → 2 night stores.</b>
                Current loss is <b>−₹6.32 L</b> (−₹21.52/order), driven by under-utilized stores and the ₹25 fee waiver — not broken variable economics.
                Restoring the ₹25 fee (no double-counting of control users) and right-sizing to 12 stores swings 8-week contribution to <b>+₹2.78 L</b> at constant volume.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    n_ord = len(dff)
    gmv = float(dff["gmv"].sum())
    net_gmv = float(dff["net_gmv"].sum())
    aov = float(dff["gmv"].mean())
    cm_ord = float(dff[cm_col].mean())
    cm_tot = float(dff[cm_col].sum())
    cust_freq = dff.groupby("customer_id").size()
    repeat_pct = float(100.0 * (cust_freq >= 2).mean())
    on_time_pct = float(100.0 * dff["on_time"].mean())
    night_share = float(100.0 * dff["is_night"].mean())

    # 6 Mandatory KPIs
    r1 = st.columns(6)
    r1[0].metric("Total Orders", f"{n_ord:,}", border=True)
    r1[1].metric("Gross GMV", format_inr(gmv, compact=True), border=True)
    r1[2].metric("AOV (GMV)", format_inr(aov), border=True)
    r1[3].metric("CM / Order", format_inr(cm_ord), border=True)
    r1[4].metric("Repeat Rate (2+)", f"{repeat_pct:.2f}%", border=True)
    r1[5].metric("On-Time %", f"{on_time_pct:.2f}%", border=True)
    st.caption("**Repeat Rate definition:** distinct customers with 2+ delivered orders ÷ distinct customers with 1+ delivered order within the currently filtered slice.")

    # Secondary context strip
    r2 = st.columns(4)
    r2[0].metric("Net GMV (after refunds)", format_inr(net_gmv, compact=True))
    r2[1].metric("Total Contribution", format_inr(cm_tot, compact=True))
    r2[2].metric("Unique Customers", f"{len(cust_freq):,}")
    r2[3].metric("Night Order Share", f"{night_share:.2f}%")

    c1, c2 = st.columns(2)
    with c1:
        wk = dff.groupby(["week_num", "period"], as_index=False).agg(
            orders=("order_id", "count"), cm_per_order=(cm_col, "mean")
        )
        fig_w = px.line(wk, x="week_num", y="orders", color="period", markers=True, color_discrete_map=COLOR_MAP)
        st.plotly_chart(style_plotly(fig_w, "Weekly Delivered Orders (Night vs Day)", x_title="Week #", y_title="Orders"), width="stretch")
    with c2:
        fig_cm = px.line(wk, x="week_num", y="cm_per_order", color="period", markers=True, color_discrete_map=COLOR_MAP)
        fig_cm.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
        st.plotly_chart(style_plotly(fig_cm, "Weekly Contribution Margin / Order (₹)", x_title="Week #", y_title="CM / Order (₹)"), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        wk_kpi_rows = []
        for (wn, per), g in dff.groupby(["week_num", "period"], observed=True):
            fc = g.groupby("customer_id").size()
            wk_kpi_rows.append({
                "week_num": wn, "period": per,
                "aov": float(g["gmv"].mean()),
                "on_time_pct": float(100.0 * g["on_time"].mean()),
                "repeat_pct": float(100.0 * (fc >= 2).mean()),
            })
        wk_kpi = pd.DataFrame(wk_kpi_rows)
        fig_aov = px.line(wk_kpi, x="week_num", y="aov", color="period", markers=True, color_discrete_map=COLOR_MAP)
        st.plotly_chart(style_plotly(fig_aov, "Weekly AOV (₹, Filtered)", x_title="Week #", y_title="AOV (₹)"), width="stretch")
    with c4:
        fig_ot = px.line(wk_kpi, x="week_num", y="on_time_pct", color="period", markers=True, color_discrete_map=COLOR_MAP)
        st.plotly_chart(style_plotly(fig_ot, "Weekly On-Time Delivery % (Filtered)", x_title="Week #", y_title="On-Time %"), width="stretch")

    c5, c6 = st.columns(2)
    with c5:
        fig_rep = px.line(wk_kpi, x="week_num", y="repeat_pct", color="period", markers=True, color_discrete_map=COLOR_MAP)
        st.plotly_chart(style_plotly(fig_rep, "Weekly Customer Repeat Rate % (2+ Orders in Week)", x_title="Week #", y_title="Repeat %"), width="stretch")
    with c6:
        cp = dff.groupby(["city", "period"], as_index=False).agg(
            orders=("order_id", "count"), cm_per_order=(cm_col, "mean")
        )
        fig_c = px.bar(cp, x="city", y="cm_per_order", color="period", barmode="group", text_auto=".1f", color_discrete_map=COLOR_MAP)
        fig_c.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
        st.plotly_chart(style_plotly(fig_c, "Contribution Margin / Order by City", y_title="CM / Order (₹)"), width="stretch")

    # Drill-down table: City -> Store -> Hour Band -> Hour
    st.subheader("Drill-Down Performance Table")
    level = st.radio("Granularity", ["City", "City → Store", "Hour Band", "Individual Hour"], horizontal=True)
    grp_cols = {
        "City": ["city"],
        "City → Store": ["city", "store_id"],
        "Hour Band": ["hour_band"],
        "Individual Hour": ["hour"],
    }[level]
    tbl = dff.groupby(grp_cols, as_index=False).agg(
        orders=("order_id", "count"),
        gross_gmv=("gmv", "sum"),
        net_gmv=("net_gmv", "sum"),
        aov=("gmv", "mean"),
        on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
        var_cm=("var_cm", "mean"),
        store_cost=("night_store_cost", "mean"),
        full_cm=(cm_col, "mean"),
        total_cm=(cm_col, "sum"),
    ).sort_values("total_cm", ascending=False)
    st.dataframe(tbl.round(2), width="stretch", hide_index=True)
    st.download_button("Export drill-down CSV", tbl.to_csv(index=False), "zippto_drilldown.csv", "text/csv")
