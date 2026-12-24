"""Page 2 — Unit Economics (Filtered) & CFO Decision Simulator (Full Company Scope)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.simulator import get_scenario_presets, simulate_night_economics
from src.visualization import NAVY, RED, TEAL, format_inr, style_plotly


def render(dff: pd.DataFrame, delivered: pd.DataFrame, stores: pd.DataFrame, cm_col: str, rev_col: str, summary: dict, filter_label: str) -> None:
    st.caption(f"**Unit Economics Scope (Filtered):** {filter_label}")

    if dff.empty:
        st.warning("No orders match the current sidebar filters. Adjust filters or click **Reset Filters**.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            nr = float(dff[rev_col].mean())
            rc = -float(dff["rider_cost"].mean())
            pc = -float(dff["packaging_cost"].mean())
            sc = -float(dff["night_store_cost"].mean())
            fcm = nr + rc + pc + sc
            fig_wf = go.Figure(go.Waterfall(
                orientation="v",
                measure=["relative", "relative", "relative", "relative", "total"],
                x=["Net Revenue", "Rider Cost", "Packaging", "Night Store Fixed", "Full CM / Order"],
                y=[nr, rc, pc, sc, fcm],
                text=[f"₹{nr:.2f}", f"₹{rc:.2f}", f"₹{pc:.2f}", f"₹{sc:.2f}", f"₹{fcm:.2f}"],
                textposition="outside",
                increasing={"marker": {"color": TEAL}},
                decreasing={"marker": {"color": RED}},
                totals={"marker": {"color": NAVY if fcm >= 0 else RED}},
            ))
            st.plotly_chart(style_plotly(fig_wf, "Filtered Contribution Margin Bridge (₹ / Order)", height=360, y_title="₹ / Order"), width="stretch")

        with c2:
            hr = dff.groupby(["city", "hour"], as_index=False)[cm_col].mean()
            piv = hr.pivot(index="city", columns="hour", values=cm_col)
            fig_hm = px.imshow(
                piv, aspect="auto", color_continuous_scale="RdYlGn", zmin=-65, zmax=105,
                labels=dict(x="IST Hour", y="City", color="CM/Order (₹)"),
            )
            st.plotly_chart(style_plotly(fig_hm, "Hourly Profitability Heatmap (CM / Order, ₹)", height=360), width="stretch")

    st.subheader("City Night Break-Even & Store Utilization (Full Post-Launch W9–W16)")
    be_df = pd.read_csv("results/city_economics.csv")
    display_be = be_df[[
        "city", "night_stores", "orders", "orders_per_store_night", "breakeven_orders_per_sn",
        "gap_to_breakeven", "gmv", "net_revenue", "var_cm", "store_cost", "full_cm", "full_cm_refund_adj", "total_full_cm",
    ]].round(2)
    st.dataframe(display_be, width="stretch", hide_index=True)
    st.caption(
        "Official Net Revenue = 22% × (GMV − discount) + delivery fee. Fixed store cost reconciled: "
        f"{summary['economics_meta']['store_nights_total']} store-nights × ₹{summary['economics_meta']['cost_per_store_night_inr']:,.0f} "
        f"= {format_inr(summary['economics_meta']['total_night_store_cost_inr'])}. Zero-order store-nights: {summary['economics_meta']['zero_order_store_nights']}."
    )

    st.divider()
    st.subheader("Interactive CFO Decision Simulator")
    st.info(
        "**Simulator Scope: Company-Wide Night Owl (All 4 cities, W9–W16, 56 nights).** "
        "Fee recovery is computed order-by-order as `(new_fee − actual_delivery_fee)` so control users who already paid ₹25 "
        "contribute ₹0 extra when the fee is restored to ₹25. Outputs are conditional contribution projections (not accounting net profit)."
    )

    s1, s2, s3, s4 = st.columns(4)
    new_fee = s1.slider("Night Delivery Fee (₹)", 0, 35, 25, 1)
    demand_chg = s2.slider("Demand Change (%)", -40, 20, 0, 1)
    rider_chg = s3.slider("Rider Cost Change (%)", -20, 20, 0, 1)
    store_chg = s4.slider("Store Night Cost Change (%)", -20, 20, 0, 1)

    c_st = st.columns(4)
    s_ben = c_st[0].slider("Bengaluru Night Stores", 0, 4, 4)
    s_mum = c_st[1].slider("Mumbai Night Stores", 0, 4, 4)
    s_gur = c_st[2].slider("Gurugram Night Stores", 0, 4, 2)
    s_hyd = c_st[3].slider("Hyderabad Night Stores", 0, 4, 2)

    sim = simulate_night_economics(
        delivered, stores,
        new_fee=float(new_fee),
        store_counts={"Bengaluru": s_ben, "Mumbai": s_mum, "Gurugram": s_gur, "Hyderabad": s_hyd},
        demand_change_pct=float(demand_chg),
        rider_cost_change_pct=float(rider_chg),
        store_cost_change_pct=float(store_chg),
    )
    ss = sim["summary"]
    m = st.columns(5)
    m[0].metric("Current 8w CM", format_inr(ss["current_cm_total"]), border=True)
    m[1].metric("Simulated 8w CM", format_inr(ss["simulated_cm_total"]), border=True)
    m[2].metric("Contribution Swing", format_inr(ss["cm_improvement"]), border=True)
    cm_ord_str = format_inr(ss["simulated_cm_per_order"]) if ss["simulated_cm_per_order"] is not None else "N/A"
    m[3].metric("Simulated CM / Order", cm_ord_str, border=True)
    be_drop = ss["breakeven_max_demand_drop_pct"]
    m[4].metric("Max Demand Drop to BE", f"{be_drop:.1f}%" if be_drop is not None else "N/A", border=True)

    st.caption(
        f"Reconciliation at actual volume: Recovered fees = **{format_inr(ss['recovered_fees_at_actual_vol'])}** · "
        f"Store cost savings = **{format_inr(ss['store_cost_savings'])}** · Active stores = **{ss['total_active_stores']}**."
    )
    st.dataframe(sim["city_outcomes"].round(2), width="stretch", hide_index=True)

    st.subheader("Scenario Comparison & Lift-Reversal Sensitivities")
    presets = get_scenario_presets(delivered, stores)
    st.caption(
        "**Profitability is conditional:** order transfer between remaining and closed stores is the main risk. "
        "Sensitivity (a) reverses the free-delivery order lift; Sensitivity (b) also assumes 50% of Gurugram & Hyderabad orders from closed stores are lost."
    )
    c_p1, c_p2 = st.columns([1.2, 1])
    with c_p1:
        st.dataframe(presets, width="stretch", hide_index=True)
    with c_p2:
        fig_sc = px.bar(
            presets, x="scenario", y="cm_total", text_auto=".0f",
            color=presets["cm_total"].apply(lambda v: "Positive" if v >= 0 else "Negative"),
            color_discrete_map={"Positive": TEAL, "Negative": RED},
        )
        fig_sc.add_hline(y=0, line_dash="dash", line_color="#64748b")
        st.plotly_chart(style_plotly(fig_sc, "8-Week Contribution by Scenario (₹)", height=280, y_title="₹"), width="stretch")
