"""Page 7 — 4-Week Night Demand Forecasting (Fixed Historical Window + Residual Bootstrap)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.visualization import NAVY, TEAL, style_plotly


def render(summary: dict) -> None:
    st.info(
        "**Scope: All 4 cities, Night Owl (00:00–03:59 IST), W9–W16 historical training window.** "
        "Sidebar filters do not alter the time-series training window."
    )
    fc_daily = pd.read_csv("results/forecast.csv")
    fc_weekly = pd.read_csv("results/forecast_weekly.csv")
    hist_daily = pd.read_csv("results/daily_history.csv")
    val_df = pd.read_csv("results/model_validation.csv")
    fm = summary["forecast"]

    k = st.columns(4)
    k[0].metric("Selected Model", fm["best_model"], border=True)
    k[1].metric("28-Day Forecast (W17–W20)", f"{fm['total_28d_forecast']:,.0f}", border=True)
    k[2].metric("Avg Weekly Forecast", f"{fm['avg_weekly_forecast']:,.0f}", border=True)
    k[3].metric("Best Validation MAE", f"{val_df.iloc[0]['mae_orders_per_day']:.2f} / day", border=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_daily["order_date"], y=hist_daily["orders"], mode="lines", name="Actual Daily (W9–W16)", line=dict(color=NAVY, width=2)))
    fig.add_trace(go.Scatter(x=fc_daily["order_date"], y=fc_daily["orders"], mode="lines", name="Forecast Daily (W17–W20)", line=dict(color=TEAL, width=2.2, dash="dash")))
    fig.add_trace(go.Scatter(
        x=list(fc_daily["order_date"]) + list(fc_daily["order_date"])[::-1],
        y=list(fc_daily["ci_high"]) + list(fc_daily["ci_low"])[::-1],
        fill="toself", fillcolor="rgba(13,148,136,0.16)", line=dict(color="rgba(0,0,0,0)"),
        name="Illustrative Bootstrap Range",
    ))
    st.plotly_chart(style_plotly(fig, "Daily Night Order Demand: Historical & 4-Week Forecast", y_title="Orders / Day"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Rolling-Origin Validation (No Leakage)")
        st.dataframe(val_df.round(3), width="stretch", hide_index=True)
        st.caption(f"Origins: {fm['validation_origins']}")
    with c2:
        st.subheader("Weekly Forecast & Bootstrap Range")
        st.dataframe(fc_weekly[["week_label", "orders", "ci_low", "ci_high"]].round(1), width="stretch", hide_index=True)
        st.caption("Weekly ranges are computed directly from simulated weekly bootstrap totals (not summed daily bounds).")

    st.download_button("Download 28-Day Daily Forecast CSV", fc_daily.to_csv(index=False), "forecast.csv", "text/csv")
    st.warning(
        f"**Uncertainty Note:** {fm['uncertainty_method']} "
        "Note: the winning model changed to `moving_avg_7d` when validation expanded from 2 origins (14 days) to 4 origins (28 days). "
        "Forecast assumes unchanged pricing and active store coverage."
    )
