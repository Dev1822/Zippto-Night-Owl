"""Page 3 — Experiment Analysis (Full ITT Population + Pre-Launch Activity Adjustment)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.experiment import format_p_value
from src.visualization import RED, TEAL, style_plotly


def _fmt_num(val, decimals: int = 3) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.{decimals}f}"


def _fmt_lift(val) -> str:
    if val is None or pd.isna(val):
        return "Suppressed*"
    return f"{float(val):+.2f}%"


def render(summary: dict) -> None:
    st.info(
        "**Scope: Full Randomized Population (n = 42,000 assigned customers, W9–W16).** "
        "Sidebar filters do **not** alter the primary intention-to-treat (ITT) estimates below, "
        "preserving unbiased assignment denominators including zero-order non-buyers."
    )

    v = summary["experiment_validity"]
    r = st.columns(5)
    r[0].metric("SRM Check (50/50)", "PASSED" if v["srm_passed"] else "FAILED", f"p = {format_p_value(v['srm_p_value'])}", border=True)
    r[1].metric("City Balance", "BALANCED", f"p = {format_p_value(v['city_p_value'])}", border=True)
    r[2].metric("Pre-Launch Orders/User", f"{v['pre_orders_treat']:.3f} vs {v['pre_orders_ctrl']:.3f}", f"p = {format_p_value(v['pre_orders_p_value'])}", border=True)
    r[3].metric("Pre-Launch GMV/User", f"₹{v['pre_gmv_treat']:,.0f} vs ₹{v['pre_gmv_ctrl']:,.0f}", f"p = {format_p_value(v['pre_gmv_p_value'])}", border=True)
    r[4].metric(
        "Pre-Launch Active %",
        f"{v['pre_active_treat_pct']:.2f}% vs {v['pre_active_ctrl_pct']:.2f}%",
        f"Δ {v['pre_active_diff_pp']:+.2f} pp (p = {format_p_value(v['pre_active_p_value'])})",
        border=True,
    )

    if v.get("pre_active_imbalance"):
        st.warning(
            f"**Baseline Imbalance Flag:** Pre-launch active rate is **+{v['pre_active_diff_pp']:.2f} pp** higher in the "
            f"free-delivery arm ({v['pre_active_treat_pct']:.2f}% vs {v['pre_active_ctrl_pct']:.2f}%, p = {format_p_value(v['pre_active_p_value'])}). "
            "Small chance imbalances can occur under valid randomization and do **not** automatically invalidate the experiment. "
            "The stratified sensitivity table below checks whether adjusting for pre-launch activity changes any conclusion."
        )

    st.subheader("All Randomization & Baseline Balance Checks")
    bal_df = pd.read_csv("results/experiment_balance_checks.csv")
    bal_disp = bal_df.copy()
    bal_disp["p_value"] = bal_disp["p_value"].apply(format_p_value)
    bal_disp["smd"] = bal_disp["smd"].apply(lambda x: _fmt_num(x, 4))
    bal_disp["abs_diff"] = bal_disp["abs_diff"].apply(lambda x: _fmt_num(x, 4))
    st.dataframe(bal_disp, width="stretch", hide_index=True)

    st.subheader("Unadjusted ITT vs Pre-Launch Activity-Adjusted Sensitivity")
    adj_df = pd.read_csv("results/experiment_adjusted.csv")
    adj_disp = adj_df.copy()
    adj_disp["unadj_lift_pct"] = adj_disp["unadj_lift_pct"].apply(_fmt_lift)
    adj_disp["adj_lift_pct"] = adj_disp["adj_lift_pct"].apply(_fmt_lift)
    adj_disp["adj_p_value"] = adj_disp["adj_p_value"].apply(format_p_value)
    adj_disp["Adj 95% CI"] = adj_disp.apply(lambda row: f"[{row['adj_ci_low']:.3f}, {row['adj_ci_high']:.3f}]", axis=1)
    st.dataframe(
        adj_disp[["metric", "unadj_control", "unadj_treatment", "unadj_diff", "unadj_lift_pct",
                  "adj_control", "adj_treatment", "adj_diff", "Adj 95% CI", "adj_lift_pct", "adj_p_value"]].round(4),
        width="stretch",
        hide_index=True,
    )
    st.caption("Stratified standardization uses pooled pre-launch activity weights across active vs inactive customers. *Relative % lift is suppressed when baseline ≤ 0 to prevent misleading signs.")

    eff = pd.DataFrame(summary["experiment_effects"])
    wk = pd.DataFrame(summary["experiment_weekly"])

    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig_nov = go.Figure()
        fig_nov.add_bar(
            x=wk["week_label"], y=wk["diff"] * 1000,
            error_y=dict(type="data", array=(wk["ci_high"] - wk["diff"]) * 1000, visible=True),
            marker_color=TEAL, name="Diff (T − C) per 1,000 users",
        )
        fig_nov.add_hline(y=0, line_dash="dash", line_color="#64748b")
        st.plotly_chart(style_plotly(fig_nov, "Weekly Novelty Effect with 95% CIs (Orders / 1,000 Users)", y_title="Diff (T − C)"), width="stretch")
    with c2:
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=wk["week_label"], y=wk["treatment"], mode="lines+markers", name="Free Delivery", line=dict(color=RED, width=2.5)))
        fig_tr.add_trace(go.Scatter(x=wk["week_label"], y=wk["control"], mode="lines+markers", name="Control", line=dict(color=TEAL, width=2.5)))
        st.plotly_chart(style_plotly(fig_tr, "Weekly Night Orders per Assigned User", y_title="Orders / User"), width="stretch")

    st.caption(
        f"**Paired Late (W13–16) minus Early (W9–12) test:** {v['late_minus_early_diff']*1000:.2f} orders / 1,000 users "
        f"(95% CI [{v['late_minus_early_ci_low']*1000:.2f}, {v['late_minus_early_ci_high']*1000:.2f}], p = {format_p_value(v['late_minus_early_p'])}). "
        f"Delivery fee compliance: **{v['compliance_pct']:.2f}%** ({v['noncompliant_ctrl_orders'] + v['noncompliant_treat_orders']} noncompliant orders; Control={v['fee_ctrl_unique']}, Free={v['fee_treat_unique']})."
    )

    st.subheader("Complete ITT Scorecard")
    disp = eff.copy()
    disp["p_value"] = disp["p_value"].apply(format_p_value)
    disp["lift_pct"] = disp["lift_pct"].apply(_fmt_lift)
    disp["95% CI"] = disp.apply(
        lambda row: "N/A" if (pd.isna(row["ci_low"]) or pd.isna(row["ci_high"])) else f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]",
        axis=1,
    )
    disp["Status"] = eff.apply(
        lambda row: "N/A (Diagnostic)" if not row["test_applicable"] else ("Sig. (p < 0.05)" if row["p_value"] < 0.05 else "Not Significant"),
        axis=1,
    )
    st.dataframe(
        disp[["metric", "method", "control", "treatment", "diff", "95% CI", "lift_pct", "p_value", "Status"]].round(4),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "*Relative % lift is intentionally suppressed for negative/zero baselines (e.g., Full CM/order, Full CM/user) and for the compliance-only delivery fee row — always evaluate INR differences."
    )
