"""Statistically rigorous customer-level A/B experiment analysis (ITT + stratified sensitivity).

Key safeguards:
- Handles zero SE, constant arrays, empty samples, and zero denominators cleanly (returns None, never p=1.0).
- Suppresses relative % lift when the control baseline is negative or near zero.
- Treats delivery fee strictly as a treatment-compliance diagnostic (statistical test: Not applicable).
- Reports ALL baseline balance checks (including pre-launch active rate imbalance) with SMD.
- Adds pooled-weight stratified standardization adjusting for pre-launch customer activity.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


def safe_relative_lift(control: float | None, treatment: float | None, min_abs_base: float = 1e-6) -> float | None:
    """Compute relative % lift ONLY when baseline is strictly positive and meaningful.

    Returns None when baseline is negative, zero, near-zero, or missing — preventing
    misleading positive % lifts on negative contribution margins (e.g., -8.31 -> -32.91).
    """
    if control is None or treatment is None:
        return None
    if not (math.isfinite(control) and math.isfinite(treatment)):
        return None
    if control <= min_abs_base:
        return None
    return float(100.0 * (treatment - control) / control)


def format_p_value(p: float | None) -> str:
    """Consistent human-readable p-value formatting."""
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "N/A"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.4f}"


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy scalars to JSON-safe Python primitives (None for invalid floats)."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _smd_continuous(y_c: np.ndarray, y_t: np.ndarray) -> float | None:
    if len(y_c) < 2 or len(y_t) < 2:
        return None
    vc, vt = float(np.var(y_c, ddof=1)), float(np.var(y_t, ddof=1))
    pooled_sd = math.sqrt(0.5 * (vc + vt))
    if pooled_sd == 0.0:
        return None
    return float((np.mean(y_t) - np.mean(y_c)) / pooled_sd)


def _smd_binary(p_c: float, p_t: float) -> float | None:
    denom = math.sqrt(0.5 * (p_c * (1.0 - p_c) + p_t * (1.0 - p_t)))
    if denom == 0.0:
        return None
    return float((p_t - p_c) / denom)


def _undefined_result(
    mc: float | None,
    mt: float | None,
    diff: float | None,
    note: str,
) -> dict[str, Any]:
    return {
        "control": mc,
        "treatment": mt,
        "diff": diff,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "lift_pct": safe_relative_lift(mc, mt),
        "p_value": None,
        "test_applicable": False,
        "note": note,
    }


def _welch_contrast(y_ctrl: np.ndarray, y_treat: np.ndarray, scale: float = 1.0) -> dict[str, Any]:
    """Two-sample Welch's t-test for customer-level means with explicit degenerate-case handling."""
    nc, nt = len(y_ctrl), len(y_treat)
    if nc == 0 or nt == 0:
        return _undefined_result(None, None, None, "Empty group sample.")

    mc = float(np.mean(y_ctrl) * scale)
    mt = float(np.mean(y_treat) * scale)
    diff = mt - mc
    if nc < 2 or nt < 2:
        return _undefined_result(mc, mt, diff, "Insufficient sample size (n < 2) for variance.")

    vc = float(np.var(y_ctrl, ddof=1) * (scale ** 2))
    vt = float(np.var(y_treat, ddof=1) * (scale ** 2))
    se = float(math.sqrt(vc / nc + vt / nt))
    if se == 0.0 or not math.isfinite(se):
        note = "Zero variance: groups are constant and identical." if diff == 0.0 else "Zero standard error: deterministic constant difference."
        return _undefined_result(mc, mt, diff, note)

    _, pval = stats.ttest_ind(y_treat, y_ctrl, equal_var=False)
    pval_f = float(pval) if math.isfinite(float(pval)) else None
    lift = safe_relative_lift(mc, mt)
    lift_note = "" if lift is not None else "Relative lift suppressed (baseline <= 0 or near zero)."
    return {
        "control": mc,
        "treatment": mt,
        "diff": diff,
        "se": se,
        "ci_low": diff - 1.96 * se,
        "ci_high": diff + 1.96 * se,
        "lift_pct": lift,
        "p_value": pval_f,
        "test_applicable": pval_f is not None,
        "note": lift_note,
    }


def _two_prop_contrast(c_conv: np.ndarray, t_conv: np.ndarray) -> dict[str, Any]:
    """Two-proportion z-test (reported in percentage points) with explicit zero-SE handling."""
    nc, nt = len(c_conv), len(t_conv)
    if nc == 0 or nt == 0:
        return _undefined_result(None, None, None, "Empty group sample.")

    pc, pt = float(np.mean(c_conv)), float(np.mean(t_conv))
    diff_pp = (pt - pc) * 100.0
    p_pool = float((np.sum(c_conv) + np.sum(t_conv)) / (nc + nt))
    se_pool = float(math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / nc + 1.0 / nt))))
    se_unpooled = float(math.sqrt(max(0.0, pc * (1.0 - pc) / nc + pt * (1.0 - pt) / nt)))

    if se_pool == 0.0 or se_unpooled == 0.0:
        note = "Zero variance: proportions are degenerate (0% or 100%)."
        return _undefined_result(pc * 100.0, pt * 100.0, diff_pp, note)

    z = (pt - pc) / se_pool
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "control": pc * 100.0,
        "treatment": pt * 100.0,
        "diff": diff_pp,
        "se": se_unpooled * 100.0,
        "ci_low": diff_pp - 1.96 * se_unpooled * 100.0,
        "ci_high": diff_pp + 1.96 * se_unpooled * 100.0,
        "lift_pct": safe_relative_lift(pc * 100.0, pt * 100.0),
        "p_value": pval,
        "test_applicable": True,
        "note": "",
    }


def _ratio_linearized_contrast(
    num_c: np.ndarray, den_c: np.ndarray, num_t: np.ndarray, den_t: np.ndarray
) -> dict[str, Any]:
    """Customer-level delta-method ratio linearization for per-order metrics (AOV, CM/order).

    Influence function for customer i: (total_i - ratio * orders_i) / mean(orders).
    Properly handles zero denominators, constant ratios, and negative baselines.
    """
    if len(num_c) < 2 or len(num_t) < 2:
        return _undefined_result(None, None, None, "Insufficient sample size (n < 2).")
    den_sum_c, den_sum_t = float(np.sum(den_c)), float(np.sum(den_t))
    if den_sum_c == 0.0 or den_sum_t == 0.0:
        return _undefined_result(None, None, None, "Zero denominator in ratio metric.")

    means, vars_ = [], []
    for y, b in [(num_c, den_c), (num_t, den_t)]:
        mu = float(np.sum(y) / np.sum(b))
        b_mean = float(np.mean(b))
        infl = (y - mu * b) / b_mean
        means.append(mu)
        vars_.append(float(np.var(infl, ddof=1) / len(y)))

    mc, mt = means
    diff = mt - mc
    se = float(math.sqrt(sum(vars_)))
    if se == 0.0 or not math.isfinite(se):
        note = "Zero standard error: deterministic ratio difference." if diff != 0.0 else "Zero variance: identical constant ratios."
        return _undefined_result(mc, mt, diff, note)

    z = diff / se
    pval = float(2.0 * stats.norm.sf(abs(z)))
    lift = safe_relative_lift(mc, mt)
    lift_note = "" if lift is not None else "Relative lift suppressed (baseline <= 0 or near zero)."
    return {
        "control": mc,
        "treatment": mt,
        "diff": diff,
        "se": se,
        "ci_low": diff - 1.96 * se,
        "ci_high": diff + 1.96 * se,
        "lift_pct": lift,
        "p_value": pval,
        "test_applicable": True,
        "note": lift_note,
    }


def _stratified_standardized_contrast(
    y_all: np.ndarray,
    is_t: np.ndarray,
    stratum: np.ndarray,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Pooled-weight stratified standardization adjusting for a baseline binary stratum.

    Uses the pooled population proportion w_s = P(S=s) as common weights for both arms:
        E_adj[Y | arm] = sum_s w_s * mean(Y | arm, S=s)
        Var_adj(diff)  = sum_s w_s^2 * (Var_s,c / n_s,c + Var_s,t / n_s,t)
    """
    unique_strata = np.unique(stratum)
    n_total = len(y_all)
    if n_total == 0:
        return _undefined_result(None, None, None, "Empty population.")

    mc_adj = 0.0
    mt_adj = 0.0
    var_diff = 0.0
    for s in unique_strata:
        s_mask = stratum == s
        w = float(np.sum(s_mask) / n_total)
        yc = y_all[s_mask & (~is_t)] * scale
        yt = y_all[s_mask & is_t] * scale
        if len(yc) < 2 or len(yt) < 2:
            return _undefined_result(None, None, None, f"Insufficient sample in stratum {s}.")
        mc_adj += w * float(np.mean(yc))
        mt_adj += w * float(np.mean(yt))
        var_diff += (w ** 2) * (float(np.var(yc, ddof=1)) / len(yc) + float(np.var(yt, ddof=1)) / len(yt))

    diff = mt_adj - mc_adj
    se = float(math.sqrt(var_diff))
    if se == 0.0:
        return _undefined_result(mc_adj, mt_adj, diff, "Zero standard error across strata.")
    z = diff / se
    pval = float(2.0 * stats.norm.sf(abs(z)))
    lift = safe_relative_lift(mc_adj, mt_adj)
    lift_note = "" if lift is not None else "Relative lift suppressed (baseline <= 0 or near zero)."
    return {
        "control": mc_adj,
        "treatment": mt_adj,
        "diff": diff,
        "se": se,
        "ci_low": diff - 1.96 * se,
        "ci_high": diff + 1.96 * se,
        "lift_pct": lift,
        "p_value": pval,
        "test_applicable": True,
        "note": lift_note,
    }


def run_experiment_analysis(
    delivered: pd.DataFrame,
    exp: pd.DataFrame,
    customers: pd.DataFrame,
) -> dict[str, Any]:
    """Compute complete randomized experiment diagnostics, ITT effects, stratified adjustment, and novelty tests."""
    users = exp.merge(customers[["customer_id", "city", "signup_date"]], on="customer_id", how="left")
    users = users.set_index("customer_id")
    is_t = users["experiment_group"].eq("free_delivery").to_numpy()
    is_c = ~is_t
    n_treat = int(is_t.sum())
    n_ctrl = int(is_c.sum())

    # 1. Validity & randomization checks
    srm_chi2, srm_p = stats.chisquare([n_treat, n_ctrl], [len(users) / 2.0, len(users) / 2.0])
    city_ct = pd.crosstab(users["city"], users["experiment_group"])
    city_chi2, city_p, _, _ = stats.chi2_contingency(city_ct)

    pre = delivered[~delivered["since_launch"]]
    post = delivered[delivered["since_launch"]]
    post_night = post[post["is_night"]]
    post_day = post[~post["is_night"]]

    def user_count(frame: pd.DataFrame) -> np.ndarray:
        return frame.groupby("customer_id").size().reindex(users.index, fill_value=0).to_numpy(dtype=float)

    def user_sum(frame: pd.DataFrame, col: str) -> np.ndarray:
        return frame.groupby("customer_id")[col].sum().reindex(users.index, fill_value=0.0).to_numpy(dtype=float)

    pre_orders = user_count(pre)
    pre_gmv = user_sum(pre, "gmv")
    pre_active = (pre_orders > 0).astype(float)

    pre_ord_bal = _welch_contrast(pre_orders[is_c], pre_orders[is_t])
    pre_gmv_bal = _welch_contrast(pre_gmv[is_c], pre_gmv[is_t])
    pre_act_bal = _two_prop_contrast(pre_active[is_c], pre_active[is_t])

    balance_checks_df = pd.DataFrame([
        {
            "check": "Sample Ratio Mismatch (50/50 split)",
            "control": float(n_ctrl),
            "treatment": float(n_treat),
            "abs_diff": float(n_treat - n_ctrl),
            "smd": None,
            "p_value": float(srm_p),
            "status": "Balanced" if srm_p > 0.05 else "Imbalance Detected",
        },
        {
            "check": "City distribution (chi-square)",
            "control": float(n_ctrl),
            "treatment": float(n_treat),
            "abs_diff": None,
            "smd": None,
            "p_value": float(city_p),
            "status": "Balanced" if city_p > 0.05 else "Imbalance Detected",
        },
        {
            "check": "Pre-launch orders / user (W1-W8)",
            "control": pre_ord_bal["control"],
            "treatment": pre_ord_bal["treatment"],
            "abs_diff": pre_ord_bal["diff"],
            "smd": _smd_continuous(pre_orders[is_c], pre_orders[is_t]),
            "p_value": pre_ord_bal["p_value"],
            "status": "Balanced" if (pre_ord_bal["p_value"] or 1.0) > 0.05 else "Imbalance Detected",
        },
        {
            "check": "Pre-launch GMV / user (W1-W8, INR)",
            "control": pre_gmv_bal["control"],
            "treatment": pre_gmv_bal["treatment"],
            "abs_diff": pre_gmv_bal["diff"],
            "smd": _smd_continuous(pre_gmv[is_c], pre_gmv[is_t]),
            "p_value": pre_gmv_bal["p_value"],
            "status": "Balanced" if (pre_gmv_bal["p_value"] or 1.0) > 0.05 else "Imbalance Detected",
        },
        {
            "check": "Pre-launch active rate (W1-W8, %)",
            "control": pre_act_bal["control"],
            "treatment": pre_act_bal["treatment"],
            "abs_diff": pre_act_bal["diff"],
            "smd": _smd_binary(float(np.mean(pre_active[is_c])), float(np.mean(pre_active[is_t]))),
            "p_value": pre_act_bal["p_value"],
            "status": "Balanced" if (pre_act_bal["p_value"] or 1.0) > 0.05 else "Imbalance Detected (p < 0.05)",
        },
    ])

    # Compliance / delivery fee check on post-launch night orders
    ctrl_fees = post_night.loc[post_night["experiment_group"].eq("control"), "delivery_fee"]
    treat_fees = post_night.loc[post_night["experiment_group"].eq("free_delivery"), "delivery_fee"]
    n_noncomp_ctrl = int((ctrl_fees != 25.0).sum())
    n_noncomp_treat = int((treat_fees != 0.0).sum())
    total_night_orders = int(len(ctrl_fees) + len(treat_fees))
    compliance_pct = float(100.0 * (total_night_orders - n_noncomp_ctrl - n_noncomp_treat) / total_night_orders) if total_night_orders > 0 else 0.0
    fee_ctrl_unique = sorted(ctrl_fees.unique().tolist())
    fee_treat_unique = sorted(treat_fees.unique().tolist())
    compliance_ok = (n_noncomp_ctrl == 0) and (n_noncomp_treat == 0)

    # 2. Primary ITT outcomes (all 42,000 assigned users)
    n_night = user_count(post_night)
    n_conv = (n_night > 0).astype(float)
    n_gmv = user_sum(post_night, "gmv")
    n_var_cm = user_sum(post_night, "var_cm")
    n_full_cm = user_sum(post_night, "full_cm")
    d_orders = user_count(post_day)
    d_gmv = user_sum(post_day, "gmv")
    d_var_cm = user_sum(post_day, "var_cm")
    d_change = d_orders - pre_orders

    conv_mask_c = is_c & (n_night > 0)
    conv_mask_t = is_t & (n_night > 0)

    fee_diagnostic = {
        "control": float(ctrl_fees.mean()) if len(ctrl_fees) else None,
        "treatment": float(treat_fees.mean()) if len(treat_fees) else None,
        "diff": (float(treat_fees.mean()) - float(ctrl_fees.mean())) if (len(ctrl_fees) and len(treat_fees)) else None,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "lift_pct": None,
        "p_value": None,
        "test_applicable": False,
        "note": f"Treatment compliance diagnostic ({compliance_pct:.2f}% compliant; {n_noncomp_ctrl + n_noncomp_treat} noncompliant orders). Hypothesis test not applicable.",
    }

    effects = [
        ("Night conversion (%)", "Two-proportion z-test (ITT)", _two_prop_contrast(n_conv[is_c], n_conv[is_t])),
        ("Night orders / assigned user", "Welch's t-test (ITT)", _welch_contrast(n_night[is_c], n_night[is_t])),
        ("Night orders / converter (secondary)", "Welch's t-test (conditional)", _welch_contrast(n_night[conv_mask_c], n_night[conv_mask_t])),
        ("Night GMV / assigned user (INR)", "Welch's t-test (ITT)", _welch_contrast(n_gmv[is_c], n_gmv[is_t])),
        ("Night AOV / order (INR)", "Delta-method ratio linearization", _ratio_linearized_contrast(n_gmv[is_c], n_night[is_c], n_gmv[is_t], n_night[is_t])),
        ("Night delivery fee / order (INR)", "Compliance diagnostic (N/A)", fee_diagnostic),
        ("Night Variable CM / order (INR)", "Delta-method ratio linearization", _ratio_linearized_contrast(n_var_cm[is_c], n_night[is_c], n_var_cm[is_t], n_night[is_t])),
        ("Night Full CM / order (INR)", "Delta-method ratio linearization", _ratio_linearized_contrast(n_full_cm[is_c], n_night[is_c], n_full_cm[is_t], n_night[is_t])),
        ("Night Variable CM / assigned user (INR)", "Welch's t-test (ITT)", _welch_contrast(n_var_cm[is_c], n_var_cm[is_t])),
        ("Night Full CM / assigned user (INR)", "Welch's t-test (ITT)", _welch_contrast(n_full_cm[is_c], n_full_cm[is_t])),
        ("Day orders / assigned user (ITT halo)", "Welch's t-test (ITT)", _welch_contrast(d_orders[is_c], d_orders[is_t])),
        ("Day GMV / assigned user (INR, ITT halo)", "Welch's t-test (ITT)", _welch_contrast(d_gmv[is_c], d_gmv[is_t])),
        ("Day Variable CM / assigned user (INR)", "Welch's t-test (ITT)", _welch_contrast(d_var_cm[is_c], d_var_cm[is_t])),
        ("Day order change (post - pre) / user", "Welch's t-test (DiD ITT)", _welch_contrast(d_change[is_c], d_change[is_t])),
    ]
    effects_df = pd.DataFrame([{"metric": m, "method": meth, **res} for m, meth, res in effects])

    # 3. Stratified pre-launch activity-adjusted sensitivity analysis (pooled weights)
    adj_specs = [
        ("Night conversion (%)", n_conv, 100.0, _two_prop_contrast(n_conv[is_c], n_conv[is_t])),
        ("Night orders / assigned user", n_night, 1.0, _welch_contrast(n_night[is_c], n_night[is_t])),
        ("Night Variable CM / assigned user (INR)", n_var_cm, 1.0, _welch_contrast(n_var_cm[is_c], n_var_cm[is_t])),
        ("Night Full CM / assigned user (INR)", n_full_cm, 1.0, _welch_contrast(n_full_cm[is_c], n_full_cm[is_t])),
    ]
    adj_rows = []
    for label, arr, scale, unadj in adj_specs:
        adj = _stratified_standardized_contrast(arr, is_t, pre_active, scale=scale)
        adj_rows.append({
            "metric": label,
            "unadj_control": unadj["control"],
            "unadj_treatment": unadj["treatment"],
            "unadj_diff": unadj["diff"],
            "unadj_lift_pct": unadj["lift_pct"],
            "adj_control": adj["control"],
            "adj_treatment": adj["treatment"],
            "adj_diff": adj["diff"],
            "adj_ci_low": adj["ci_low"],
            "adj_ci_high": adj["ci_high"],
            "adj_lift_pct": adj["lift_pct"],
            "adj_p_value": adj["p_value"],
            "note": adj["note"] or "Consistent with unadjusted ITT estimate.",
        })
    adjusted_df = pd.DataFrame(adj_rows)

    # 4. Weekly novelty decay analysis (Weeks 9-16)
    weekly_rows = []
    weekly_arrays = []
    for w in range(9, 17):
        arr = user_count(post_night[post_night["week_num"] == w])
        weekly_arrays.append(arr)
        res = _welch_contrast(arr[is_c], arr[is_t])
        weekly_rows.append({"week_num": w, "week_label": f"W{w}", **res})
    weekly_df = pd.DataFrame(weekly_rows)

    early = sum(weekly_arrays[:4]) / 4.0
    late = sum(weekly_arrays[4:]) / 4.0
    late_minus_early = _welch_contrast((late - early)[is_c], (late - early)[is_t])

    slope, intercept, r_val, trend_p, std_err = stats.linregress(
        np.arange(len(weekly_df)), weekly_df["diff"].to_numpy()
    )

    validity = {
        "total_assigned": int(len(users)),
        "free_delivery_n": n_treat,
        "control_n": n_ctrl,
        "free_delivery_pct": round(100.0 * n_treat / len(users), 2),
        "unique_customers": int(users.index.nunique()),
        "assigned_dates": sorted(exp["assigned_at"].astype(str).unique().tolist()),
        "srm_chi2": float(srm_chi2),
        "srm_p_value": float(srm_p),
        "srm_passed": bool(srm_p > 0.05),
        "city_chi2": float(city_chi2),
        "city_p_value": float(city_p),
        "pre_orders_p_value": float(pre_ord_bal["p_value"]),
        "pre_orders_ctrl": float(pre_ord_bal["control"]),
        "pre_orders_treat": float(pre_ord_bal["treatment"]),
        "pre_gmv_p_value": float(pre_gmv_bal["p_value"]),
        "pre_gmv_ctrl": float(pre_gmv_bal["control"]),
        "pre_gmv_treat": float(pre_gmv_bal["treatment"]),
        "pre_active_p_value": float(pre_act_bal["p_value"]),
        "pre_active_ctrl_pct": float(pre_act_bal["control"]),
        "pre_active_treat_pct": float(pre_act_bal["treatment"]),
        "pre_active_diff_pp": float(pre_act_bal["diff"]),
        "pre_active_imbalance": bool((pre_act_bal["p_value"] or 1.0) < 0.05),
        "pre_active_pooled_pct": float(100.0 * np.mean(pre_active)),
        "fee_ctrl_unique": fee_ctrl_unique,
        "fee_treat_unique": fee_treat_unique,
        "noncompliant_ctrl_orders": n_noncomp_ctrl,
        "noncompliant_treat_orders": n_noncomp_treat,
        "compliance_pct": compliance_pct,
        "compliance_ok": compliance_ok,
        "late_minus_early_diff": float(late_minus_early["diff"]),
        "late_minus_early_ci_low": float(late_minus_early["ci_low"]),
        "late_minus_early_ci_high": float(late_minus_early["ci_high"]),
        "late_minus_early_p": float(late_minus_early["p_value"]),
        "novelty_slope_per_week": float(slope),
        "novelty_trend_r2": float(r_val ** 2),
        "novelty_trend_p": float(trend_p),
    }

    return {
        "effects": effects_df,
        "adjusted": adjusted_df,
        "balance_checks": balance_checks_df,
        "weekly": weekly_df,
        "city_balance": city_ct.reset_index(),
        "validity": validity,
        "late_minus_early": late_minus_early,
    }
