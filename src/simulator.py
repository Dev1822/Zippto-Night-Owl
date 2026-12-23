"""Exact CFO decision simulator (never double-counts fees already paid by control users)."""
from __future__ import annotations

from typing import Any
import pandas as pd


def simulate_night_economics(
    delivered: pd.DataFrame,
    stores: pd.DataFrame,
    new_fee: float = 25.0,
    store_counts: dict[str, int] | None = None,
    demand_change_pct: float = 0.0,
    rider_cost_change_pct: float = 0.0,
    store_cost_change_pct: float = 0.0,
    cost_per_store_night: float = 2300.0,
    n_nights: int = 56,
    gross_margin_rate: float = 0.22,
    packaging_cost: float = 7.0,
) -> dict[str, Any]:
    """Simulate 8-week post-launch Night Owl contribution under pricing & store scenarios.

    CRITICAL: Fee recovery is computed order-by-order as (new_fee - actual_delivery_fee),
    so control customers who already paid INR 25 generate INR 0 incremental fee recovery
    when new_fee == 25.
    """
    post_night = delivered[delivered["since_launch"] & delivered["is_night"]].copy()
    default_stores = stores[stores["night_enabled"]].groupby("city")["store_id"].nunique().to_dict()
    cfg = store_counts or default_stores

    demand_mult = max(0.0, 1.0 + demand_change_pct / 100.0)
    rider_mult = 1.0 + rider_cost_change_pct / 100.0
    sn_cost_sim = cost_per_store_night * (1.0 + store_cost_change_pct / 100.0)

    current_total_cm = float(post_night["full_cm"].sum())
    current_store_cost = float(post_night["night_store_cost"].sum())

    rows = []
    total_var_cm_at_actual = 0.0
    total_fixed_sim = 0.0

    for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
        g = post_night[post_night["city"].eq(city)]
        n_actual = int(len(g))
        active_stores = int(cfg.get(city, default_stores[city]))
        # Guard against zero-store scenario with positive orders
        if active_stores == 0 and n_actual > 0 and demand_mult > 0:
            n_sim = 0.0
        else:
            n_sim = n_actual * demand_mult

        merch_rev_per_order = float((gross_margin_rate * (g["gmv"] - g["discount"])).mean()) if n_actual > 0 else 0.0
        rider_per_order = float(g["rider_cost"].mean() * rider_mult) if n_actual > 0 else 0.0
        var_cm_per_order_sim = merch_rev_per_order + new_fee - rider_per_order - packaging_cost
        fee_delta_actual = float((new_fee - g["delivery_fee"]).sum()) if n_actual > 0 else 0.0

        sim_fixed = active_stores * n_nights * sn_cost_sim
        sim_total_cm = n_sim * var_cm_per_order_sim - sim_fixed
        sim_cm_per_order = (sim_total_cm / n_sim) if n_sim > 0 else None
        ord_per_sn = (n_sim / (active_stores * n_nights)) if (active_stores > 0 and n_nights > 0) else 0.0
        be_ord_per_sn = (sn_cost_sim / var_cm_per_order_sim) if var_cm_per_order_sim > 0 else None

        if active_stores > 0:
            total_var_cm_at_actual += n_actual * var_cm_per_order_sim
        total_fixed_sim += sim_fixed

        rows.append({
            "city": city,
            "current_orders": n_actual,
            "simulated_orders": float(n_sim),
            "current_stores": int(default_stores[city]),
            "active_stores": active_stores,
            "orders_per_store_night": float(ord_per_sn),
            "breakeven_orders_per_sn": float(be_ord_per_sn) if be_ord_per_sn is not None else None,
            "var_cm_per_order": float(var_cm_per_order_sim),
            "store_cost_total": float(sim_fixed),
            "store_cost_per_order": (float(sim_fixed) / n_sim) if n_sim > 0 else None,
            "fee_delta_at_actual_vol": float(fee_delta_actual),
            "current_cm_total": float(g["full_cm"].sum()),
            "simulated_cm_total": float(sim_total_cm),
            "simulated_cm_per_order": sim_cm_per_order,
        })

    city_df = pd.DataFrame(rows)
    sim_total = float(city_df["simulated_cm_total"].sum())
    sim_orders = float(city_df["simulated_orders"].sum())
    recovered_fees = float(city_df["fee_delta_at_actual_vol"].sum())
    store_savings = float(current_store_cost - city_df["store_cost_total"].sum())

    # Maximum % demand decline from baseline orders before company contribution turns negative
    if total_var_cm_at_actual > 0:
        be_mult = total_fixed_sim / total_var_cm_at_actual
        max_demand_drop_pct = float((1.0 - be_mult) * 100.0)
    else:
        max_demand_drop_pct = None

    return {
        "city_outcomes": city_df,
        "summary": {
            "current_cm_total": current_total_cm,
            "simulated_cm_total": sim_total,
            "cm_improvement": sim_total - current_total_cm,
            "simulated_orders": sim_orders,
            "simulated_cm_per_order": (sim_total / sim_orders) if sim_orders > 0 else None,
            "recovered_fees_at_actual_vol": recovered_fees,
            "store_cost_savings": store_savings,
            "total_active_stores": int(city_df["active_stores"].sum()),
            "breakeven_max_demand_drop_pct": max_demand_drop_pct,
            "new_fee": float(new_fee),
            "demand_change_pct": float(demand_change_pct),
            "rider_cost_change_pct": float(rider_cost_change_pct),
            "store_cost_change_pct": float(store_cost_change_pct),
        },
    }


def get_scenario_presets(
    delivered: pd.DataFrame,
    stores: pd.DataFrame,
    cost_per_store_night: float = 2300.0,
    n_nights: int = 56,
    gross_margin_rate: float = 0.22,
    packaging_cost: float = 7.0,
    assigned_users_by_arm: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Standard Current, Conservative, Base, Optimistic, and two lift-reversal sensitivities."""
    pn = delivered[delivered["since_launch"] & delivered["is_night"]].copy()
    default_16 = {"Bengaluru": 4, "Mumbai": 4, "Gurugram": 4, "Hyderabad": 4}
    target_12 = {"Bengaluru": 4, "Mumbai": 4, "Gurugram": 2, "Hyderabad": 2}

    rows = []
    # 1. Current Baseline
    tot = float(pn["full_cm"].sum())
    ord_n = int(len(pn))
    rows.append({
        "scenario": "Current Baseline (As-Is)",
        "active_stores": 16,
        "orders": ord_n,
        "cm_total": round(tot, 2),
        "cm_per_order": round(tot / ord_n, 2),
    })

    # 2. Conservative, Base, Optimistic
    for name, dem, rider in [
        ("Conservative (INR 25, 12 stores, -15% vol)", -15.0, 0.0),
        ("Base (INR 25, 12 stores, 0% vol change)", 0.0, 0.0),
        ("Optimistic (INR 25, 12 stores, -5% rider cost)", 0.0, -5.0),
    ]:
        res = simulate_night_economics(
            delivered, stores, new_fee=25.0, store_counts=target_12,
            demand_change_pct=dem, rider_cost_change_pct=rider,
            cost_per_store_night=cost_per_store_night, n_nights=n_nights,
            gross_margin_rate=gross_margin_rate, packaging_cost=packaging_cost,
        )["summary"]
        rows.append({
            "scenario": name,
            "active_stores": res["total_active_stores"],
            "orders": int(round(res["simulated_orders"])),
            "cm_total": round(res["simulated_cm_total"], 2),
            "cm_per_order": round(res["simulated_cm_per_order"], 2) if res["simulated_cm_per_order"] is not None else None,
        })

    # 3. Sensitivity (a): Free-delivery lift reversed (treatment reverts to control order rate)
    ctrl_n = (assigned_users_by_arm or {}).get("control", 20902)
    treat_n = (assigned_users_by_arm or {}).get("free_delivery", 21098)
    ctrl_ord = int(pn["experiment_group"].eq("control").sum())
    treat_ord = int(pn["experiment_group"].eq("free_delivery").sum())
    expected_treat_at_ctrl = treat_n * (ctrl_ord / ctrl_n)
    rem_ratio_a = (ctrl_ord + expected_treat_at_ctrl) / ord_n
    paid_var_cm = float((gross_margin_rate * (pn["gmv"] - pn["discount"]) + 25.0 - pn["rider_cost"] - packaging_cost).mean())
    fixed_12 = sum(target_12.values()) * n_nights * cost_per_store_night

    orders_a = ord_n * rem_ratio_a
    cm_a = orders_a * paid_var_cm - fixed_12
    rows.append({
        "scenario": "Sensitivity (a): Lift reversed (12 stores, INR 25)",
        "active_stores": 12,
        "orders": int(round(orders_a)),
        "cm_total": round(cm_a, 2),
        "cm_per_order": round(cm_a / orders_a, 2),
    })

    # 4. Sensitivity (b): Lift reversed + 50% of Gurugram & Hyderabad orders lost (not transferred)
    gh_share = float(pn["city"].isin(["Gurugram", "Hyderabad"]).mean())
    orders_b = orders_a * (1.0 - 0.5 * gh_share)
    cm_b = orders_b * paid_var_cm - fixed_12
    rows.append({
        "scenario": "Sensitivity (b): Lift reversed + closed stores lost",
        "active_stores": 12,
        "orders": int(round(orders_b)),
        "cm_total": round(cm_b, 2),
        "cm_per_order": round(cm_b / orders_b, 2),
    })

    return pd.DataFrame(rows)
