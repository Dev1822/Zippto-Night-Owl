"""Unit economics, store-night fixed cost ledger, allocation, and break-even analysis."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def compute_unit_economics(
    delivered: pd.DataFrame,
    stores: pd.DataFrame,
    cost_sheet: dict[str, Any],
    rider_costs: pd.DataFrame,
) -> dict[str, Any]:
    """Attach revenues, variable costs, and reconciled night store fixed costs.

    Formula (from official cost_sheet.json):
        Net Revenue = gross_margin_on_goods * (GMV - Discount) + Delivery Fee
        Variable CM = Net Revenue - Rider Cost - Packaging Cost
        Full CM     = Variable CM - Direct Store Cost - Idle Store Cost
    """
    gm_rate = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])
    sn_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    rider_map = rider_costs.set_index("hour")["rider_cost_per_order"].astype(float).to_dict()

    d = delivered.copy()
    d["rider_cost"] = d["hour"].map(rider_map).astype(float)
    if d["rider_cost"].isna().any():
        raise ValueError("Missing rider cost mapping for one or more IST hours.")
    d["packaging_cost"] = pkg_cost
    d["net_revenue"] = gm_rate * (d["gmv"] - d["discount"]) + d["delivery_fee"]
    d["net_revenue_refund_adj"] = gm_rate * (d["gmv"] - d["refund_amount"] - d["discount"]) + d["delivery_fee"]
    d["var_cm"] = d["net_revenue"] - d["rider_cost"] - d["packaging_cost"]
    d["var_cm_refund_adj"] = d["net_revenue_refund_adj"] - d["rider_cost"] - d["packaging_cost"]

    # Build complete store-night ledger (all night-enabled stores x all post-launch nights)
    post_night = d[d["since_launch"] & d["is_night"]]
    night_dates = sorted(post_night["order_date"].unique())
    night_stores = stores[stores["night_enabled"]].copy()

    grid = pd.MultiIndex.from_product(
        [night_stores["store_id"].tolist(), night_dates],
        names=["store_id", "order_date"],
    ).to_frame(index=False)
    grid = grid.merge(night_stores[["store_id", "city"]], on="store_id", how="left")

    sn_orders = (
        post_night.groupby(["store_id", "order_date"], as_index=False)
        .size()
        .rename(columns={"size": "orders"})
    )
    ledger = grid.merge(sn_orders, on=["store_id", "order_date"], how="left")
    ledger["orders"] = ledger["orders"].fillna(0).astype(int)
    ledger["store_night_cost"] = sn_cost
    ledger["is_idle"] = ledger["orders"] == 0

    # Allocate active store-night cost across that store-night's deliveries
    active_map = ledger[~ledger["is_idle"]].set_index(["store_id", "order_date"])["orders"].to_dict()
    d["direct_store_cost"] = 0.0
    d["idle_store_cost"] = 0.0

    is_pn = d["since_launch"] & d["is_night"]
    if is_pn.any():
        keys = list(zip(d.loc[is_pn, "store_id"], d.loc[is_pn, "order_date"]))
        counts = pd.Series([active_map.get(k, 0) for k in keys], index=d.loc[is_pn].index)
        d.loc[is_pn, "direct_store_cost"] = sn_cost / counts

    # Preserve idle (zero-order) store-night costs by spreading across that city's post-launch night orders
    idle_by_city = ledger[ledger["is_idle"]].groupby("city")["store_night_cost"].sum().to_dict()
    city_night_totals = post_night.groupby("city").size().to_dict()
    for city, idle_cost in idle_by_city.items():
        if idle_cost <= 0:
            continue
        c_mask = is_pn & d["city"].eq(city)
        n_c = city_night_totals.get(city, 0)
        if n_c > 0:
            d.loc[c_mask, "idle_store_cost"] = idle_cost / n_c

    d["night_store_cost"] = d["direct_store_cost"] + d["idle_store_cost"]
    d["full_cm"] = d["var_cm"] - d["night_store_cost"]
    d["full_cm_refund_adj"] = d["var_cm_refund_adj"] - d["night_store_cost"]

    # Reconcile total fixed cost against ledger
    expected_fixed = float(len(ledger) * sn_cost)
    allocated_fixed = float(d["night_store_cost"].sum())
    if not np.isclose(expected_fixed, allocated_fixed, rtol=0, atol=1e-2):
        raise AssertionError(
            f"Fixed cost reconciliation failed: expected {expected_fixed:.2f}, allocated {allocated_fixed:.2f}"
        )

    # Aggregated tables (post-launch)
    post = d[d["since_launch"]].copy()
    n_nights = len(night_dates)

    def summarize(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        rows = []
        for keys, g in frame.groupby(group_cols, observed=True):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(group_cols, keys))
            gmv_sum = g["gmv"].sum()
            row.update({
                "orders": int(len(g)),
                "customers": int(g["customer_id"].nunique()),
                "gmv": float(g["gmv"].mean()),
                "total_gmv": float(gmv_sum),
                "refund": float(g["refund_amount"].mean()),
                "total_refund": float(g["refund_amount"].sum()),
                "net_gmv": float(g["net_gmv"].sum()),
                "refund_gmv_pct": float(100.0 * g["refund_amount"].sum() / gmv_sum) if gmv_sum > 0 else 0.0,
                "discount": float(g["discount"].mean()),
                "delivery_fee": float(g["delivery_fee"].mean()),
                "net_revenue": float(g["net_revenue"].mean()),
                "rider_cost": float(g["rider_cost"].mean()),
                "packaging_cost": float(g["packaging_cost"].mean()),
                "direct_store_cost": float(g["direct_store_cost"].mean()),
                "idle_store_cost": float(g["idle_store_cost"].mean()),
                "store_cost": float(g["night_store_cost"].mean()),
                "var_cm": float(g["var_cm"].mean()),
                "full_cm": float(g["full_cm"].mean()),
                "full_cm_refund_adj": float(g["full_cm_refund_adj"].mean()),
                "total_var_cm": float(g["var_cm"].sum()),
                "total_full_cm": float(g["full_cm"].sum()),
                "on_time_pct": float(100.0 * g["on_time"].mean()),
            })
            rows.append(row)
        return pd.DataFrame(rows)

    period_econ = summarize(post, ["period"])
    city_econ = summarize(post, ["period", "city"])
    band_econ = summarize(post, ["hour_band"])
    hour_econ = summarize(post, ["city", "period", "hour"])
    store_econ = summarize(post[post["is_night"]], ["city", "store_id"])
    week_econ = summarize(post, ["week_num", "period"])
    group_econ = summarize(post, ["period", "experiment_group"])

    # Add city-level night break-even metrics
    city_night = city_econ[city_econ["period"].eq("Night")].copy()
    city_stores = night_stores.groupby("city")["store_id"].nunique().to_dict()
    city_night["night_stores"] = city_night["city"].map(city_stores).astype(int)
    city_night["store_nights"] = city_night["night_stores"] * n_nights
    city_night["orders_per_store_night"] = city_night["orders"] / city_night["store_nights"]
    city_night["breakeven_orders_per_sn"] = sn_cost / city_night["var_cm"]
    city_night["gap_to_breakeven"] = city_night["breakeven_orders_per_sn"] - city_night["orders_per_store_night"]
    city_night = city_night.sort_values("full_cm", ascending=True)

    return {
        "delivered": d,
        "store_nights": ledger,
        "period_economics": period_econ,
        "city_economics": city_econ,
        "city_night_breakeven": city_night,
        "band_economics": band_econ,
        "hour_economics": hour_econ,
        "store_night_economics": store_econ,
        "week_economics": week_econ,
        "group_economics": group_econ,
        "meta": {
            "night_stores": int(len(night_stores)),
            "post_launch_nights": int(n_nights),
            "store_nights_total": int(len(ledger)),
            "zero_order_store_nights": int(ledger["is_idle"].sum()),
            "cost_per_store_night_inr": sn_cost,
            "total_night_store_cost_inr": expected_fixed,
            "allocated_night_store_cost_inr": allocated_fixed,
            "gross_margin_rate": gm_rate,
            "packaging_cost_inr": pkg_cost,
        },
    }
