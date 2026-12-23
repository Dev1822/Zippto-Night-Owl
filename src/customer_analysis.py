"""Customer behaviour, repeat rates, frequency distribution, and daytime halo analysis."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def analyze_customers(delivered: pd.DataFrame, customers: pd.DataFrame) -> dict[str, Any]:
    """Analyze night repeat behaviour, frequency distribution, and pre/post daytime cohorts."""
    pre = delivered[~delivered["since_launch"]]
    post = delivered[delivered["since_launch"]]
    post_night = post[post["is_night"]]
    post_day = post[~post["is_night"]]

    # Night frequency & repeat rate
    night_freq = post_night.groupby("customer_id").size()
    repeat_rate = float(100.0 * (night_freq >= 2).mean())

    def _bucket(n: int) -> str:
        if n == 1:
            return "1 order"
        if n == 2:
            return "2 orders"
        if 3 <= n <= 5:
            return "3-5 orders"
        if 6 <= n <= 10:
            return "6-10 orders"
        return "11+ orders"

    freq_dist = (
        night_freq.map(_bucket)
        .value_counts()
        .reindex(["1 order", "2 orders", "3-5 orders", "6-10 orders", "11+ orders"], fill_value=0)
        .reset_index()
    )
    freq_dist.columns = ["order_bucket", "customers"]
    freq_dist["share_pct"] = 100.0 * freq_dist["customers"] / len(night_freq)

    # Cohort comparison: Night buyers vs Non-night buyers (8 weeks pre vs 8 weeks post daytime)
    base = customers[["customer_id", "city"]].copy()
    night_buyers = set(post_night["customer_id"].unique())
    base["cohort"] = np.where(base["customer_id"].isin(night_buyers), "Night Buyers", "Day-Only / Non-Night")

    pre_agg = pre.groupby("customer_id").agg(
        pre_day_orders=("order_id", "count"),
        pre_day_gmv=("gmv", "sum"),
        pre_day_cm=("var_cm", "sum"),
    )
    post_day_agg = post_day.groupby("customer_id").agg(
        post_day_orders=("order_id", "count"),
        post_day_gmv=("gmv", "sum"),
        post_day_cm=("var_cm", "sum"),
    )
    df = base.merge(pre_agg, on="customer_id", how="left").merge(post_day_agg, on="customer_id", how="left").fillna(0.0)

    cohorts = (
        df.groupby("cohort", as_index=False)
        .agg(
            users=("customer_id", "count"),
            pre_orders_per_user=("pre_day_orders", "mean"),
            post_orders_per_user=("post_day_orders", "mean"),
            pre_gmv_per_user=("pre_day_gmv", "mean"),
            post_gmv_per_user=("post_day_gmv", "mean"),
            pre_cm_per_user=("pre_day_cm", "mean"),
            post_cm_per_user=("post_day_cm", "mean"),
        )
    )
    cohorts["orders_delta"] = cohorts["post_orders_per_user"] - cohorts["pre_orders_per_user"]
    cohorts["orders_change_pct"] = 100.0 * cohorts["orders_delta"] / cohorts["pre_orders_per_user"]
    cohorts["gmv_delta"] = cohorts["post_gmv_per_user"] - cohorts["pre_gmv_per_user"]
    cohorts["cm_delta"] = cohorts["post_cm_per_user"] - cohorts["pre_cm_per_user"]

    # Observational DiD (Night Buyers delta minus Non-Night delta)
    nb_row = cohorts[cohorts["cohort"].eq("Night Buyers")].iloc[0]
    nn_row = cohorts[cohorts["cohort"].eq("Day-Only / Non-Night")].iloc[0]
    did = {
        "orders_did": float(nb_row["orders_delta"] - nn_row["orders_delta"]),
        "gmv_did": float(nb_row["gmv_delta"] - nn_row["gmv_delta"]),
        "cm_did": float(nb_row["cm_delta"] - nn_row["cm_delta"]),
    }

    # Weekly night cohort retention (of W9 night buyers, % ordering again in W10..W16)
    w9_users = set(post_night.loc[post_night["week_num"] == 9, "customer_id"].unique())
    ret_rows = []
    for w in range(9, 17):
        w_users = set(post_night.loc[post_night["week_num"] == w, "customer_id"].unique())
        active = len(w9_users & w_users)
        ret_rows.append({
            "week_num": w,
            "week_label": f"W{w}",
            "retained_users": active,
            "retention_pct": 100.0 * active / len(w9_users) if w9_users else 0.0,
        })
    retention_df = pd.DataFrame(ret_rows)

    return {
        "night_buyers": int(len(night_buyers)),
        "night_repeat_buyers": int((night_freq >= 2).sum()),
        "night_repeat_rate_pct": repeat_rate,
        "freq_distribution": freq_dist,
        "cohorts": cohorts,
        "did": did,
        "w9_retention": retention_df,
    }
