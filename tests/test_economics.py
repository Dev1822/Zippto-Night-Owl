"""Tests for unit economics, store-night ledger, zero-order handling, and reconciliation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.economics import compute_unit_economics


def test_zero_order_store_night_preserved():
    # Synthetic minimal fixture: 2 night stores, 1 night, only 1 store gets an order
    stores = pd.DataFrame([
        {"store_id": "S1", "city": "Bengaluru", "night_enabled": True},
        {"store_id": "S2", "city": "Bengaluru", "night_enabled": True},
    ])
    delivered = pd.DataFrame([{
        "order_id": "O1", "customer_id": "C1", "store_id": "S1", "city": "Bengaluru",
        "order_date": pd.Timestamp("2026-09-28"), "hour": 1, "hour_band": "00-04 (Night Owl)",
        "week_num": 9, "since_launch": True, "is_night": True, "period": "Night",
        "experiment_group": "control", "night_enabled": True, "gmv": 500.0, "discount": 50.0,
        "delivery_fee": 20.0, "refund_amount": 0.0, "net_gmv": 500.0, "on_time": True,
    }])
    cost_sheet = {"gross_margin_on_goods": 0.22, "packaging_cost_per_order": 7.0, "night_store_cost_per_store_per_night_inr": 2300.0}
    rider = pd.DataFrame({"hour": range(24), "rider_cost_per_order": [58.0 if h < 4 else 34.0 for h in range(24)]})
    res = compute_unit_economics(delivered, stores, cost_sheet, rider)
    row = res["delivered"].iloc[0]
    assert np.isclose(row["net_revenue"], 119.0)  # 0.22 * (500 - 50) + 20 = 99 + 20
    assert np.isclose(row["direct_store_cost"], 2300.0)
    assert np.isclose(row["idle_store_cost"], 2300.0)
    assert np.isclose(row["night_store_cost"], 4600.0)
    assert res["meta"]["zero_order_store_nights"] == 1


def test_real_ledger_reconciliation():
    summary = json.loads(Path("results/summary.json").read_text(encoding="utf-8"))
    meta = summary["economics_meta"]
    ledger = pd.read_csv("results/store_nights.csv")
    assert len(ledger) == 896
    assert ledger["orders"].sum() == 29343
    assert np.isclose(meta["allocated_night_store_cost_inr"], 16 * 56 * 2300.0)
