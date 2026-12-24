"""Tests for time-aware forecasting, non-negativity, and weekly bootstrap reconciliation."""
import numpy as np
import pandas as pd
from src.data_loader import load_facts
from src.forecasting import run_demand_forecast


def test_forecast_no_leakage_and_reconciliation():
    facts = load_facts()
    res = run_demand_forecast(facts, seed=42, n_boot=500)
    daily_fc = res["daily_forecast"]
    weekly_fc = res["weekly_forecast"]
    hist = res["daily_history"]

    # Ordering: last historical date strictly precedes first forecast date
    assert hist["order_date"].max() < daily_fc["order_date"].min()
    assert len(daily_fc) == 28
    assert len(weekly_fc) == 4
    assert (daily_fc["orders"] >= 0).all()
    assert (daily_fc["ci_low"] >= 0).all()
    assert np.isclose(daily_fc["orders"].sum(), weekly_fc["orders"].sum(), atol=1e-6)
    assert "NOT a calibrated 95% PI" in res["meta"]["uncertainty_method"]
