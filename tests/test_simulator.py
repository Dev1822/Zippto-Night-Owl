"""Tests verifying CFO simulator does NOT double-count control delivery fees."""
import numpy as np
import pandas as pd
from src.data_loader import load_facts, load_stores
from src.simulator import simulate_night_economics


def test_simulator_no_double_counting():
    facts = load_facts()
    stores = load_stores()
    res = simulate_night_economics(
        facts, stores, new_fee=25.0,
        store_counts={"Bengaluru": 4, "Mumbai": 4, "Gurugram": 2, "Hyderabad": 2},
        demand_change_pct=0.0,
    )
    s = res["summary"]
    assert np.isclose(s["current_cm_total"], -631513.43, atol=0.05)
    assert np.isclose(s["recovered_fees_at_actual_vol"], 15754 * 25.0, atol=0.05)
    assert np.isclose(s["store_cost_savings"], 4 * 56 * 2300.0, atol=0.05)
    assert np.isclose(s["simulated_cm_total"], 277536.57, atol=0.10)
