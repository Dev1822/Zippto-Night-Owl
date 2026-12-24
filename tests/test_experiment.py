"""Tests for experiment denominators, balance imbalance, stratified adjustment, and edge cases."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.experiment import (
    _ratio_linearized_contrast,
    _two_prop_contrast,
    _welch_contrast,
    format_p_value,
    safe_relative_lift,
)


def test_safe_relative_lift_suppresses_negative_and_zero_baselines():
    assert safe_relative_lift(-8.31, -32.91) is None
    assert safe_relative_lift(-5.41, -24.58) is None
    assert safe_relative_lift(0.0, 10.0) is None
    assert safe_relative_lift(1e-9, 5.0) is None
    assert np.isclose(safe_relative_lift(0.650129, 0.746706), 14.855, atol=0.01)


def test_zero_se_and_edge_cases_never_return_p_one():
    # Constant and identical
    r1 = _welch_contrast(np.array([5.0, 5.0, 5.0]), np.array([5.0, 5.0, 5.0]))
    assert r1["p_value"] is None and r1["test_applicable"] is False

    # Constant and different (like delivery fee 25 vs 0)
    r2 = _welch_contrast(np.array([25.0, 25.0, 25.0]), np.array([0.0, 0.0, 0.0]))
    assert r2["diff"] == -25.0 and r2["p_value"] is None and r2["test_applicable"] is False

    # Empty sample
    r3 = _welch_contrast(np.array([]), np.array([1.0, 2.0]))
    assert r3["p_value"] is None and r3["control"] is None

    # Zero denominator ratio
    r4 = _ratio_linearized_contrast(np.array([1.0, 2.0]), np.array([0.0, 0.0]), np.array([1.0, 2.0]), np.array([1.0, 1.0]))
    assert r4["p_value"] is None and r4["test_applicable"] is False

    # Degenerate proportions (all zeros)
    r5 = _two_prop_contrast(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))
    assert r5["p_value"] is None and r5["test_applicable"] is False

    # Normal non-degenerate sample
    r6 = _welch_contrast(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
    assert r6["test_applicable"] is True and r6["p_value"] is not None and r6["p_value"] < 0.05

    # Format p-values
    assert format_p_value(None) == "N/A"
    assert format_p_value(1e-10) == "< 0.001"
    assert format_p_value(0.3389) == "0.3389"


def test_real_experiment_imbalance_and_adjusted_results():
    summary = json.loads(Path("results/summary.json").read_text(encoding="utf-8"))
    v = summary["experiment_validity"]
    assert v["total_assigned"] == 42000
    assert v["free_delivery_n"] == 21098
    assert v["control_n"] == 20902
    assert v["srm_passed"] is True
    assert v["compliance_ok"] is True
    assert v["compliance_pct"] == 100.0
    assert v["pre_active_imbalance"] is True
    assert np.isclose(v["pre_active_diff_pp"], 1.0518, atol=0.01)
    assert v["pre_active_p_value"] < 0.01

    eff = pd.read_csv("results/experiment_results.csv")
    fee_row = eff[eff["metric"].eq("Night delivery fee / order (INR)")].iloc[0]
    assert bool(fee_row["test_applicable"]) is False
    assert pd.isna(fee_row["p_value"])

    full_cm_ord = eff[eff["metric"].eq("Night Full CM / order (INR)")].iloc[0]
    assert pd.isna(full_cm_ord["lift_pct"])

    full_cm_user = eff[eff["metric"].eq("Night Full CM / assigned user (INR)")].iloc[0]
    assert pd.isna(full_cm_user["lift_pct"])

    adj = pd.read_csv("results/experiment_adjusted.csv")
    adj_opu = adj[adj["metric"].eq("Night orders / assigned user")].iloc[0]
    assert np.isclose(adj_opu["unadj_lift_pct"], 14.855, atol=0.01)
    assert np.isclose(adj_opu["adj_lift_pct"], 14.836, atol=0.05)


def test_summary_json_has_no_nan_or_infinity():
    raw = Path("results/summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
