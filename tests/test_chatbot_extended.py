"""Targeted regression tests for multi-week experiment, multi-range comparison, city, hour & subgroup."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.chatbot import answer_query
from src.data_loader import load_customers, load_experiment_assignment, load_facts, load_stores

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ctx():
    facts = load_facts(ROOT / "data" / "processed" / "facts.csv")
    stores = load_stores(ROOT / "data" / "processed" / "stores.csv")
    customers = load_customers(ROOT / "data" / "processed" / "customers.csv")
    exp = load_experiment_assignment(ROOT / "data" / "processed" / "experiment_assignment.csv")
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    fc = pd.read_csv(ROOT / "results" / "forecast.csv")
    return facts, stores, summary, fc, customers, exp


def test_multi_week_experiment_queries(ctx):
    facts, stores, summary, fc, cust, exp = ctx
    u_by_arm = exp["experiment_group"].value_counts()

    # Weeks 9-12 cumulative lift (~22.3723%)
    w912 = facts[facts["week_num"].between(9, 12) & facts["is_night"]]
    rc = w912[w912["experiment_group"].eq("control")].shape[0] / u_by_arm["control"]
    rt = w912[w912["experiment_group"].eq("free_delivery")].shape[0] / u_by_arm["free_delivery"]
    exp_lift_912 = 100.0 * (rt / rc - 1.0)
    r = answer_query("What was the experiment lift in weeks 9–12?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r["value"], exp_lift_912, atol=0.01)
    assert "6,739" in r["text"] and "8,324" in r["text"]

    # Weeks 13-16 cumulative lift (~7.4595%)
    w1316 = facts[facts["week_num"].between(13, 16) & facts["is_night"]]
    rc2 = w1316[w1316["experiment_group"].eq("control")].shape[0] / u_by_arm["control"]
    rt2 = w1316[w1316["experiment_group"].eq("free_delivery")].shape[0] / u_by_arm["free_delivery"]
    exp_lift_1316 = 100.0 * (rt2 / rc2 - 1.0)
    r2 = answer_query("What was the treatment effect from week 13 to week 16?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r2["value"], exp_lift_1316, atol=0.01)

    # Compare experiment lift in weeks 9-12 and weeks 13-16
    r3 = answer_query("Compare experiment lift in weeks 9–12 and weeks 13–16", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r3["table"] is not None and len(r3["table"]) == 2
    assert np.isclose(r3["table"].iloc[0]["lift_pct"], exp_lift_912, atol=0.02)
    assert np.isclose(r3["table"].iloc[1]["lift_pct"], exp_lift_1316, atol=0.02)

    # Weeks 9-16 overall lift (~14.855%)
    r4 = answer_query("What was the free delivery lift during W9-W16?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r4["value"], 14.855, atol=0.01)

    # Conversion in weeks 10 through 14
    w1014 = facts[facts["week_num"].between(10, 14) & facts["is_night"]]
    exp_conv = 100.0 * w1014["customer_id"].nunique() / len(exp)
    r5 = answer_query("What was conversion in weeks 10 through 14?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r5["value"], exp_conv, atol=0.05)

    # Pre-launch experiment request
    r6 = answer_query("What was the experiment lift in week 3?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r6["source_ref"] == "experiment_pre_launch"


def test_multi_week_range_comparisons(ctx):
    facts, stores, summary, fc, cust, exp = ctx
    night = facts[facts["since_launch"] & facts["is_night"]]

    # Compare night orders in weeks 9-12 and weeks 13-16
    r1 = answer_query("Compare night orders in weeks 9–12 and weeks 13–16", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r1["comparison"] is not None
    assert int(r1["table"].iloc[0]["orders"]) == int(night[night.week_num.between(9, 12)].shape[0]) == 15063
    assert int(r1["table"].iloc[1]["orders"]) == int(night[night.week_num.between(13, 16)].shape[0]) == 14280
    assert r1["comparison"]["abs_diff"] == -783
    assert np.isclose(r1["comparison"]["pct_change"], -5.198, atol=0.02)

    # Individual week comparison: week 9 and week 16
    r2 = answer_query("Compare night orders in week 9 and week 16", facts, stores, summary, fc, customers=cust, exp=exp)
    assert int(r2["table"].iloc[0]["orders"]) == int(night[night.week_num == 9].shape[0])
    assert int(r2["table"].iloc[1]["orders"]) == int(night[night.week_num == 16].shape[0])

    # Natural language: first four vs last four post-launch weeks
    r3 = answer_query("Compare night orders in the first four post-launch weeks with the last four", facts, stores, summary, fc, customers=cust, exp=exp)
    assert int(r3["table"].iloc[0]["orders"]) == 15063
    assert int(r3["table"].iloc[1]["orders"]) == 14280

    # City-filtered multi-range AOV comparison
    r4 = answer_query("Compare Mumbai night AOV in weeks 9–12 and 13–16", facts, stores, summary, fc, customers=cust, exp=exp)
    exp_m1 = float(night[(night.city == "Mumbai") & night.week_num.between(9, 12)].gmv.mean())
    exp_m2 = float(night[(night.city == "Mumbai") & night.week_num.between(13, 16)].gmv.mean())
    assert np.isclose(r4["table"].iloc[0]["value"], exp_m1, atol=0.01)
    assert np.isclose(r4["table"].iloc[1]["value"], exp_m2, atol=0.01)

    # Before and after launch daytime GMV
    r5 = answer_query("Compare daytime GMV before and after launch", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r5["comparison"] is not None
    assert np.isclose(r5["table"].iloc[0]["value"], float(facts[(~facts.since_launch) & (facts.period == "Day")].gmv.sum()), atol=1.0)
    assert np.isclose(r5["table"].iloc[1]["value"], float(facts[facts.since_launch & (facts.period == "Day")].gmv.sum()), atol=1.0)


@pytest.mark.parametrize("query", [
    "What is the night AOV in Surat?",
    "Compare Mumbai and Ahmedabad night orders",
    "What is the contribution margin in Jaipur?",
    "What is night AOV in Vadodara?",
    "What is night orders in London?",
    "What is night AOV in Xylopolis?",
    "What is night orders in Chennai?",
    "What is night AOV in Pune?",
])
def test_dataset_aware_unknown_city_validation(ctx, query):
    facts, stores, summary, fc, cust, exp = ctx
    r = answer_query(query, facts, stores, summary, fc, customers=cust, exp=exp)
    assert r["source_ref"] == "unsupported_city", f"{query!r} -> {r}"


@pytest.mark.parametrize("query,expected_ref", [
    ("What is night AOV at hour 24?", "invalid_hour"),
    ("What is night AOV at hour 28?", "invalid_hour"),
    ("What is night AOV at hour -1?", "invalid_hour"),
    ("What is night AOV at 28:00?", "invalid_hour"),
    ("What is night AOV at 12:75?", "invalid_hour"),
    ("What is night AOV at 13 AM?", "invalid_hour"),
    ("What is night AOV at 0 PM?", "invalid_hour"),
    ("What is night AOV at 2 PM?", "conflicting_filters"),
    ("What is day AOV at 2 AM?", "conflicting_filters"),
])
def test_invalid_and_conflicting_hour_validation(ctx, query, expected_ref):
    facts, stores, summary, fc, cust, exp = ctx
    r = answer_query(query, facts, stores, summary, fc, customers=cust, exp=exp)
    assert r["source_ref"] == expected_ref, f"{query!r} -> {r}"


def test_valid_hours_and_12h_formats(ctx):
    facts, stores, summary, fc, cust, exp = ctx
    night = facts[facts["since_launch"] & facts["is_night"]]

    r0 = answer_query("What is night AOV at hour 0?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r0["value"], float(night[night.hour == 0].gmv.mean()), atol=0.01)

    r3 = answer_query("What is night AOV at 3 AM?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r3["value"], float(night[night.hour == 3].gmv.mean()), atol=0.01)

    r23 = answer_query("What is day AOV at 11 PM?", facts, stores, summary, fc, customers=cust, exp=exp)
    day = facts[facts["since_launch"] & (facts["period"] == "Day")]
    assert np.isclose(r23["value"], float(day[day.hour == 23].gmv.mean()), atol=0.01)

    rr = answer_query("How many orders between 1 AM and 3 AM?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert int(rr["value"]) == int(night[night.hour.isin([1, 2])].shape[0])


def test_city_specific_experiment_metrics(ctx):
    facts, stores, summary, fc, cust, exp = ctx
    ce = cust[["customer_id", "city"]].merge(exp[["customer_id", "experiment_group"]], on="customer_id")
    night = facts[facts["since_launch"] & facts["is_night"]]

    # Mumbai conversion (denominator = 6,254 + 6,387 = 12,641 assigned users!)
    mum_users = ce[ce.city == "Mumbai"]
    mum_night = night[night.city == "Mumbai"]
    exp_mum_conv = 100.0 * mum_night["customer_id"].nunique() / len(mum_users)
    r1 = answer_query("What was the conversion rate for Mumbai?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r1["scope"] == "experiment_subgroup"
    assert np.isclose(r1["value"], exp_mum_conv, atol=0.02)

    # Mumbai treatment conversion (denominator = 6,387)
    mum_t_n = int((mum_users.experiment_group == "free_delivery").sum())
    exp_mt = 100.0 * mum_night[mum_night.experiment_group == "free_delivery"]["customer_id"].nunique() / mum_t_n
    r2 = answer_query("What is Mumbai's treatment conversion rate?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r2["value"], exp_mt, atol=0.02)

    # Bengaluru control frequency (denominator = 7,119)
    ben_c_n = int(((ce.city == "Bengaluru") & (ce.experiment_group == "control")).sum())
    ben_c_ord = int(((night.city == "Bengaluru") & (night.experiment_group == "control")).sum())
    r3 = answer_query("What is the control night frequency in Bengaluru?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r3["value"], ben_c_ord / ben_c_n, atol=1e-4)

    # Hyderabad experiment lift
    hyd_u = ce[ce.city == "Hyderabad"]["experiment_group"].value_counts()
    hyd_o = night[night.city == "Hyderabad"]["experiment_group"].value_counts()
    exp_hyd_lift = 100.0 * ((hyd_o["free_delivery"] / hyd_u["free_delivery"]) / (hyd_o["control"] / hyd_u["control"]) - 1.0)
    r4 = answer_query("Did free delivery increase orders in Hyderabad?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r4["value"], exp_hyd_lift, atol=0.02)

    # Mumbai experiment lift in weeks 9-12
    mum_u = ce[ce.city == "Mumbai"]["experiment_group"].value_counts()
    mum_o912 = night[(night.city == "Mumbai") & night.week_num.between(9, 12)]["experiment_group"].value_counts()
    exp_ml = 100.0 * ((mum_o912["free_delivery"] / mum_u["free_delivery"]) / (mum_o912["control"] / mum_u["control"]) - 1.0)
    r5 = answer_query("What was experiment lift in Mumbai during weeks 9–12?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert np.isclose(r5["value"], exp_ml, atol=0.02)

    # Compare conversion across all four cities
    r6 = answer_query("Compare conversion across all four cities", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r6["table"] is not None and len(r6["table"]) == 4
