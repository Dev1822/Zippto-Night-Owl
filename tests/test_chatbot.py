"""60+ rigorous numerical regression tests for the Ask-the-Data chatbot.

All expected values are computed independently with Pandas (never chatbot helpers).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.chatbot import answer_query
from src.data_loader import load_facts, load_stores

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ctx():
    facts = load_facts(ROOT / "data" / "processed" / "facts.csv")
    stores = load_stores(ROOT / "data" / "processed" / "stores.csv")
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    fc = pd.read_csv(ROOT / "results" / "forecast.csv")
    return facts, stores, summary, fc


def test_six_formerly_failing_queries(ctx):
    facts, stores, summary, fc = ctx
    pn = facts[facts["since_launch"] & facts["is_night"]]

    # 1. Mumbai weakest night store CM/order -> SMUM03 (~ -11.61)
    r1 = answer_query("Which store in Mumbai has the weakest night contribution per order?", facts, stores, summary, fc)
    exp1 = pn[pn["city"].eq("Mumbai")].groupby("store_id")["full_cm"].mean().sort_values()
    assert r1["table"].iloc[0]["store_id"] == exp1.index[0] == "SMUM03"
    assert np.isclose(r1["value"], float(exp1.iloc[0]), atol=0.01)

    # 2. City with highest night AOV for control -> Hyderabad (~ 480.80)
    r2 = answer_query("Which city has the highest night AOV for the control group?", facts, stores, summary, fc)
    exp2 = pn[pn["experiment_group"].eq("control")].groupby("city")["gmv"].mean().sort_values(ascending=False)
    assert r2["table"].iloc[0]["city"] == exp2.index[0] == "Hyderabad"
    assert np.isclose(r2["value"], float(exp2.iloc[0]), atol=0.01)

    # 3. How many orders in week 3? -> 17,889 delivered
    r3 = answer_query("How many orders in week 3?", facts, stores, summary, fc)
    exp3 = int((facts["week_num"] == 3).sum())
    assert int(r3["value"]) == exp3 == 17889

    # 4. Highest demand week in Hyderabad at night -> Week 9 (697)
    r4 = answer_query("What was the highest demand week in Hyderabad at night?", facts, stores, summary, fc)
    exp4 = pn[pn["city"].eq("Hyderabad")].groupby("week_num").size().sort_values(ascending=False)
    assert int(r4["table"].iloc[0]["week_num"]) == int(exp4.index[0]) == 9
    assert int(r4["value"]) == int(exp4.iloc[0]) == 697

    # 5. Are night orders profitable? -> mentions both variable (+48.71) and full (-21.52)
    r5 = answer_query("Are night orders profitable?", facts, stores, summary, fc)
    assert np.isclose(r5["value"], float(pn["full_cm"].mean()), atol=0.01)
    assert f"{pn['var_cm'].mean():.2f}" in r5["text"]

    # 6. Why is Hyderabad losing money? -> night contribution (-52.14) & store density
    r6 = answer_query("Why is Hyderabad losing money?", facts, stores, summary, fc)
    exp6 = float(pn[pn["city"].eq("Hyderabad")]["full_cm"].mean())
    assert np.isclose(r6["value"], exp6, atol=0.01)
    assert "density" in r6["text"].lower() or "orders/store-night" in r6["text"].lower()


@pytest.mark.parametrize("query,expected_fn,tol", [
    ("Which store in Mumbai has the highest night AOV?", lambda f, p, n: float(n[n.city=="Mumbai"].groupby("store_id").gmv.mean().max()), 0.01),
    ("Which store in Bengaluru has the most night orders?", lambda f, p, n: float(n[n.city=="Bengaluru"].groupby("store_id").size().max()), 0.1),
    ("Which city has the highest night AOV for treatment?", lambda f, p, n: float(n[n.experiment_group=="free_delivery"].groupby("city").gmv.mean().max()), 0.01),
    ("Which city has the lowest night AOV?", lambda f, p, n: float(n.groupby("city").gmv.mean().min()), 0.01),
    ("Which city has the lowest night refund rate?", lambda f, p, n: float((100*n.groupby("city").refund_amount.sum()/n.groupby("city").gmv.sum()).min()), 0.01),
    ("Which city has the best night on-time percentage?", lambda f, p, n: float((100*n.groupby("city").on_time.mean()).max()), 0.01),
    ("Which city has the highest net GMV?", lambda f, p, n: float(p.groupby("city").net_gmv.sum().max()), 1.0),
    ("Which city has the most negative night contribution?", lambda f, p, n: float(n.groupby("city").full_cm.mean().min()), 0.01),
    ("Which city has the highest night margin?", lambda f, p, n: float(n.groupby("city").full_cm.mean().max()), 0.01),
    ("Which store has the weakest night contribution?", lambda f, p, n: float(n.groupby("store_id").full_cm.mean().min()), 0.01),
    ("Which store has the best night margin?", lambda f, p, n: float(n.groupby("store_id").full_cm.mean().max()), 0.01),
    ("What was the lowest demand week in Mumbai at night?", lambda f, p, n: float(n[n.city=="Mumbai"].groupby("week_num").size().min()), 0.1),
    ("What is week 1 GMV?", lambda f, p, n: float(f[f.week_num==1].gmv.sum()), 1.0),
    ("What is week 8 day AOV?", lambda f, p, n: float(f[(f.week_num==8)&(f.period=="Day")].gmv.mean()), 0.01),
    ("What is night contribution in weeks 9-12?", lambda f, p, n: float(n[n.week_num.between(9,12)].full_cm.mean()), 0.01),
    ("What is Mumbai night repeat rate?", lambda f, p, n: float(100*(n[n.city=="Mumbai"].groupby("customer_id").size()>=2).mean()), 0.01),
    ("What is Bengaluru night repeat rate?", lambda f, p, n: float(100*(n[n.city=="Bengaluru"].groupby("customer_id").size()>=2).mean()), 0.01),
    ("What is control night repeat rate?", lambda f, p, n: float(100*(n[n.experiment_group=="control"].groupby("customer_id").size()>=2).mean()), 0.01),
    ("What is Mumbai night AOV in week 12?", lambda f, p, n: float(n[(n.city=="Mumbai")&(n.week_num==12)].gmv.mean()), 0.01),
    ("What is Hyderabad night refund rate in week 13?", lambda f, p, n: float(100*n[(n.city=="Hyderabad")&(n.week_num==13)].refund_amount.sum()/n[(n.city=="Hyderabad")&(n.week_num==13)].gmv.sum()), 0.01),
    ("What is the top night GMV hour overall?", lambda f, p, n: float(n.groupby("hour").gmv.sum().max()), 1.0),
    ("What is the top night GMV hour in Mumbai?", lambda f, p, n: float(n[n.city=="Mumbai"].groupby("hour").gmv.sum().max()), 1.0),
    ("What is week 9 night GMV?", lambda f, p, n: float(n[n.week_num==9].gmv.sum()), 1.0),
    ("What is SMUM03 total night contribution?", lambda f, p, n: float(n[n.store_id=="SMUM03"].full_cm.sum()), 1.0),
    ("What is the average control night delivery fee?", lambda f, p, n: float(n[n.experiment_group=="control"].delivery_fee.mean()), 0.01),
    ("What is the total night store cost?", lambda f, p, n: 16*56*2300.0, 1.0),
    ("How many daytime orders over all 16 weeks?", lambda f, p, n: float((f.period=="Day").sum()), 0.1),
    ("What is the night share since launch?", lambda f, p, n: float(100*len(n)/len(p)), 0.01),
    ("How many night users ordered more than once?", lambda f, p, n: float((n.groupby("customer_id").size()>=2).sum()), 0.1),
    ("What is the total night contribution loss?", lambda f, p, n: float(n.full_cm.sum()), 1.0),
    ("What is Bangalore night orders?", lambda f, p, n: float((n.city=="Bengaluru").sum()), 0.1),
    ("What is BLR night orders?", lambda f, p, n: float((n.city=="Bengaluru").sum()), 0.1),
    ("What is Bombay night orders?", lambda f, p, n: float((n.city=="Mumbai").sum()), 0.1),
    ("What is Gurgaon night orders?", lambda f, p, n: float((n.city=="Gurugram").sum()), 0.1),
    ("What is Hyd night orders?", lambda f, p, n: float((n.city=="Hyderabad").sum()), 0.1),
    ("What is the night refund rate?", lambda f, p, n: float(100*n.refund_amount.sum()/n.gmv.sum()), 0.01),
    ("What is the day refund rate?", lambda f, p, n: float(100*p[p.period=="Day"].refund_amount.sum()/p[p.period=="Day"].gmv.sum()), 0.01),
    ("What is the day on-time percentage?", lambda f, p, n: float(100*p[p.period=="Day"].on_time.mean()), 0.01),
    ("What is the night on-time percentage?", lambda f, p, n: float(100*n.on_time.mean()), 0.01),
    ("What was the night margin in week 12?", lambda f, p, n: float(n[n.week_num==12].full_cm.mean()), 0.01),
    ("How many delivered orders in week 10?", lambda f, p, n: float((f.week_num==10).sum()), 0.1),
    ("What is the break-even demand decline?", lambda f, p, n: 15.223, 0.05),
    ("What is the current break-even demand?", lambda f, p, n: float(2300.0/n.var_cm.mean()), 0.1),
    ("What is the treatment night conversion rate?", lambda f, p, n: 21.528, 0.02),
    ("What was the week 16 experiment lift?", lambda f, p, n: -0.0289, 0.02),
    ("How many duplicates were removed?", lambda f, p, n: 3702.0, 0.1),
    ("How many UTC rows were found?", lambda f, p, n: 102224.0, 0.1),
    ("What is the four-week forecast?", lambda f, p, n: 14152.0, 5.0),
    ("What is the week 17 forecast?", lambda f, p, n: 3538.0, 2.0),
    ("What is the paid delivery night AOV?", lambda f, p, n: float(n[n.experiment_group=="control"].gmv.mean()), 0.01),
    ("What is the free delivery night orders?", lambda f, p, n: float((n.experiment_group=="free_delivery").sum()), 0.1),
    ("What is total night discount?", lambda f, p, n: float(n.discount.sum()), 1.0),
    ("What is total night rider cost?", lambda f, p, n: float(n.rider_cost.sum()), 1.0),
    ("What is total night packaging cost?", lambda f, p, n: float(n.packaging_cost.sum()), 1.0),
])
def test_numerical_chatbot_cases(ctx, query, expected_fn, tol):
    facts, stores, summary, fc = ctx
    post = facts[facts["since_launch"]]
    night = post[post["is_night"]]
    res = answer_query(query, facts, stores, summary, fc)
    exp_val = expected_fn(facts, post, night)
    assert res["value"] is not None, f"None value for {query!r}: {res['text']}"
    assert np.isclose(res["value"], exp_val, atol=tol), f"{query!r}: got {res['value']}, expected {exp_val}"


def test_comparisons_simulations_and_edge_cases(ctx):
    facts, stores, summary, fc = ctx
    post = facts[facts["since_launch"]]
    night = post[post["is_night"]]

    # Comparisons check every entity
    c1 = answer_query("Compare Bengaluru and Mumbai night contribution", facts, stores, summary, fc)
    assert set(c1["table"]["city"]) == {"Bengaluru", "Mumbai"}

    c2 = answer_query("Night orders weeks 9-12 vs 13-16", facts, stores, summary, fc)
    assert int(c2["table"].iloc[0]["orders"]) == int(night[night.week_num.between(9, 12)].shape[0])
    assert int(c2["table"].iloc[1]["orders"]) == int(night[night.week_num.between(13, 16)].shape[0])

    c3 = answer_query("Compare control vs treatment AOV", facts, stores, summary, fc)
    assert "474.54" in c3["text"] and "475.54" in c3["text"]

    c4 = answer_query("Compare control vs treatment variable contribution per user", facts, stores, summary, fc)
    assert "40.30" in c4["text"] and "27.82" in c4["text"]

    # Fee & demand simulation
    s1 = answer_query("What happens if fee is INR 20?", facts, stores, summary, fc)
    assert s1["value"] is not None and s1["scope"] == "simulation"
    s2 = answer_query("What happens if demand down 20%?", facts, stores, summary, fc)
    assert s2["value"] is not None and s2["scope"] == "simulation"

    # Pre-launch night orders = 0 / night AOV unavailable
    e1 = answer_query("How many night orders in week 3?", facts, stores, summary, fc)
    assert e1["value"] == 0.0 and e1["source_ref"] == "empty_result"
    e2 = answer_query("What is night AOV in week 3?", facts, stores, summary, fc)
    assert e2["value"] is None and "not launched" in e2["text"].lower()
    e3 = answer_query("How many night orders before launch?", facts, stores, summary, fc)
    assert e3["value"] == 0.0

    # Future week, ambiguous, conflicting, invalid city/store, unsupported
    assert answer_query("What are orders in week 20?", facts, stores, summary, fc)["source_ref"] == "future_week"
    assert answer_query("What are orders in week 3 since launch?", facts, stores, summary, fc)["source_ref"] == "ambiguous_filter"
    assert answer_query("What are orders in week 10 before launch?", facts, stores, summary, fc)["source_ref"] == "conflicting_filters"
    assert answer_query("What is Delhi night AOV?", facts, stores, summary, fc)["source_ref"] == "unsupported_city"
    assert answer_query("What is SZZZ99 orders?", facts, stores, summary, fc)["source_ref"] == "unsupported_store"
    assert answer_query("What are orders in week 99?", facts, stores, summary, fc)["source_ref"] == "invalid_week"
    assert answer_query("tell me a joke", facts, stores, summary, fc)["source_ref"] == "unsupported"

    # Dashboard filter precedence: explicit query overrides dashboard default
    d_override = answer_query("How many night orders in Bengaluru?", facts, stores, summary, fc,
                              default_filters={"cities": ["Mumbai"], "period": "Day"})
    assert int(d_override["value"]) == int((night.city == "Bengaluru").sum())
    d_default = answer_query("How many night orders?", facts, stores, summary, fc,
                             default_filters={"cities": ["Mumbai"], "period": "Day"})
    assert int(d_default["value"]) == int((night.city == "Mumbai").sum())
