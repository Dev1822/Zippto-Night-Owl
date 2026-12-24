"""Conversational memory, intent disambiguation, recommendation, scenario, and edge-case tests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.chatbot import answer_query
from src.data_loader import load_customers, load_experiment_assignment, load_facts, load_stores
from src.simulator import simulate_night_economics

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


def test_required_five_turn_conversation(ctx):
    facts, stores, summary, fc, cust, exp = ctx

    # Turn 1: Recommendation intent (must NOT fall back to AVG(delivery_fee))
    r1 = answer_query(
        "Should we keep the delivery fee or not?",
        facts, stores, summary, fc, customers=cust, exp=exp, context=None,
    )
    assert r1["intent"] == "recommendation"
    assert r1["context"]["topic"] == "delivery_fee"
    assert r1["calculation"] != "AVG(delivery_fee)"
    assert "restore the ₹25 delivery fee" in r1["text"].lower()
    assert r1["follow_ups"]

    # Turn 2: Why? (inherits delivery_fee context)
    r2 = answer_query(
        "Why?",
        facts, stores, summary, fc, customers=cust, exp=exp, context=r1["context"],
    )
    assert r2["intent"] == "follow_up"
    assert r2["context"]["topic"] == "delivery_fee"
    assert "14.85" in r2["text"] or "14.86" in r2["text"]
    assert "12.48" in r2["text"]
    assert "w16" in r2["text"].lower()

    # Turn 3: How much would we save? (fee recovery = 3,93,850, store consolidation = 5,15,200)
    r3 = answer_query(
        "How much would we save?",
        facts, stores, summary, fc, customers=cust, exp=exp, context=r2["context"],
    )
    assert r3["intent"] == "follow_up"
    assert r3["scope"] == "simulation"
    assert "3.94 lakh" in r3["text"]
    assert "5.15 lakh" in r3["text"]
    assert "9.09 lakh" in r3["text"]

    # Turn 4: What about Hyderabad? (explicit city override, retains delivery_fee topic)
    r4 = answer_query(
        "What about Hyderabad?",
        facts, stores, summary, fc, customers=cust, exp=exp, context=r3["context"],
    )
    assert r4["context"]["cities"] == ["Hyderabad"]
    assert r4["scope"] == "simulation"
    assert "hyderabad" in r4["text"].lower()
    assert "22.6" in r4["text"]
    assert "52.14" in r4["text"]

    # Turn 5: What if demand decreases by 10%? (inherits Hyderabad + fee=25 + 12 stores from context)
    r5 = answer_query(
        "What if demand decreases by 10%?",
        facts, stores, summary, fc, customers=cust, exp=exp, context=r4["context"],
    )
    assert r5["intent"] == "scenario"
    assert r5["scope"] == "simulation"
    assert r5["context"]["cities"] == ["Hyderabad"]
    assert r5["context"]["scenario_params"]["demand_change_pct"] == -10.0

    # Verify exact numerical agreement with simulator for Hyderabad under inherited store_counts
    sc_cfg = r4["context"]["scenario_params"]["store_counts"]
    sim_check = simulate_night_economics(facts, stores, new_fee=25.0, store_counts=sc_cfg, demand_change_pct=-10.0)
    hyd_sim = float(sim_check["city_outcomes"].loc[sim_check["city_outcomes"]["city"] == "Hyderabad", "simulated_cm_total"].iloc[0])
    assert np.isclose(r5["value"], hyd_sim, atol=0.01)
    assert "not guaranteed profit" in r5["text"].lower()


def test_recommendation_vs_metric_disambiguation(ctx):
    facts, stores, summary, fc, cust, exp = ctx

    # Direct metric query still computes AVG(delivery_fee)
    m = answer_query("What is the average control night delivery fee?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert m["intent"] == "metric"
    assert m["calculation"] == "AVG(delivery_fee)"
    assert np.isclose(m["value"], 25.0, atol=0.01)

    # Recommendation questions trigger recommendation/store_optimization intents
    rec_owl = answer_query("Should Zippto continue Night Owl?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert rec_owl["intent"] == "recommendation"
    assert rec_owl["context"]["topic"] == "night_owl"

    rec_fee = answer_query("Should delivery remain free?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert rec_fee["intent"] == "recommendation"
    assert rec_fee["context"]["topic"] == "delivery_fee"

    rec_restore = answer_query("Should we restore the ₹25 delivery fee?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert rec_restore["intent"] == "recommendation"
    assert rec_restore["context"]["topic"] == "delivery_fee"

    rec_city = answer_query("Which cities should we prioritize?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert rec_city["intent"] == "recommendation"
    assert "bengaluru" in rec_city["text"].lower() and "mumbai" in rec_city["text"].lower()

    rec_store = answer_query("Which stores should we consolidate?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert rec_store["intent"] == "store_optimization"
    assert rec_store["table"] is not None

    rec_cfo = answer_query("What should the CFO do?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert rec_cfo["intent"] == "recommendation"


def test_pronoun_resolution_and_filter_inheritance_override(ctx):
    facts, stores, summary, fc, cust, exp = ctx
    night = facts[facts["since_launch"] & facts["is_night"]]

    # Start with Mumbai night AOV
    r1 = answer_query("What is Mumbai night AOV?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r1["context"]["cities"] == ["Mumbai"]
    assert r1["context"]["period"] == "Night"

    # Follow-up: Compare it with Bengaluru (inherits AOV & Night)
    r2 = answer_query("Compare it with Bengaluru.", facts, stores, summary, fc, customers=cust, exp=exp, context=r1["context"])
    assert r2["intent"] == "follow_up"
    assert set(r2["table"]["city"]) == {"Mumbai", "Bengaluru"}
    assert r2["metric"] == "aov"

    # Explicit override on delivery fee conversation: "Should it be kept or not?" & "What if we remove it?"
    d1 = answer_query("Should we keep the delivery fee or not?", facts, stores, summary, fc, customers=cust, exp=exp)
    d2 = answer_query("Should it be kept or not?", facts, stores, summary, fc, customers=cust, exp=exp, context=d1["context"])
    assert d2["context"]["topic"] == "delivery_fee"
    d3 = answer_query("What if we remove it?", facts, stores, summary, fc, customers=cust, exp=exp, context=d2["context"])
    assert d3["intent"] == "scenario"
    assert d3["context"]["scenario_params"]["new_fee"] == 0.0

    # Explicit city override replaces previous city
    m_city = answer_query("What about Hyderabad?", facts, stores, summary, fc, customers=cust, exp=exp, context=r1["context"])
    assert m_city["context"]["cities"] == ["Hyderabad"]
    assert np.isclose(m_city["value"], float(night[night.city == "Hyderabad"]["gmv"].mean()), atol=0.01)


def test_scenarios_and_statistical_reasoning(ctx):
    facts, stores, summary, fc, cust, exp = ctx

    # Charge ₹15 instead
    s15 = answer_query("What if we charge ₹15 instead?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert s15["intent"] == "scenario"
    assert s15["scope"] == "simulation"
    sim15 = simulate_night_economics(facts, stores, new_fee=15.0)["summary"]
    assert np.isclose(s15["value"], sim15["simulated_cm_total"], atol=0.01)

    # Close four night stores
    s_close = answer_query("What if we close four night stores?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert s_close["intent"] == "scenario"
    assert s_close["context"]["scenario_params"]["total_stores"] == 12

    # Daytime halo + "Is it statistically significant?" + "Explain that in simpler terms."
    halo = answer_query("Is there evidence of a daytime halo effect?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert halo["intent"] == "customer_behaviour"
    assert "no statistically significant" in halo["text"].lower()
    assert "correlation" in halo["text"].lower() or "self-selection" in halo["text"].lower()

    sig = answer_query("Is it statistically significant?", facts, stores, summary, fc, customers=cust, exp=exp, context=halo["context"])
    assert sig["intent"] == "follow_up"
    assert "no — not statistically significant" in sig["text"].lower()

    simp = answer_query("Explain that in simpler terms.", facts, stores, summary, fc, customers=cust, exp=exp, context=sig["context"])
    assert simp["intent"] == "follow_up"
    assert "simple terms" in simp["text"].lower()

    # Habit question distinguishes buyer repeat from ITT / causal habit
    habit = answer_query("Are customers developing a night ordering habit?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert habit["intent"] == "customer_behaviour"
    assert "85.72%" in habit["text"]
    assert "faded" in habit["text"].lower() or "decayed" in habit["text"].lower()


def test_synonyms_typos_and_metric_distinction(ctx):
    facts, stores, summary, fc, cust, exp = ctx
    night = facts[facts["since_launch"] & facts["is_night"]]

    # Typos + synonyms resolve properly
    r_typo = answer_query("Shoud we keep the shipping fee or not?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r_typo["intent"] == "recommendation"
    assert r_typo["context"]["topic"] == "delivery_fee"

    r_city_typo = answer_query("What is Hyderbad night profitabilty?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r_city_typo["source_ref"] != "unsupported_city"
    assert np.isclose(r_city_typo["value"], float(night[night.city == "Hyderabad"]["full_cm"].mean()), atol=0.01)

    # Distinct financial metrics: revenue != gross GMV != contribution
    r_rev = answer_query("What is total night revenue?", facts, stores, summary, fc, customers=cust, exp=exp)
    r_gmv = answer_query("What is total night GMV?", facts, stores, summary, fc, customers=cust, exp=exp)
    r_cm = answer_query("What is total night contribution?", facts, stores, summary, fc, customers=cust, exp=exp)
    assert r_rev["metric"] == "net_revenue"
    assert r_gmv["metric"] == "gross_gmv"
    assert r_cm["metric"] == "total_cm"
    assert np.isclose(r_rev["value"], float(night["net_revenue"].sum()), atol=1.0)
    assert np.isclose(r_gmv["value"], float(night["gmv"].sum()), atol=1.0)
    assert np.isclose(r_cm["value"], float(night["full_cm"].sum()), atol=1.0)
    assert r_rev["value"] != r_gmv["value"]


def test_ambiguous_unsupported_empty_and_reset(ctx):
    facts, stores, summary, fc, cust, exp = ctx

    # Unresolvable follow-ups without context ask for clarification
    c1 = answer_query("Why?", facts, stores, summary, fc, customers=cust, exp=exp, context=None)
    assert c1["clarification"] is True
    assert c1["source_ref"] == "clarification"

    c2 = answer_query("Should it be kept or not?", facts, stores, summary, fc, customers=cust, exp=exp, context=None)
    assert c2["clarification"] is True

    # Unsupported question gives helpful suggestions
    u1 = answer_query("what is the weather tomorrow", facts, stores, summary, fc, customers=cust, exp=exp, context=None)
    assert u1["source_ref"] == "unsupported"
    assert "should we keep the delivery fee" in u1["text"].lower()

    # Empty data guard
    empty_df = facts.iloc[0:0].copy()
    e1 = answer_query("Should we keep the delivery fee or not?", empty_df, stores, summary, fc, customers=cust, exp=exp)
    assert e1["source_ref"] == "empty_data"

    # Conversation reset clears context so "Why?" asks for clarification again
    r_after_reset = answer_query("Why?", facts, stores, summary, fc, customers=cust, exp=exp, context=None)
    assert r_after_reset["clarification"] is True
