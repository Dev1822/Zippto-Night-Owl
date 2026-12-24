"""Page 8 — Ask the Data (Deterministic Structured Analytics Assistant)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.chatbot import answer_query
from src.data_loader import load_customers, load_experiment_assignment

SUGGESTED = [
    "Which city has the highest night AOV?",
    "Which city is losing the most money per order?",
    "What is Mumbai's night repeat rate?",
    "What was the night margin in week 12?",
    "Compare Bengaluru and Hyderabad night orders",
    "Did free delivery improve conversion?",
    "What happens if the delivery fee becomes INR 20?",
    "What is the forecast for the next four weeks?",
]


def render(delivered: pd.DataFrame, stores: pd.DataFrame, summary: dict, active_filters: dict | None = None) -> None:
    st.caption("Mode: **Rule-based deterministic engine** (offline, zero API key required, answers computed live from verified data).")
    fc_daily = pd.read_csv("results/forecast.csv")
    customers = load_customers()
    exp = load_experiment_assignment()
    use_flt = st.checkbox("Use sidebar filters as default when question does not specify city/period", value=False)

    if "c_chat_history" not in st.session_state:
        st.session_state.c_chat_history = []

    top_cols = st.columns([4, 1])
    with top_cols[0]:
        st.write("Suggested questions:")
    with top_cols[1]:
        if st.button("Clear conversation", width="stretch"):
            st.session_state.c_chat_history = []
            st.rerun()

    btn_cols = st.columns(4)
    chosen = None
    for i, sq in enumerate(SUGGESTED):
        if btn_cols[i % 4].button(sq, key=f"sq_{i}", width="stretch"):
            chosen = sq

    for msg in st.session_state.c_chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("table") is not None:
                st.dataframe(msg["table"], width="stretch", hide_index=True)
            meta_parts = []
            if msg.get("filters_used"):
                meta_parts.append(f"Scope: {msg['filters_used']}")
            if msg.get("calculation"):
                meta_parts.append(f"Formula: `{msg['calculation']}`")
            if msg.get("source_ref"):
                meta_parts.append(f"Source: `{msg['source_ref']}`")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

    typed = st.chat_input("Ask about orders, GMV, AOV, margin, repeat, refund, stores, experiment, forecast, or fee simulation...")
    prompt = chosen or typed
    if prompt:
        st.session_state.c_chat_history.append({"role": "user", "content": prompt})
        res = answer_query(
            prompt, delivered, stores, summary, fc_daily,
            default_filters=active_filters if use_flt else None,
            customers=customers,
            exp=exp,
        )
        st.session_state.c_chat_history.append({
            "role": "assistant",
            "content": res["text"],
            "table": res["table"],
            "filters_used": res.get("filters_used"),
            "calculation": res.get("calculation"),
            "source_ref": res["source_ref"],
        })
        st.rerun()
