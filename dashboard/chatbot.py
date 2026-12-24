"""Page 8 — Ask the Data (Deterministic Rule-Based Conversational Assistant)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.chatbot import answer_query
from src.data_loader import load_customers, load_experiment_assignment

SUGGESTED = [
    "Should we keep the delivery fee or not?",
    "Should Zippto continue Night Owl?",
    "Why is Night Owl unprofitable?",
    "Which stores should we consolidate?",
    "Is free delivery successful?",
    "Is there evidence of a daytime halo effect?",
    "What if we charge ₹15 instead?",
    "What is the forecast for the next four weeks?",
]


def _render_active_scope(ctx: dict | None) -> str:
    if not ctx or not any([ctx.get("topic"), ctx.get("metric"), ctx.get("cities"), ctx.get("period"), ctx.get("scenario_params")]):
        return "None yet (defaults to verified W9–W16 post-launch dataset)"
    parts = []
    if ctx.get("topic"):
        parts.append(f"Topic: `{ctx['topic']}`")
    if ctx.get("cities"):
        parts.append(f"City: {', '.join(ctx['cities'])}")
    else:
        parts.append("City: All 4")
    if ctx.get("week_range"):
        w1, w2 = ctx["week_range"]
        parts.append(f"Weeks: W{w1}" if w1 == w2 else f"Weeks: W{w1}–W{w2}")
    elif ctx.get("scope") == "pre":
        parts.append("Weeks: W1–W8")
    elif ctx.get("scope") == "all":
        parts.append("Weeks: W1–W16")
    else:
        parts.append("Weeks: W9–W16")
    if ctx.get("period"):
        parts.append(f"Window: {ctx['period']}")
    if ctx.get("date_range"):
        parts.append(" to ".join(ctx["date_range"]))
    for key in ("hour_label", "store_id", "arm"):
        if ctx.get(key):
            parts.append(ctx[key])
    sp = ctx.get("scenario_params") or {}
    if sp:
        sp_bits = []
        if "new_fee" in sp:
            sp_bits.append(f"fee ₹{sp['new_fee']:.0f}")
        if "total_stores" in sp:
            sp_bits.append(f"{sp['total_stores']} stores")
        if sp.get("demand_change_pct"):
            sp_bits.append(f"demand {sp['demand_change_pct']:+.0f}%")
        if sp_bits:
            parts.append("Scenario: " + ", ".join(sp_bits))
    return " · ".join(parts)


def render(delivered: pd.DataFrame, stores: pd.DataFrame, summary: dict, active_filters: dict | None = None) -> None:
    st.caption(
        "Mode: **Rule-based deterministic conversational engine** (offline, zero API keys, not LLM-powered). "
        "Answers are computed from verified Zippto Night Owl data and simulator logic."
    )
    fc_daily = pd.read_csv("results/forecast.csv")
    customers = load_customers()
    exp = load_experiment_assignment()
    use_flt = st.checkbox("Use sidebar filters as defaults for unspecified order filters", value=False)

    if "c_chat_history" not in st.session_state:
        st.session_state.c_chat_history = []
    if "c_chat_context" not in st.session_state:
        st.session_state.c_chat_context = None

    top_cols = st.columns([4, 1])
    with top_cols[0]:
        st.markdown(f"**Active context:** {_render_active_scope(st.session_state.c_chat_context)}")
    with top_cols[1]:
        if st.button("Clear conversation", width="stretch"):
            st.session_state.c_chat_history = []
            st.session_state.c_chat_context = None
            st.rerun()

    st.write("Suggested questions:")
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
            if msg.get("intent"):
                meta_parts.append(f"Intent: `{msg['intent']}`")
            if msg.get("filters_used"):
                meta_parts.append(f"Scope: {msg['filters_used']}")
            if msg.get("calculation"):
                meta_parts.append(f"Formula: `{msg['calculation']}`")
            if msg.get("source_ref"):
                meta_parts.append(f"Source: `{msg['source_ref']}`")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

    # Contextual follow-up buttons based on the latest assistant message
    follow_ups = []
    if st.session_state.c_chat_history and st.session_state.c_chat_history[-1]["role"] == "assistant":
        follow_ups = st.session_state.c_chat_history[-1].get("follow_ups") or []
    if follow_ups:
        st.write("Follow-up questions:")
        fu_cols = st.columns(len(follow_ups))
        for i, fq in enumerate(follow_ups):
            if fu_cols[i].button(fq, key=f"fu_{len(st.session_state.c_chat_history)}_{i}", width="stretch"):
                chosen = fq

    typed = st.chat_input("Ask a business question, follow-up, what-if scenario, or metric...")
    prompt = chosen or typed
    if prompt:
        st.session_state.c_chat_history.append({"role": "user", "content": prompt})
        res = answer_query(
            prompt, delivered, stores, summary, fc_daily,
            default_filters=active_filters if use_flt else None,
            customers=customers,
            exp=exp,
            context=st.session_state.c_chat_context,
        )
        st.session_state.c_chat_context = res.get("context")
        st.session_state.c_chat_history.append({
            "role": "assistant",
            "content": res["text"],
            "table": res["table"],
            "intent": res.get("intent"),
            "filters_used": res.get("filters_used"),
            "calculation": res.get("calculation"),
            "source_ref": res["source_ref"],
            "follow_ups": res.get("follow_ups") or [],
        })
        st.rerun()
