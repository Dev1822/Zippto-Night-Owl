"""Zippto Night Owl — Executive Analytics Dashboard.

Run from the project root directory:
    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st

from dashboard import chatbot, customers, data_quality, economics, experiment, forecast, overview, questions
from src.data_loader import get_file_mtime, load_facts, load_stores

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .exec-banner {
        background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 16px;
        border-left: 4px solid #0d9488;
    }
    [data-testid="stMetricValue"] { font-size: clamp(16px, 1.35vw, 24px); font-variant-numeric: tabular-nums; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading processed CSV datasets...")
def _load_cached(facts_mtime: float, stores_mtime: float, summary_mtime: float):
    del facts_mtime, stores_mtime, summary_mtime
    facts_df = load_facts(PROC_DIR / "facts.csv")
    stores_df = load_stores(PROC_DIR / "stores.csv")
    summary_obj = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    return facts_df, stores_df, summary_obj


def load_data():
    return _load_cached(
        get_file_mtime(PROC_DIR / "facts.csv"),
        get_file_mtime(PROC_DIR / "stores.csv"),
        get_file_mtime(RES_DIR / "summary.json"),
    )


facts, stores, summary = load_data()

# Sidebar navigation & global filters
st.sidebar.title("Zippto Night Owl")
st.sidebar.caption("India AI Open · Round 2 · INR · IST")

PAGES = [
    "Executive Overview",
    "Unit Economics & Simulator",
    "Experiment Analysis",
    "Data Quality Audit",
    "Customer Behaviour",
    "12 Questions & SQL",
    "Demand Forecasting",
    "Ask the Data",
]
page = st.sidebar.radio("Navigate", PAGES, index=0)

st.sidebar.divider()
st.sidebar.subheader("Global Filters")

if st.sidebar.button("Reset Filters", width="stretch"):
    for k in list(st.session_state.keys()):
        if k.startswith("flt_"):
            del st.session_state[k]
    st.rerun()

scope = st.sidebar.radio(
    "Period Scope",
    ["Post-Launch (W9–W16)", "All 16 Weeks (W1–W16)"],
    index=0,
    key="flt_scope",
)
all_cities = sorted(facts["city"].unique().tolist())
sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities, key="flt_cities")

all_bands = [
    "00-04 (Night Owl)",
    "04-06 (Early AM)",
    "06-12 (Morning)",
    "12-17 (Afternoon)",
    "17-22 (Evening Peak)",
    "22-24 (Late Evening)",
]
sel_bands = st.sidebar.multiselect("Hour Band", all_bands, default=all_bands, key="flt_bands")

all_groups = ["control", "free_delivery"]
sel_groups = st.sidebar.multiselect("Experiment Group", all_groups, default=all_groups, key="flt_groups")

min_w = 9 if scope.startswith("Post") else 1
week_range = st.sidebar.slider("Week Range", min_w, 16, (min_w, 16), key="flt_weeks")

avail_stores = sorted(facts.loc[facts["city"].isin(sel_cities), "store_id"].unique().tolist()) if sel_cities else []
sel_store = st.sidebar.selectbox("Store (optional)", ["All"] + avail_stores, index=0, key="flt_store")

refund_adj = st.sidebar.toggle(
    "Refund-adjusted margin sensitivity",
    value=False,
    key="flt_ref_adj",
    help="Official cost sheet formula uses 22%*(GMV-discount)+fee. Toggle ON to deduct 22% of refunded GMV.",
)

cm_col = "full_cm_refund_adj" if refund_adj else "full_cm"
rev_col = "net_revenue_refund_adj" if refund_adj else "net_revenue"

# Apply global filters
mask = (
    facts["city"].isin(sel_cities)
    & facts["hour_band"].isin(sel_bands)
    & facts["experiment_group"].isin(sel_groups)
    & facts["week_num"].between(week_range[0], week_range[1])
)
if scope.startswith("Post"):
    mask &= facts["since_launch"]
if sel_store != "All":
    mask &= facts["store_id"].eq(sel_store)

dff = facts[mask].copy()

# Header
st.caption("ZIPPTO NIGHT OWL  ·  03 AUG – 22 NOV 2026  ·  INDIA AI OPEN ROUND 2")
st.title(page)

filter_label = " · ".join([
    scope,
    f"{len(sel_cities)} city(ies)" if sel_cities else "0 cities",
    f"W{week_range[0]}–W{week_range[1]}",
    f"{len(sel_bands)} hour band(s)",
    f"{len(sel_groups)} arm(s)",
    f"Store: {sel_store}" if sel_store != "All" else "All stores",
    "Refund-adj ON" if refund_adj else "Official cost sheet",
])
active_flt_dict = {
    "cities": sel_cities,
    "scope": "post" if min_w == 9 else "all",
    "week_range": week_range if week_range != (min_w, 16) else None,
    "store_id": None if sel_store == "All" else sel_store,
    "arm": sel_groups[0] if len(sel_groups) == 1 else None,
    "empty": not (sel_cities and sel_bands and sel_groups),
    "period": "Night" if sel_bands == ["00-04 (Night Owl)"] else None,
}
if len(sel_bands) < len(all_bands) and not active_flt_dict["period"]:
    active_flt_dict["hours"] = sorted(facts.loc[facts.hour_band.isin(sel_bands), "hour"].unique().tolist())
    active_flt_dict["hour_label"] = ", ".join(sel_bands)

# Route pages
if page == "Executive Overview":
    st.caption(f"**Active Filters:** {filter_label}")
    if dff.empty:
        st.warning("No orders match the current filters. Adjust filters or click **Reset Filters**.")
    else:
        overview.render(dff, cm_col, summary)
elif page == "Unit Economics & Simulator":
    economics.render(dff, facts, stores, cm_col, rev_col, summary, filter_label)
elif page == "Experiment Analysis":
    experiment.render(summary)
elif page == "Data Quality Audit":
    st.info("**Fixed Scope: Full raw dataset audit (340,249 rows).** Sidebar filters do not modify audit counts.")
    data_quality.render(summary)
elif page == "Customer Behaviour":
    st.info("**Cohort Scope: Full 42,000 customer base (8w pre vs 8w post).** Sidebar filters do not alter cohort definitions.")
    customers.render(summary)
elif page == "12 Questions & SQL":
    st.info("**Official Scope:** Changing sidebar filters does **not** alter the 12 official business question answers.")
    questions.render()
elif page == "Demand Forecasting":
    forecast.render(summary)
elif page == "Ask the Data":
    chatbot.render(facts, stores, summary, active_filters=active_flt_dict)
