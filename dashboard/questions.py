"""Page 6 — Business Questions & Executable SQL Explorer."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    ans_df = pd.read_csv("results/answers.csv")
    st.caption("All 12 answers are executed directly against SQLite (`sql/answers.sql`) and cross-checked against independent Pandas calculations.")
    st.download_button("Download 12 Answers CSV", ans_df.to_csv(index=False), "answers.csv", "text/csv")

    st.dataframe(
        ans_df[["id", "question", "answer", "status"]],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Expandable SQL Queries & Interpretations")
    for row in ans_df.itertuples():
        with st.expander(f"{row.question}  —  {row.status}"):
            st.markdown(f"**Answer:** `{row.answer}`")
            st.markdown(f"**Definition:** {row.definition}")
            st.markdown(f"**Interpretation:** {row.interpretation}")
            st.code(row.sql, language="sql")
