"""Tests executing all 12 SQL queries directly against SQLite and matching Pandas."""
import json
import sqlite3
from pathlib import Path
import pandas as pd

from src.data_loader import load_experiment_assignment, load_facts
from src.validation import compute_answers_pandas, validate_sql_vs_pandas

ROOT = Path(__file__).resolve().parents[1]


def test_12_sql_queries_execute_and_match_pandas():
    # Execute directly against fresh in-memory SQLite built from processed facts
    facts = load_facts(ROOT / "data" / "processed" / "facts.csv")
    exp = load_experiment_assignment(ROOT / "data" / "processed" / "experiment_assignment.csv")
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))

    conn = sqlite3.connect(":memory:")
    facts.to_sql("facts", conn, index=False)
    conn.execute("CREATE VIEW post AS SELECT * FROM facts WHERE since_launch = 1;")
    pd.DataFrame([summary["audit"]]).to_sql("audit", conn, index=False)
    exp["experiment_group"].value_counts().rename_axis("arm").reset_index(name="users").to_sql("arms", conn, index=False)

    pd_ans = compute_answers_pandas(facts, summary["audit"], exp)
    checks = validate_sql_vs_pandas(conn, pd_ans)
    conn.close()

    assert len(checks) == 22
    assert all(c["passed"] for c in checks)

    ans_df = pd.read_csv(ROOT / "results" / "answers.csv")
    assert len(ans_df) == 12
    assert "316981" in ans_df.loc[ans_df["id"].eq("Q01"), "answer"].iloc[0]
    assert "Hyderabad" in ans_df.loc[ans_df["id"].eq("Q07"), "answer"].iloc[0]
    assert "3702" in ans_df.loc[ans_df["id"].eq("Q10"), "answer"].iloc[0]
    assert "102224" in ans_df.loc[ans_df["id"].eq("Q11"), "answer"].iloc[0]
