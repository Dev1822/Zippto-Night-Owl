"""Independent cross-check validation between SQLite SQL answers and Pandas."""
from __future__ import annotations

import sqlite3
from typing import Any
import numpy as np
import pandas as pd


def compute_answers_pandas(delivered: pd.DataFrame, audit: dict[str, Any], exp: pd.DataFrame) -> dict[str, Any]:
    """Compute all 12 official answers directly in Pandas (independent of SQL)."""
    post = delivered[delivered["since_launch"]]
    night = post[post["is_night"]]
    day = post[~post["is_night"]]

    q2 = (
        post.assign(net_gmv=post["gmv"] - post["refund_amount"])
        .groupby("city")["net_gmv"]
        .sum()
        .sort_values(ascending=False)
    )
    users_by_arm = exp["experiment_group"].value_counts().to_dict()
    night_by_arm = night["experiment_group"].value_counts().to_dict()
    rate_free = night_by_arm["free_delivery"] / users_by_arm["free_delivery"]
    rate_ctrl = night_by_arm["control"] / users_by_arm["control"]

    return {
        "Q01": int(len(delivered)),
        "Q02": {k: round(float(v), 2) for k, v in q2.items()},
        "Q03": round(float(100.0 * len(night) / len(post)), 4),
        "Q04_night": round(float(night["gmv"].mean()), 4),
        "Q04_day": round(float(day["gmv"].mean()), 4),
        "Q05_night": round(float(100.0 * night["on_time"].mean()), 4),
        "Q05_day": round(float(100.0 * day["on_time"].mean()), 4),
        "Q06_night": round(float(night["full_cm"].mean()), 4),
        "Q06_day": round(float(day["full_cm"].mean()), 4),
        "Q07_city": str(night.groupby("city")["full_cm"].mean().idxmin()),
        "Q07_cm": round(float(night.groupby("city")["full_cm"].mean().min()), 4),
        "Q08": round(float(100.0 * (night.groupby("customer_id").size() >= 2).mean()), 4),
        "Q09_night": round(float(100.0 * night["refund_amount"].sum() / night["gmv"].sum()), 4),
        "Q09_day": round(float(100.0 * day["refund_amount"].sum() / day["gmv"].sum()), 4),
        "Q10": int(audit["duplicates"]),
        "Q11": int(audit["utc"]),
        "Q12_free": round(float(rate_free), 6),
        "Q12_ctrl": round(float(rate_ctrl), 6),
        "Q12_lift": round(float(100.0 * (rate_free / rate_ctrl - 1.0)), 4),
    }


def validate_sql_vs_pandas(conn: sqlite3.Connection, pd_ans: dict[str, Any]) -> list[dict[str, Any]]:
    """Run checks asserting SQL outputs match independent Pandas calculations."""
    checks = []

    def _check(qid: str, sql_val: Any, pd_val: Any, tol: float = 0.001):
        if isinstance(pd_val, (int, float)) and isinstance(sql_val, (int, float)):
            ok = bool(np.isclose(sql_val, pd_val, rtol=0, atol=tol))
        else:
            ok = str(sql_val) == str(pd_val)
        checks.append({"question": qid, "sql_value": sql_val, "pandas_value": pd_val, "passed": ok})
        if not ok:
            raise AssertionError(f"{qid} mismatch! SQL={sql_val} vs Pandas={pd_val}")

    q1 = conn.execute("SELECT COUNT(*) FROM facts;").fetchone()[0]
    _check("Q01", q1, pd_ans["Q01"])

    q2_rows = conn.execute(
        "SELECT city, ROUND(SUM(gmv - refund_amount), 2) FROM post GROUP BY city ORDER BY 2 DESC;"
    ).fetchall()
    for city, val in q2_rows:
        _check(f"Q02_{city}", val, pd_ans["Q02"][city], tol=0.01)

    q3 = conn.execute("SELECT ROUND(100.0 * AVG(period = 'Night'), 4) FROM post;").fetchone()[0]
    _check("Q03", q3, pd_ans["Q03"])

    q4 = dict(conn.execute("SELECT period, ROUND(AVG(gmv), 4) FROM post GROUP BY period;").fetchall())
    _check("Q04_night", q4["Night"], pd_ans["Q04_night"])
    _check("Q04_day", q4["Day"], pd_ans["Q04_day"])

    q5 = dict(conn.execute("SELECT period, ROUND(100.0 * AVG(on_time), 4) FROM post GROUP BY period;").fetchall())
    _check("Q05_night", q5["Night"], pd_ans["Q05_night"])
    _check("Q05_day", q5["Day"], pd_ans["Q05_day"])

    q6 = dict(conn.execute(
        "SELECT period, ROUND(AVG(net_revenue - rider_cost - packaging_cost - direct_store_cost - idle_store_cost), 4) FROM post GROUP BY period;"
    ).fetchall())
    _check("Q06_night", q6["Night"], pd_ans["Q06_night"])
    _check("Q06_day", q6["Day"], pd_ans["Q06_day"])

    q7_city, q7_cm = conn.execute(
        "SELECT city, ROUND(AVG(full_cm), 4) FROM post WHERE period = 'Night' GROUP BY city ORDER BY 2 ASC LIMIT 1;"
    ).fetchone()
    _check("Q07_city", q7_city, pd_ans["Q07_city"])
    _check("Q07_cm", q7_cm, pd_ans["Q07_cm"])

    q8 = conn.execute(
        "WITH b AS (SELECT customer_id, COUNT(*) AS n FROM post WHERE period = 'Night' GROUP BY customer_id) "
        "SELECT ROUND(100.0 * AVG(n >= 2), 4) FROM b;"
    ).fetchone()[0]
    _check("Q08", q8, pd_ans["Q08"])

    q9 = dict(conn.execute(
        "SELECT period, ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 4) FROM post GROUP BY period;"
    ).fetchall())
    _check("Q09_night", q9["Night"], pd_ans["Q09_night"])
    _check("Q09_day", q9["Day"], pd_ans["Q09_day"])

    q10 = conn.execute("SELECT duplicates FROM audit;").fetchone()[0]
    _check("Q10", q10, pd_ans["Q10"])

    q11 = conn.execute("SELECT utc FROM audit;").fetchone()[0]
    _check("Q11", q11, pd_ans["Q11"])

    q12 = conn.execute(
        "WITH rates AS (SELECT experiment_group AS arm, 1.0 * COUNT(*) / users AS rate "
        "FROM post JOIN arms ON post.experiment_group = arms.arm WHERE period = 'Night' "
        "GROUP BY experiment_group, users) "
        "SELECT ROUND(t.rate, 6), ROUND(c.rate, 6), ROUND(100.0 * (t.rate / c.rate - 1), 4) "
        "FROM rates t CROSS JOIN rates c WHERE t.arm = 'free_delivery' AND c.arm = 'control';"
    ).fetchone()
    _check("Q12_free", q12[0], pd_ans["Q12_free"], tol=1e-6)
    _check("Q12_ctrl", q12[1], pd_ans["Q12_ctrl"], tol=1e-6)
    _check("Q12_lift", q12[2], pd_ans["Q12_lift"], tol=0.001)

    return checks
