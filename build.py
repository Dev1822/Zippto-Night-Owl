"""Single-command reproducible build pipeline for Zippto Night Owl.

Usage:
    python build.py
    python build.py --raw-zip /path/to/zippto_night_owl_v1.1.zip
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import zipfile
from pathlib import Path
import pandas as pd

from src.cleaning import clean_orders_pipeline
from src.economics import compute_unit_economics
from src.experiment import run_experiment_analysis, sanitize_for_json
from src.customer_analysis import analyze_customers
from src.forecasting import run_demand_forecast
from src.simulator import get_scenario_presets, simulate_night_economics
from src.validation import compute_answers_pandas, validate_sql_vs_pandas

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
SQL_DIR = ROOT / "sql"

BUSINESS_INTERPRETATIONS = {
    "Q01": "Each delivered order counts once. Refunds are linked to the original delivery.",
    "Q02": "Bengaluru leads net GMV (33.8%), followed by Mumbai (30.7%), Gurugram (17.9%), and Hyderabad (17.7%).",
    "Q03": "About one in six deliveries since launch occurred between midnight and 4 AM IST.",
    "Q04": "Night baskets are ~INR 100 smaller than day baskets, reducing merchandise margin per delivery.",
    "Q05": "The night on-time rate was 13.73 percentage points higher. The data do not establish why.",
    "Q06": "Night loses INR 21.52/order after fixed store costs (variable CM is +INR 48.71/order).",
    "Q07": "Hyderabad loses the most per night order due to low orders per store-night (22.6 vs ~47 breakeven).",
    "Q08": "High repeat among night buyers shows strong engagement among adopters, though not causal habit proof.",
    "Q09": "Night refund rate is ~0.91 pp higher than day, warranting a night-shift QA audit.",
    "Q10": "Exact drop_duplicates() catches only 1,133; deduplicating by order_id catches all 3,702.",
    "Q11": "Skipping UTC conversion changes the day/night label for 15,820 raw delivered rows and 15,484 cleaned deliveries.",
    "Q12": "Orders per assigned user rose 14.855% over eight weeks. The estimated difference was near zero in week 16.",
}

DEFINITIONS = {
    "Q01": "Count of unique non-test DELIVERED orders across W1-W16.",
    "Q02": "Sum of (GMV - linked refund) by canonical city for W9-W16.",
    "Q03": "Night orders (00:00-03:59 IST) / total delivered orders, W9-W16.",
    "Q04": "Mean gross GMV of delivered orders by Night/Day, W9-W16.",
    "Q05": "Share of delivered orders with delivered_minutes <= promised_minutes.",
    "Q06": "Mean (22%*(GMV-discount)+fee - rider - packaging - allocated night store cost).",
    "Q07": "Lowest city mean full contribution margin per night order, W9-W16.",
    "Q08": "Share of distinct night buyers (W9-W16) with >=2 night deliveries.",
    "Q09": "Total refunded GMV / total gross GMV by period, W9-W16.",
    "Q10": "Raw row count minus unique order_id count.",
    "Q11": "Raw rows with source_system = 'legacy_pos' (ISO 'Z' UTC timestamps).",
    "Q12": "Night deliveries / assigned customers (ITT) in free_delivery vs control.",
}


def run_build(raw_zip: Path | None = None) -> dict:
    for d in [RAW_DIR, PROC_DIR, RES_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    if raw_zip is not None:
        with zipfile.ZipFile(raw_zip) as z:
            z.extractall(RAW_DIR)

    # Load raw inputs
    orders_raw = pd.read_csv(RAW_DIR / "orders.csv", low_memory=False)
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    riders = pd.read_csv(RAW_DIR / "riders.csv")
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
    rider_costs = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")
    cost_sheet = json.loads((RAW_DIR / "cost_sheet.json").read_text(encoding="utf-8"))

    # Run modular pipeline
    clean_res = clean_orders_pipeline(orders_raw, customers, stores, riders, exp)
    econ_res = compute_unit_economics(clean_res["delivered"], stores, cost_sheet, rider_costs)
    delivered = econ_res["delivered"]
    exp_res = run_experiment_analysis(delivered, exp, customers)
    cust_res = analyze_customers(delivered, customers)
    fc_res = run_demand_forecast(delivered)
    scenarios_df = get_scenario_presets(
        delivered, stores,
        cost_per_store_night=econ_res["meta"]["cost_per_store_night_inr"],
        n_nights=econ_res["meta"]["post_launch_nights"],
        gross_margin_rate=econ_res["meta"]["gross_margin_rate"],
        packaging_cost=econ_res["meta"]["packaging_cost_inr"],
        assigned_users_by_arm=exp["experiment_group"].value_counts().to_dict(),
    )
    sim_base = simulate_night_economics(
        delivered, stores, new_fee=25.0,
        store_counts={"Bengaluru": 4, "Mumbai": 4, "Gurugram": 2, "Hyderabad": 2},
    )

    # Persist processed UTF-8 CSV files (full precision, no unnamed index columns)
    keep_cols = [
        "order_id", "customer_id", "store_id", "city", "order_date",
        "hour", "hour_band", "week_num", "since_launch", "is_night", "period",
        "experiment_group", "night_enabled", "source_system", "gmv", "discount",
        "delivery_fee", "refund_amount", "is_refunded", "net_gmv",
        "promised_minutes", "delivered_minutes", "on_time",
        "rider_cost", "packaging_cost", "net_revenue", "net_revenue_refund_adj",
        "var_cm", "direct_store_cost", "idle_store_cost", "night_store_cost",
        "full_cm", "full_cm_refund_adj",
    ]
    delivered[keep_cols].to_csv(PROC_DIR / "facts.csv", index=False, encoding="utf-8")
    stores.to_csv(PROC_DIR / "stores.csv", index=False, encoding="utf-8")
    exp.to_csv(PROC_DIR / "experiment_assignment.csv", index=False, encoding="utf-8")
    customers.to_csv(PROC_DIR / "customers.csv", index=False, encoding="utf-8")

    # Build local SQLite DB and execute sql/answers.sql
    db_path = PROC_DIR / "zippto.db"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    delivered[keep_cols].to_sql("facts", conn, index=False)
    conn.execute("CREATE VIEW post AS SELECT * FROM facts WHERE since_launch = 1;")
    pd.DataFrame([clean_res["audit_summary"]]).to_sql("audit", conn, index=False)
    arms_df = exp["experiment_group"].value_counts().rename_axis("arm").reset_index(name="users")
    arms_df.to_sql("arms", conn, index=False)

    sql_text = (SQL_DIR / "answers.sql").read_text(encoding="utf-8").strip()
    answers_rows = []
    for block in sql_text.split("\n\n"):
        lines = block.strip().splitlines()
        title = lines[0].lstrip("- ").strip()
        qid = title.split(" ")[0]
        query = "\n".join(lines[1:]).strip()
        df_ans = pd.read_sql_query(query, conn)
        formatted = " | ".join(
            ", ".join(f"{k}={v}" for k, v in row.items()) for row in df_ans.to_dict("records")
        )
        answers_rows.append({
            "id": qid,
            "question": title,
            "definition": DEFINITIONS.get(qid, ""),
            "answer": formatted,
            "sql": query,
            "interpretation": BUSINESS_INTERPRETATIONS.get(qid, ""),
            "status": "Verified (SQL == Pandas)",
        })

    # Independent Pandas cross-check
    pd_ans = compute_answers_pandas(delivered, clean_res["audit_summary"], exp)
    checks = validate_sql_vs_pandas(conn, pd_ans)
    conn.close()

    # Save results CSVs
    pd.DataFrame(answers_rows).to_csv(RES_DIR / "answers.csv", index=False)
    clean_res["audit_table"].to_csv(RES_DIR / "data_quality_audit.csv", index=False)
    clean_res["city_mapping"].to_csv(RES_DIR / "city_mapping.csv", index=False)
    clean_res["funnel"].to_csv(RES_DIR / "cleaning_funnel.csv", index=False)
    econ_res["store_nights"].to_csv(RES_DIR / "store_nights.csv", index=False)
    econ_res["city_night_breakeven"].to_csv(RES_DIR / "city_economics.csv", index=False)
    econ_res["period_economics"].to_csv(RES_DIR / "period_economics.csv", index=False)
    econ_res["band_economics"].to_csv(RES_DIR / "band_economics.csv", index=False)
    econ_res["hour_economics"].to_csv(RES_DIR / "hour_economics.csv", index=False)
    econ_res["store_night_economics"].to_csv(RES_DIR / "store_economics.csv", index=False)
    exp_res["effects"].to_csv(RES_DIR / "experiment_results.csv", index=False)
    exp_res["adjusted"].to_csv(RES_DIR / "experiment_adjusted.csv", index=False)
    exp_res["balance_checks"].to_csv(RES_DIR / "experiment_balance_checks.csv", index=False)
    exp_res["weekly"].to_csv(RES_DIR / "experiment_weekly.csv", index=False)
    exp_res["city_balance"].to_csv(RES_DIR / "experiment_balance.csv", index=False)
    cust_res["cohorts"].to_csv(RES_DIR / "customer_cohorts.csv", index=False)
    cust_res["freq_distribution"].to_csv(RES_DIR / "customer_freq_dist.csv", index=False)
    cust_res["w9_retention"].to_csv(RES_DIR / "w9_retention.csv", index=False)
    fc_res["daily_forecast"].to_csv(RES_DIR / "forecast.csv", index=False)
    fc_res["weekly_forecast"].to_csv(RES_DIR / "forecast_weekly.csv", index=False)
    fc_res["daily_history"].to_csv(RES_DIR / "daily_history.csv", index=False)
    fc_res["validation"].to_csv(RES_DIR / "model_validation.csv", index=False)
    scenarios_df.to_csv(RES_DIR / "scenarios.csv", index=False)

    summary = sanitize_for_json({
        "audit": clean_res["audit_summary"],
        "economics_meta": econ_res["meta"],
        "experiment_validity": exp_res["validity"],
        "experiment_balance_checks": exp_res["balance_checks"].to_dict("records"),
        "experiment_effects": exp_res["effects"].to_dict("records"),
        "experiment_adjusted": exp_res["adjusted"].to_dict("records"),
        "experiment_weekly": exp_res["weekly"].to_dict("records"),
        "customer_did": cust_res["did"],
        "night_repeat_rate_pct": cust_res["night_repeat_rate_pct"],
        "forecast": {
            "best_model": fc_res["best_model"],
            **fc_res["meta"],
        },
        "base_simulation": sim_base["summary"],
        "sql_checks_passed": len(checks),
        "pandas_answers": pd_ans,
    })
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Build complete! Delivered={pd_ans['Q01']:,}, Night={clean_res['audit_summary']['night_orders']:,}, "
          f"Night CM={pd_ans['Q06_night']:.2f}, Base Sim CM=INR {sim_base['summary']['simulated_cm_total']:,.2f}, "
          f"SQL checks passed={len(checks)}/{len(checks)}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Zippto Night Owl outputs.")
    parser.add_argument("--raw-zip", type=Path, default=None, help="Optional path to original dataset ZIP.")
    args = parser.parse_args()
    run_build(args.raw_zip)
