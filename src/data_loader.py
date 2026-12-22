"""Centralized CSV data loading with explicit dtypes, safe boolean parsing, and validation.

Processed datasets are stored in standard UTF-8 CSV format for portability,
readability, and straightforward inspection. Explicit schema handling and
Streamlit caching preserve data integrity and reduce repeated loading overhead.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"

FACTS_BOOL_COLS = ["since_launch", "is_night", "night_enabled", "is_refunded", "on_time"]
FACTS_STR_COLS = ["order_id", "customer_id", "store_id", "city", "hour_band", "period", "experiment_group", "source_system"]
FACTS_INT_COLS = ["hour", "week_num", "promised_minutes"]
FACTS_FLOAT_COLS = [
    "gmv", "discount", "delivery_fee", "refund_amount", "net_gmv", "delivered_minutes",
    "rider_cost", "packaging_cost", "net_revenue", "net_revenue_refund_adj",
    "var_cm", "direct_store_cost", "idle_store_cost", "night_store_cost",
    "full_cm", "full_cm_refund_adj",
]
FACTS_REQUIRED_COLS = [
    "order_id", "customer_id", "store_id", "city", "order_date",
    "hour", "hour_band", "week_num", "since_launch", "is_night", "period",
    "experiment_group", "night_enabled", "source_system",
    "gmv", "discount", "delivery_fee", "refund_amount", "is_refunded", "net_gmv",
    "promised_minutes", "delivered_minutes", "on_time",
    "rider_cost", "packaging_cost", "net_revenue", "net_revenue_refund_adj",
    "var_cm", "direct_store_cost", "idle_store_cost", "night_store_cost",
    "full_cm", "full_cm_refund_adj",
]

CUSTOMERS_REQUIRED_COLS = ["customer_id", "city", "signup_date"]
EXPERIMENT_REQUIRED_COLS = ["customer_id", "experiment_group", "assigned_at"]
STORES_REQUIRED_COLS = ["store_id", "city", "night_enabled"]


def _parse_bool_series(series: pd.Series, col_name: str) -> pd.Series:
    """Safely parse boolean values without treating string 'False' as True."""
    if pd.api.types.is_bool_dtype(series):
        return series
    mapping = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
    norm = series.astype(str).str.strip().str.lower()
    if not norm.isin(mapping.keys()).all():
        bad = sorted(set(norm[~norm.isin(mapping.keys())].unique().tolist()))[:5]
        raise ValueError(f"Invalid boolean value(s) in column '{col_name}': {bad}")
    return norm.map(mapping).astype(bool)


def _validate_df(df: pd.DataFrame, required_cols: Iterable[str], name: str) -> None:
    if any(str(c).startswith("Unnamed:") for c in df.columns):
        raise ValueError(f"Unexpected unnamed index column detected in {name}.")
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError(f"{name} loaded 0 rows.")


def get_file_mtime(path: Path) -> float:
    """Return file modification timestamp for cache invalidation."""
    return path.stat().st_mtime if path.exists() else 0.0


def load_facts(path: Path | None = None) -> pd.DataFrame:
    """Load processed delivered facts CSV (supports single CSV or partitioned folder)."""
    target = path or (PROC_DIR / "facts.csv")
    dtype_map = {c: "str" for c in FACTS_STR_COLS}
    if target.is_dir():
        parts = sorted(target.glob("*.csv"))
        if not parts:
            raise FileNotFoundError(f"No CSV partition files found in {target}")
        frames = [
            pd.read_csv(p, dtype=dtype_map, parse_dates=["order_date"], float_precision="round_trip", low_memory=False)
            for p in parts
        ]
        df = pd.concat(frames, ignore_index=True)
    else:
        if not target.exists():
            raise FileNotFoundError(f"Missing processed facts CSV: {target}")
        df = pd.read_csv(target, dtype=dtype_map, parse_dates=["order_date"], float_precision="round_trip", low_memory=False)

    _validate_df(df, FACTS_REQUIRED_COLS, "facts.csv")
    for c in FACTS_BOOL_COLS:
        df[c] = _parse_bool_series(df[c], c)
    for c in FACTS_INT_COLS:
        df[c] = df[c].astype("int64")
    for c in FACTS_FLOAT_COLS:
        df[c] = df[c].astype("float64")
    return df[FACTS_REQUIRED_COLS]


def load_customers(path: Path | None = None) -> pd.DataFrame:
    """Load processed customers CSV."""
    target = path or (PROC_DIR / "customers.csv")
    if not target.exists():
        raise FileNotFoundError(f"Missing customers CSV: {target}")
    df = pd.read_csv(target, dtype={"customer_id": "str", "city": "str", "signup_date": "str"}, low_memory=False)
    _validate_df(df, CUSTOMERS_REQUIRED_COLS, "customers.csv")
    return df[CUSTOMERS_REQUIRED_COLS]


def load_experiment_assignment(path: Path | None = None) -> pd.DataFrame:
    """Load processed experiment assignment CSV."""
    target = path or (PROC_DIR / "experiment_assignment.csv")
    if not target.exists():
        raise FileNotFoundError(f"Missing experiment assignment CSV: {target}")
    df = pd.read_csv(target, dtype={"customer_id": "str", "experiment_group": "str", "assigned_at": "str"}, low_memory=False)
    _validate_df(df, EXPERIMENT_REQUIRED_COLS, "experiment_assignment.csv")
    return df[EXPERIMENT_REQUIRED_COLS]


def load_stores(path: Path | None = None) -> pd.DataFrame:
    """Load processed stores CSV."""
    target = path or (PROC_DIR / "stores.csv")
    if not target.exists():
        raise FileNotFoundError(f"Missing stores CSV: {target}")
    df = pd.read_csv(target, dtype={"store_id": "str", "city": "str"}, low_memory=False)
    _validate_df(df, STORES_REQUIRED_COLS, "stores.csv")
    df["night_enabled"] = _parse_bool_series(df["night_enabled"], "night_enabled")
    return df[STORES_REQUIRED_COLS]
