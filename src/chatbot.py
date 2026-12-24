"""Deterministic Ask-the-Data analytics engine (offline, zero API keys).

Fixes covered:
- Multi-week experiment queries (cumulative orders/assigned users across requested week range).
- Multi-week-range and individual-week comparisons (never collapses two ranges into one).
- Dataset-aware unknown city validation (no hardcoded unsupported-city list).
- Explicit hour & 12h/24h time validation with Day/Night conflict detection.
- City-specific experiment metrics using pre-treatment customers.csv + experiment_assignment.csv.
- Consistent machine-readable fields: metric, value, unit, scope, filters_used, calculation,
  source_ref, table, ranking, comparison, text, mode.
"""
from __future__ import annotations

import difflib
import math
import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import load_customers, load_experiment_assignment
from src.experiment import format_p_value, safe_relative_lift
from src.simulator import simulate_night_economics

ROOT = Path(__file__).resolve().parents[1]

# Valid aliases for canonical cities (canonical cities are derived dynamically from stores)
CITY_ALIASES: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

# Non-location words that can follow prepositions like "in", "for", "compare", etc.
NON_CITY_WORDS = {
    "week", "weeks", "w", "month", "months", "day", "days", "night", "nights", "hour", "hours",
    "all", "both", "each", "every", "total", "overall", "this", "that", "these", "those", "the",
    "control", "treatment", "free", "paid", "delivery", "waiver", "arm", "group", "groups", "users",
    "customers", "buyers", "orders", "deliveries", "demand", "volume", "revenue", "gmv", "net",
    "gross", "aov", "discount", "discounts", "fee", "fees", "rider", "packaging", "store", "stores",
    "cost", "costs", "margin", "cm", "contribution", "variable", "full", "profit", "loss", "repeat",
    "refund", "refunds", "rate", "share", "conversion", "frequency", "lift", "effect", "novelty",
    "on", "time", "sla", "launch", "before", "after", "since", "pre", "post", "first", "last",
    "four", "eight", "next", "previous", "past", "dataset", "period", "range", "experiment", "data",
    "forecast", "city", "cities", "hour", "time", "morning", "afternoon", "evening", "midnight",
    "daytime", "nighttime", "both", "between", "from", "to", "through", "and", "vs", "versus",
    "average", "avg", "mean", "median", "sum", "count", "number", "percentage", "percent", "pct",
    "inr", "rs", "rupees", "highest", "lowest", "best", "worst", "most", "least", "weakest", "top",
    "bottom", "max", "min", "maximum", "minimum", "what", "which", "who", "when", "where", "why",
    "how", "did", "does", "are", "is", "was", "were", "have", "has", "had", "there", "here", "one",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "once", "twice",
    "comparison", "compare", "change", "diff", "difference", "growth", "decline", "drop", "increase",
    "decrease", "down", "up", "more", "less", "than", "with", "without", "across", "during", "over",
    "under", "into", "around", "about", "only", "any", "some", "many", "much", "no", "not", "by",
    "per", "of", "at", "for", "in", "as", "an", "a", "it", "its", "our", "my", "me", "us", "you",
    "overall", "combined", "cumulative", "break", "even", "breakeven", "be", "user", "assigned",
    "eligible", "active", "inactive", "non", "zero", "positive", "negative", "money", "profitability",
    "am", "pm", "ist", "utc", "duplicates", "duplicate", "dups", "rows", "records", "table", "query",
    "sql", "model", "metric", "metrics", "scenario", "scenarios", "base", "conservative", "optimistic",
    "sensitivity", "holding", "closed", "open", "remaining", "transferred", "lost", "refunded",
    "delivered", "cancelled", "test", "qa", "promo", "basket", "baskets", "spend", "price", "pricing",
    "joke", "bananas", "weather", "hello", "hi", "hey", "help", "thanks", "thank", "please", "tell",
    "show", "give", "find", "list", "rank", "ranking", "explain", "calculate", "compute", "check",
    "happens", "becomes", "become", "set", "if", "when", "while", "because", "due", "also", "then",
    "same", "different", "other", "another", "current", "baseline", "actual", "expected", "predicted",
    "projected", "simulated", "simulation", "forecasted", "value", "values", "result", "results",
}


def _load_master_tables() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load customers.csv & experiment_assignment.csv when not passed explicitly."""
    c_path = ROOT / "data" / "processed" / "customers.csv"
    e_path = ROOT / "data" / "processed" / "experiment_assignment.csv"
    cust = load_customers(c_path) if c_path.exists() else None
    exp = load_experiment_assignment(e_path) if e_path.exists() else None
    return cust, exp


def _build_city_lookup(stores: pd.DataFrame) -> tuple[set[str], dict[str, str]]:
    """Dynamically derive canonical cities from stores master + valid aliases."""
    canon_cities = set(stores["city"].dropna().astype(str).unique().tolist())
    lookup = {c.lower(): c for c in canon_cities}
    for alias, canon in CITY_ALIASES.items():
        if canon in canon_cities:
            lookup[alias] = canon
    return canon_cities, lookup


def _extract_cities(ql: str, lookup: dict[str, str]) -> list[str]:
    found: list[str] = []
    for alias, canon in lookup.items():
        if re.search(rf"\b{re.escape(alias)}\b", ql) and canon not in found:
            found.append(canon)
    return found


def _detect_unknown_cities(raw_q: str, ql: str, canon_cities: set[str], lookup: dict[str, str]) -> list[dict[str, Any]]:
    """Dataset-aware detector for explicitly named unsupported locations (no hardcoded blacklist)."""
    candidates: list[str] = []

    # 1. Prepositional phrases: "in Surat", "for Ahmedabad", "of Jaipur"
    for m in re.finditer(r"\b(?:in|for|across|from|of)\s+([a-zA-Z]{3,})\b", raw_q):
        candidates.append(m.group(1))

    # 2. Possessive: "Surat's", "Jaipur's"
    for m in re.finditer(r"\b([a-zA-Z]{3,})'s\b", raw_q):
        candidates.append(m.group(1))

    # 3. Compare X and Y / X vs Y
    for m in re.finditer(r"\bcompare\s+([a-zA-Z]{3,})\s+(?:and|vs\.?|versus|with)\s+([a-zA-Z]{3,})\b", raw_q, flags=re.I):
        candidates.extend([m.group(1), m.group(2)])

    # 4. Capitalized non-initial tokens (strong signal for proper-noun city names like "London", "Xylopolis")
    tokens = re.findall(r"\b[A-Za-z][a-z]{2,}\b", raw_q)
    for i, tok in enumerate(tokens):
        if i > 0 and tok[0].isupper():
            candidates.append(tok)

    unknowns: list[dict[str, Any]] = []
    seen: set[str] = set()
    known_lower = set(lookup.keys())
    all_suggest = sorted(canon_cities | set(CITY_ALIASES.keys()))

    for cand in candidates:
        cl = cand.lower()
        if cl in seen or cl in known_lower or cl in NON_CITY_WORDS:
            continue
        if re.match(r"^s[a-z]{3}\d{2}$", cl) or re.match(r"^w\d+$", cl):
            continue
        # Only flag if it came from a strong location context or is clearly a proper noun
        seen.add(cl)
        suggestions = difflib.get_close_matches(cl, all_suggest, n=2, cutoff=0.72)
        canon_sug = sorted({lookup.get(s, s.title()) for s in suggestions})
        unknowns.append({"name": cand.title() if cand.islower() else cand, "suggestions": canon_sug})
    return unknowns


def _extract_store(ql: str, stores: pd.DataFrame) -> tuple[str | None, str | None]:
    m = re.search(r"\b(s[a-z]{3}\d{2})\b", ql)
    if not m:
        return None, None
    sid = m.group(1).upper()
    if sid in set(stores["store_id"]):
        return sid, None
    return None, sid


def _extract_week_periods(ql: str) -> list[tuple[int, int]]:
    """Extract all distinct week ranges and individual weeks in order (without collapsing two ranges!)."""
    # Natural-language aliases for "first four post-launch weeks" and "last four"
    if re.search(r"\bfirst\s+(?:four|4)\s+(?:post[- ]launch\s+)?weeks?\b", ql) and re.search(r"\blast\s+(?:four|4)\b", ql):
        return [(9, 12), (13, 16)]

    periods: list[tuple[int, int]] = []
    occupied: list[tuple[int, int]] = []

    # 1. Explicit ranges: "weeks 9-12", "W9–W12", "week 13 to week 16", "weeks 10 through 14", "W9—W12"
    range_pat = re.compile(
        r"\b(?:weeks?|w)\s*(\d{1,2})\s*(?:[-–—]|to|through)\s*(?:weeks?|w)?\s*(\d{1,2})\b"
    )
    for m in range_pat.finditer(ql):
        periods.append((int(m.group(1)), int(m.group(2))))
        occupied.append((m.start(), m.end()))

    # 2. Shorthand second range after "and"/"vs": e.g. "weeks 9-12 and 13-16"
    short_range_pat = re.compile(r"\b(?:and|vs\.?|versus|with)\s+(\d{1,2})\s*[-–—]\s*(\d{1,2})\b")
    for m in short_range_pat.finditer(ql):
        span = (m.start(1), m.end(2))
        if not any(s <= span[0] and span[1] <= e for s, e in occupied):
            periods.append((int(m.group(1)), int(m.group(2))))
            occupied.append(span)

    # 3. Single weeks not already inside a matched range: "week 9", "W16"
    single_pat = re.compile(r"\b(?:weeks?|w)\s*(\d{1,2})\b")
    for m in single_pat.finditer(ql):
        if any(s <= m.start() and m.end() <= e for s, e in occupied):
            continue
        w = int(m.group(1))
        periods.append((w, w))
        occupied.append((m.start(), m.end()))

    # Sort by original occurrence if needed — already roughly ordered; preserve uniqueness
    return periods


def _parse_hour_filter(ql: str) -> tuple[list[int] | None, str | None, str | None]:
    """Parse and strictly validate hour / 12h / 24h time expressions.

    Returns (allowed_hours_list_or_None, label_or_None, error_message_or_None).
    """
    # 1. Invalid negative hour: "hour -1"
    m_neg = re.search(r"\bhour\s*(-\d+)\b", ql)
    if m_neg:
        return None, None, f"Invalid hour ({m_neg.group(1)}). Please select an hour between 00:00 and 23:59."

    # 2. Invalid HH:MM formats (e.g., 28:00, 12:75)
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b", ql):
        hh, mm = int(m.group(1)), int(m.group(2))
        # Allow 24:00 only as range end (handled below)
        if hh == 24 and mm == 0 and re.search(r"[-–—to]\s*24:00", ql):
            continue
        if hh < 0 or hh > 23 or mm < 0 or mm > 59:
            return None, None, f"Invalid hour ({m.group(0)}). Please select an hour between 00:00 and 23:59."

    # 3. Invalid 12-hour times (e.g., 13 AM, 0 PM)
    for m in re.finditer(r"\b(\d{1,2})\s*(am|pm)\b", ql):
        hh = int(m.group(1))
        if hh < 1 or hh > 12:
            return None, None, f"Invalid 12-hour time ({m.group(0)}). Hours with AM/PM must be between 1 and 12."

    # 4. Time range in HH:MM format: "00:00–04:00" or "00:00 to 04:00"
    m_tr = re.search(r"\b(\d{1,2}):(\d{2})\s*(?:[-–—]|to)\s*(\d{1,2}):(\d{2})\b", ql)
    if m_tr:
        h1, h2 = int(m_tr.group(1)), int(m_tr.group(3))
        if h1 < 0 or h1 > 23 or h2 < 0 or h2 > 24 or h1 >= h2:
            return None, None, f"Invalid hour range ({m_tr.group(0)}). Start must be before end within 00:00–24:00."
        return list(range(h1, h2)), f"{h1:02d}:00–{h2:02d}:00", None

    # 5. Range in 12-hour format: "between 1 AM and 3 AM"
    m_12r = re.search(r"\bbetween\s+(\d{1,2})\s*(am|pm)\s+and\s+(\d{1,2})\s*(am|pm)\b", ql)
    if m_12r:
        def _to24(h: int, ap: str) -> int:
            if ap == "am":
                return 0 if h == 12 else h
            return 12 if h == 12 else h + 12
        h1 = _to24(int(m_12r.group(1)), m_12r.group(2))
        h2 = _to24(int(m_12r.group(3)), m_12r.group(4))
        if h1 >= h2:
            return None, None, f"Invalid hour range ({m_12r.group(0)}). Start hour must precede end hour."
        return list(range(h1, h2)), f"{h1:02d}:00–{h2:02d}:00", None

    # 6. Explicit "hour N"
    m_h = re.search(r"\bhour\s*(\d{1,3})\b", ql)
    if m_h:
        h = int(m_h.group(1))
        if h < 0 or h > 23:
            return None, None, f"Invalid hour ({h}). Please select an hour between 00:00 and 23:59."
        return [h], f"Hour {h} ({h:02d}:00–{h:02d}:59 IST)", None

    # 7. Single 12-hour time: "2 AM", "2 PM", "12 AM", "12 PM"
    m_12 = re.search(r"\b(\d{1,2})\s*(am|pm)\b", ql)
    if m_12:
        h, ap = int(m_12.group(1)), m_12.group(2)
        h24 = (0 if h == 12 else h) if ap == "am" else (12 if h == 12 else h + 12)
        return [h24], f"Hour {h24} ({h} {ap.upper()} IST)", None

    # 8. Single HH:MM time: "00:00", "03:00"
    m_24 = re.search(r"\b(\d{1,2}):(\d{2})\b", ql)
    if m_24:
        h = int(m_24.group(1))
        return [h], f"Hour {h} ({m_24.group(0)} IST)", None

    return None, None, None


def _extract_period(ql: str) -> str | None:
    has_night = bool(re.search(r"\bnight(?:time)?\b|\bmidnight\b|\blate[- ]night\b", ql))
    has_day = bool(re.search(r"\bday(?:time)?\b", ql))
    if has_night and not has_day:
        return "Night"
    if has_day and not has_night:
        return "Day"
    return None


def _extract_arm(ql: str) -> str | None:
    has_t = bool(re.search(r"\bfree[- ]delivery\b|\btreatment\b|\bfree arm\b|\bwaiver\b", ql))
    has_c = bool(re.search(r"\bcontrol\b|\bpaid(?: delivery| arm)?\b", ql))
    if has_t and not has_c:
        return "free_delivery"
    if has_c and not has_t:
        return "control"
    return None


def _extract_explicit_scope(ql: str) -> str | None:
    if re.search(r"\b(?:before launch|pre[- ]launch|prelaunch)\b", ql):
        return "pre"
    if re.search(r"\b(?:all 16|all weeks|entire dataset|full dataset|overall dataset|over 16 weeks|16 weeks)\b", ql):
        return "all"
    if re.search(r"\b(?:since launch|after launch|post[- ]launch)\b", ql):
        return "post"
    return None


def _extract_metric(ql: str) -> str | None:
    patterns: list[tuple[str, str]] = [
        ("night_share", r"\bnight\s*share\b|\bshare\s*of\s*(?:orders\s*)?(?:that are\s*)?night\b"),
        ("refund_rate", r"\brefund\s*rate\b|\brefund(?:ed)?\s*%\b|\brefunds?\b"),
        ("repeat_rate", r"\brepeat\s*rate\b|\brepeat\b|\bmore than once\b|\b2\+\s*orders\b"),
        ("on_time_pct", r"\bon[- ]time\b|\bsla\b|\bwithin promise\b|\bpromised\b"),
        ("net_gmv", r"\bnet\s*gmv\b"),
        ("aov", r"\baov\b|\baverage order value\b|\bbasket size\b|\bavg order\b"),
        ("gross_gmv", r"\bgross\s*gmv\b|\bgmv\b"),
        ("discount", r"\bdiscounts?\b|\bpromo\b"),
        ("delivery_fee", r"\bdelivery\s*fees?\b|\bfees?\b"),
        ("rider_cost", r"\brider\s*costs?\b"),
        ("packaging_cost", r"\bpackaging\s*costs?\b|\bpack\s*costs?\b"),
        ("store_cost", r"\bstore\s*costs?\b|\bfixed\s*costs?\b|\bshift\s*costs?\b"),
        ("var_cm_user", r"\bvariable\s*(?:cm|margin|contribution)\s*(?:per|/)\s*(?:assigned\s*)?user\b"),
        ("full_cm_user", r"\b(?:full\s*)?(?:cm|margin|contribution)\s*(?:per|/)\s*(?:assigned\s*)?user\b"),
        ("var_cm", r"\bvariable\s*(?:cm|margin|contribution)\b"),
        ("total_cm", r"\btotal\s*(?:night\s*|day\s*)?(?:cm|margin|contribution|loss|profit)\b"),
        ("cm_per_order", r"\b(?:cm|margin|contribution|loss|losing|profit|profitable|profitability|money\s*per\s*(?:night\s*)?order)\b"),
        ("conversion", r"\bconversion\b|\bconvert\b"),
        ("frequency", r"\bfrequency\b|\borders?\s*(?:per|/)\s*(?:assigned\s*)?user\b"),
        ("customers", r"\bunique\s*customers?\b|\bnight\s*users?\b|\bcustomers?\b|\bbuyers?\b"),
        ("orders", r"\borders?\b|\bdeliveries\b|\bdemand\b|\bvolume\b"),
    ]
    for metric, pat in patterns:
        if re.search(pat, ql):
            return metric
    return None


def _compute_metric(frame: pd.DataFrame, metric: str) -> tuple[float | None, str, str, str]:
    n = len(frame)
    if n == 0:
        return None, "", "N/A", "No matching rows."
    gmv_sum = float(frame["gmv"].sum())
    if metric == "orders":
        return float(n), "orders", f"{n:,}", "COUNT(delivered orders)"
    if metric == "gross_gmv":
        return gmv_sum, "INR", f"₹{gmv_sum:,.2f}", "SUM(gmv)"
    if metric == "net_gmv":
        v = float(frame["net_gmv"].sum())
        return v, "INR", f"₹{v:,.2f}", "SUM(gmv - refund_amount)"
    if metric == "aov":
        v = float(frame["gmv"].mean())
        return v, "INR", f"₹{v:,.2f}", "SUM(gmv) / COUNT(delivered orders)"
    if metric == "discount":
        v = float(frame["discount"].sum())
        return v, "INR", f"₹{v:,.2f}", "SUM(discount)"
    if metric == "delivery_fee":
        v = float(frame["delivery_fee"].mean())
        return v, "INR", f"₹{v:,.2f}", "AVG(delivery_fee)"
    if metric == "rider_cost":
        v = float(frame["rider_cost"].sum())
        return v, "INR", f"₹{v:,.2f}", "SUM(rider_cost)"
    if metric == "packaging_cost":
        v = float(frame["packaging_cost"].sum())
        return v, "INR", f"₹{v:,.2f}", "SUM(packaging_cost)"
    if metric == "store_cost":
        v = float(frame["night_store_cost"].sum())
        return v, "INR", f"₹{v:,.2f}", "SUM(night_store_cost)"
    if metric == "total_cm":
        v = float(frame["full_cm"].sum())
        return v, "INR", f"₹{v:,.2f}", "SUM(full_cm)"
    if metric == "cm_per_order":
        v = float(frame["full_cm"].mean())
        return v, "INR", f"₹{v:,.2f}", "AVG(full_cm)"
    if metric == "var_cm":
        v = float(frame["var_cm"].mean())
        return v, "INR", f"₹{v:,.2f}", "AVG(var_cm)"
    if metric == "on_time_pct":
        v = float(100.0 * frame["on_time"].mean())
        return v, "%", f"{v:.2f}%", "100 * AVG(delivered_minutes <= promised_minutes)"
    if metric == "refund_rate":
        if gmv_sum <= 0:
            return None, "%", "N/A", "Zero GMV denominator."
        v = float(100.0 * frame["refund_amount"].sum() / gmv_sum)
        return v, "%", f"{v:.2f}%", "100 * SUM(refund_amount) / SUM(gmv)"
    if metric == "repeat_rate":
        freq = frame.groupby("customer_id").size()
        if len(freq) == 0:
            return None, "%", "N/A", "Zero active customers."
        v = float(100.0 * (freq >= 2).mean())
        return v, "%", f"{v:.2f}%", f"100 * ({int((freq >= 2).sum()):,} / {len(freq):,} customers with >= 2 orders)"
    if metric == "night_share":
        v = float(100.0 * frame["is_night"].mean())
        return v, "%", f"{v:.2f}%", "100 * AVG(is_night)"
    if metric == "customers":
        c = int(frame["customer_id"].nunique())
        return float(c), "customers", f"{c:,}", "COUNT(DISTINCT customer_id)"
    return None, "", "N/A", "Metric requires assigned population."


def _agg_table(df: pd.DataFrame, group_col: str, metric: str) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(group_col, observed=True):
        val, unit, fmt, _ = _compute_metric(g, metric)
        rows.append({group_col: k, "value": val, "unit": unit, "formatted": fmt, "orders": int(len(g))})
    return pd.DataFrame(rows)


def _extract_fee_sim(ql: str) -> float | None:
    m = re.search(r"(?:fee|₹|inr|rs\.?)\s*(?:at|becomes|is|to|=|of)?\s*(?:₹|inr|rs\.?)?\s*(\d+(?:\.\d+)?)", ql)
    if m:
        val = float(m.group(1))
        if 0 <= val <= 100:
            return val
    return None


def _extract_demand_pct(ql: str) -> float | None:
    m = re.search(r"demand\s*(?:down|drop|falls?|declines?|decreases?)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%", ql)
    if m:
        return -float(m.group(1))
    m2 = re.search(r"demand\s*(?:up|rise|increases?|grows?)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%", ql)
    if m2:
        return float(m2.group(1))
    return None


def _apply_filters(
    delivered: pd.DataFrame,
    scope: str,
    week_range: tuple[int, int] | None,
    cities: list[str],
    store_id: str | None,
    hours: list[int] | None,
    period: str | None,
    arm: str | None,
) -> pd.DataFrame:
    sub = delivered.copy()
    if week_range is not None:
        sub = sub[sub["week_num"].between(week_range[0], week_range[1])]
    elif scope == "pre":
        sub = sub[~sub["since_launch"]]
    elif scope == "post":
        sub = sub[sub["since_launch"]]

    if cities:
        sub = sub[sub["city"].isin(cities)]
    if store_id:
        sub = sub[sub["store_id"].eq(store_id)]
    if hours is not None:
        sub = sub[sub["hour"].isin(hours)]
    if period:
        sub = sub[sub["period"].eq(period)]
    if arm:
        sub = sub[sub["experiment_group"].eq(arm)]
    return sub


def _compute_experiment_slice(
    delivered: pd.DataFrame,
    customers: pd.DataFrame,
    exp: pd.DataFrame,
    week_range: tuple[int, int] = (9, 16),
    cities: list[str] | None = None,
    period: str = "Night",
) -> dict[str, Any]:
    """Compute exact customer-level experiment metrics for ANY week range & city subset."""
    users = exp.merge(customers[["customer_id", "city"]], on="customer_id", how="left")
    if cities:
        users = users[users["city"].isin(cities)]
    users = users.set_index("customer_id")
    is_t = users["experiment_group"].eq("free_delivery").to_numpy()
    is_c = ~is_t

    orders = delivered[
        delivered["week_num"].between(week_range[0], week_range[1])
        & delivered["period"].eq(period)
    ]
    if cities:
        orders = orders[orders["city"].isin(cities)]

    n_ord = orders.groupby("customer_id").size().reindex(users.index, fill_value=0).to_numpy(dtype=float)
    conv = (n_ord > 0).astype(float)
    full_cm = orders.groupby("customer_id")["full_cm"].sum().reindex(users.index, fill_value=0.0).to_numpy(dtype=float)
    var_cm = orders.groupby("customer_id")["var_cm"].sum().reindex(users.index, fill_value=0.0).to_numpy(dtype=float)
    gmv = orders.groupby("customer_id")["gmv"].sum().reindex(users.index, fill_value=0.0).to_numpy(dtype=float)

    n_c, n_t = int(is_c.sum()), int(is_t.sum())
    ord_c, ord_t = int(n_ord[is_c].sum()), int(n_ord[is_t].sum())
    freq_c, freq_t = float(n_ord[is_c].mean()), float(n_ord[is_t].mean())
    conv_c, conv_t = float(100.0 * conv[is_c].mean()), float(100.0 * conv[is_t].mean())
    aov_c = float(gmv[is_c].sum() / ord_c) if ord_c > 0 else None
    aov_t = float(gmv[is_t].sum() / ord_t) if ord_t > 0 else None
    cm_user_c, cm_user_t = float(full_cm[is_c].mean()), float(full_cm[is_t].mean())
    var_cm_user_c, var_cm_user_t = float(var_cm[is_c].mean()), float(var_cm[is_t].mean())

    # Welch t-test on cumulative orders/user
    diff_freq = freq_t - freq_c
    se_freq = float(math.sqrt(n_ord[is_c].var(ddof=1) / n_c + n_ord[is_t].var(ddof=1) / n_t))
    _, p_freq = stats.ttest_ind(n_ord[is_t], n_ord[is_c], equal_var=False)
    lift_freq = safe_relative_lift(freq_c, freq_t)

    return {
        "ctrl_users": n_c,
        "treat_users": n_t,
        "ctrl_orders": ord_c,
        "treat_orders": ord_t,
        "ctrl_freq": freq_c,
        "treat_freq": freq_t,
        "diff_freq": diff_freq,
        "ci_low_freq": diff_freq - 1.96 * se_freq,
        "ci_high_freq": diff_freq + 1.96 * se_freq,
        "p_freq": float(p_freq),
        "lift_freq_pct": lift_freq,
        "ctrl_conv_pct": conv_c,
        "treat_conv_pct": conv_t,
        "diff_conv_pp": conv_t - conv_c,
        "ctrl_aov": aov_c,
        "treat_aov": aov_t,
        "ctrl_cm_user": cm_user_c,
        "treat_cm_user": cm_user_t,
        "ctrl_var_cm_user": var_cm_user_c,
        "treat_var_cm_user": var_cm_user_t,
        "is_subgroup": bool(cities),
    }


def answer_query(
    question: str,
    delivered: pd.DataFrame,
    stores: pd.DataFrame,
    summary: dict[str, Any],
    forecast_df: pd.DataFrame | None = None,
    default_filters: dict[str, Any] | None = None,
    customers: pd.DataFrame | None = None,
    exp: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Answer analytics questions with full validation and machine-readable metadata."""
    q = question.strip()
    ql = re.sub(r"\s+", " ", q.lower())
    mode = "rule-based (deterministic, offline)"

    if customers is None or exp is None:
        c_def, e_def = _load_master_tables()
        customers = customers if customers is not None else c_def
        exp = exp if exp is not None else e_def

    def _resp(
        text: str,
        source_ref: str,
        metric: str | None = None,
        value: float | None = None,
        unit: str = "",
        scope: str = "post",
        filters_used: str = "Full verified dataset",
        calculation: str = "",
        table: pd.DataFrame | None = None,
        ranking: str | None = None,
        comparison: dict[str, Any] | None = None,
        dimensions: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "text": text,
            "metric": metric,
            "value": value,
            "unit": unit,
            "scope": scope,
            "filters_used": filters_used,
            "calculation": calculation,
            "source_ref": source_ref,
            "table": table,
            "ranking": ranking,
            "comparison": comparison,
            "dimensions": dimensions or [],
            "mode": mode,
        }

    if not q:
        return _resp("Please enter a question about Zippto Night Owl.", "none", scope="none")

    canon_cities, city_lookup = _build_city_lookup(stores)

    # 1. Dataset-aware unknown city validation (BEFORE any fallback!)
    unknown_cities = _detect_unknown_cities(q, ql, canon_cities, city_lookup)
    if unknown_cities:
        names = ", ".join(u["name"] for u in unknown_cities)
        sug_parts = [f" Did you mean **{', '.join(u['suggestions'])}**?" for u in unknown_cities if u["suggestions"]]
        return _resp(
            f"**{names}** is unavailable in the Zippto Night Owl dataset.{''.join(sug_parts)} "
            f"Supported cities: **{', '.join(sorted(canon_cities))}**.",
            "unsupported_city", scope="none",
        )

    store_id, bad_store = _extract_store(ql, stores)
    if bad_store is not None:
        return _resp(f"Store **{bad_store}** does not exist in the store master.", "unsupported_store", scope="none")

    # 2. Explicit hour & time-of-day validation
    hours, hour_label, hour_err = _parse_hour_filter(ql)
    if hour_err:
        return _resp(hour_err, "invalid_hour", scope="invalid")

    period = _extract_period(ql)
    if hours is not None and period is not None:
        if period == "Night" and any(h >= 4 for h in hours):
            return _resp(
                f"**Conflicting filters:** {hour_label} is outside the official Night delivery window (00:00–03:59 IST).",
                "conflicting_filters", scope="conflict",
            )
        if period == "Day" and all(h < 4 for h in hours):
            return _resp(
                f"**Conflicting filters:** {hour_label} falls inside the official Night delivery window (00:00–03:59 IST), not Day.",
                "conflicting_filters", scope="conflict",
            )

    cities = _extract_cities(ql, city_lookup)
    week_periods = _extract_week_periods(ql)
    week_range = week_periods[0] if len(week_periods) == 1 else None
    arm = _extract_arm(ql)
    explicit_scope = _extract_explicit_scope(ql)
    metric = _extract_metric(ql)

    # Validate week numbers
    for wlo, whi in week_periods:
        if wlo < 1 or whi > 20 or wlo > whi:
            return _resp(
                f"Invalid week range (**W{wlo}–W{whi}**). Historical data covers **W1–W16**; forecasts cover **W17–W20**.",
                "invalid_week", scope="invalid",
            )

    # Ambiguous "week X since launch" where X < 9
    if week_range is not None and explicit_scope == "post" and week_range[0] < 9:
        return _resp(
            f"**Ambiguous time filter:** 'Week {week_range[0]} since launch' could mean calendar **Week {week_range[0]}** "
            f"(pre-launch) or the **Nth week after launch (Week {8 + week_range[0]})**. Please clarify.",
            "ambiguous_filter", scope="ambiguous",
        )
    if week_range is not None and explicit_scope == "pre" and week_range[0] >= 9:
        return _resp(
            f"**Contradictory filters:** Week {week_range[0]} is post-launch, which conflicts with 'before launch' (Weeks 1–8).",
            "conflicting_filters", scope="conflict",
        )
    if week_range is not None and week_range[0] >= 17 and not re.search(r"\bforecast\b|\bpredict\b", ql):
        return _resp(
            f"**No historical data for Week {week_range[0]}** — dataset history ends at Week 16 (22 Nov 2026). "
            "Weeks 17–20 are available only as **forecasts**.",
            "future_week", scope="forecast",
        )

    # Resolve time scope precedence
    if week_range is not None:
        scope = "week_range"
    elif explicit_scope is not None:
        scope = explicit_scope
    elif default_filters and default_filters.get("scope") in ("pre", "post", "all"):
        scope = default_filters["scope"]
    else:
        scope = "post"

    if default_filters:
        if not cities and default_filters.get("cities"):
            cities = list(default_filters["cities"])
        if period is None and default_filters.get("period") in ("Night", "Day"):
            period = default_filters["period"]

    scope_label = (
        (f"W{week_range[0]}" if week_range[0] == week_range[1] else f"W{week_range[0]}–W{week_range[1]}")
        if week_range is not None
        else {"pre": "Pre-launch (W1–W8)", "post": "Since launch (W9–W16)", "all": "All 16 weeks (W1–W16)"}[scope]
    )
    flt_desc = " · ".join(filter(None, [
        scope_label,
        ", ".join(cities) if cities else "All cities",
        store_id or "",
        hour_label or "",
        period or "Day + Night",
        arm or "",
    ]))

    # 3. Data quality audit intents
    if re.search(r"\bduplicates?\b|\bdups?\b", ql):
        a = summary["audit"]
        return _resp(
            f"**{a['duplicates']:,}** duplicate `order_id` rows were removed (`{a['exact_duplicates']:,}` exact copies + "
            f"`{a['duplicates'] - a['exact_duplicates']:,}` near-duplicates).",
            "results/data_quality_audit.csv (Q10)", metric="duplicates_removed", value=float(a["duplicates"]),
            unit="rows", scope="raw_audit", calculation="raw_rows - COUNT(DISTINCT order_id)",
        )
    if re.search(r"\butc\b|\btimezone\b|\btime zone\b", ql):
        a = summary["audit"]
        return _resp(
            f"**{a['utc']:,}** raw rows (`source_system = 'legacy_pos'`) are stamped in UTC. "
            f"Converting UTC→IST changes the Day/Night band for **{a['utc_changed_band_all']:,}** raw rows "
            f"(**{a['utc_changed_band_delivered']:,}** cleaned delivered orders).",
            "results/data_quality_audit.csv (Q11)", metric="utc_raw_rows", value=float(a["utc"]),
            unit="rows", scope="raw_audit", calculation="COUNT(*) WHERE source_system = 'legacy_pos'",
        )

    # 4. Forecast intent
    if re.search(r"\bforecast\b|\bnext\s*(?:4|four)\s*weeks?\b|\bpredict\b", ql) or (week_range is not None and week_range[0] >= 17):
        if forecast_df is not None and len(forecast_df) > 0:
            wk_df = forecast_df.groupby(["week_num", "week_label"], as_index=False)["orders"].sum()
            if week_range is not None and week_range[0] >= 17:
                wk_df = wk_df[wk_df["week_num"].between(*week_range)]
            total = float(wk_df["orders"].sum())
            parts = ", ".join(f"{r.week_label}: **{r.orders:,.0f}**" for r in wk_df.itertuples())
            return _resp(
                f"**Forecast Night Demand ({wk_df['week_label'].iloc[0]}–{wk_df['week_label'].iloc[-1]}):** "
                f"**{total:,.0f}** orders ({parts}) using `{summary['forecast']['best_model']}`.",
                "results/forecast.csv", metric="forecast_orders", value=total, unit="orders",
                scope="forecast", filters_used="All 4 cities, Night, forecast horizon",
                calculation=f"4-origin rolling validated model: {summary['forecast']['best_model']}", table=wk_df.round(1),
            )

    # 5. Multi-period comparison (TWO distinct week ranges OR before-vs-after launch!)
    is_compare = bool(re.search(r"\bcompare\b|\bvs\.?\b|\bversus\b|\band\b|\bwith\b", ql))
    if len(week_periods) >= 2 and is_compare and not re.search(r"\bexperiment\b|\blift\b", ql):
        p1, p2 = week_periods[0], week_periods[1]
        m_use = metric or "orders"
        f1 = _apply_filters(delivered, "week_range", p1, cities, store_id, hours, period, arm)
        f2 = _apply_filters(delivered, "week_range", p2, cities, store_id, hours, period, arm)
        v1, u1, s1, _ = _compute_metric(f1, m_use)
        v2, _, s2, _ = _compute_metric(f2, m_use)
        abs_diff = (v2 - v1) if (v1 is not None and v2 is not None) else None
        pct_chg = safe_relative_lift(v1, v2) if u1 != "%" else None
        l1 = f"W{p1[0]}" if p1[0] == p1[1] else f"W{p1[0]}–W{p1[1]}"
        l2 = f"W{p2[0]}" if p2[0] == p2[1] else f"W{p2[0]}–W{p2[1]}"
        tbl = pd.DataFrame([
            {"period": l1, "value": v1, "formatted": s1, "orders": len(f1)},
            {"period": l2, "value": v2, "formatted": s2, "orders": len(f2)},
        ])
        chg_str = f"{abs_diff:+,.2f}" if abs_diff is not None else "N/A"
        if u1 == "%":
            chg_extra = " pp"
        elif pct_chg is not None:
            chg_extra = f" ({pct_chg:+.2f}%)"
        else:
            chg_extra = " (% change suppressed for non-positive baseline)"
        return _resp(
            f"**{m_use.replace('_', ' ').title()} Comparison:** **{l1}** = **{s1}** vs **{l2}** = **{s2}** "
            f"(change: **{chg_str}{chg_extra}**).",
            "data/processed/facts.csv", metric=m_use, value=v1, unit=u1,
            scope="multi_period", filters_used=flt_desc, table=tbl,
            comparison={"period_1": l1, "value_1": v1, "period_2": l2, "value_2": v2, "abs_diff": abs_diff, "pct_change": pct_chg},
            dimensions=["week_range"], calculation=f"Independent {m_use} for {l1} vs {l2}",
        )

    if re.search(r"\bbefore\s+and\s+after\s+launch\b", ql):
        m_use = metric or "orders"
        f1 = _apply_filters(delivered, "pre", None, cities, store_id, hours, period, arm)
        f2 = _apply_filters(delivered, "post", None, cities, store_id, hours, period, arm)
        v1, u1, s1, _ = _compute_metric(f1, m_use)
        v2, _, s2, _ = _compute_metric(f2, m_use)
        abs_diff = (v2 - v1) if (v1 is not None and v2 is not None) else None
        tbl = pd.DataFrame([
            {"period": "Pre-Launch (W1-W8)", "value": v1, "formatted": s1, "orders": len(f1)},
            {"period": "Post-Launch (W9-W16)", "value": v2, "formatted": s2, "orders": len(f2)},
        ])
        return _resp(
            f"**Pre- vs Post-Launch ({m_use.replace('_', ' ')}):** Pre = **{s1}** vs Post = **{s2}**.",
            "data/processed/facts.csv", metric=m_use, value=v2, unit=u1,
            scope="multi_period", filters_used=flt_desc, table=tbl,
            comparison={"period_1": "W1-W8", "value_1": v1, "period_2": "W9-W16", "value_2": v2, "abs_diff": abs_diff},
        )

    # 6. Special business questions
    if re.search(r"\bare\s+night\s+orders\s+profitable\b|\bis\s+night\s+(?:owl\s+|delivery\s+)?profitable\b", ql):
        pn = _apply_filters(delivered, "post", None, cities, store_id, hours, "Night", arm)
        var_cm = float(pn["var_cm"].mean())
        full_cm = float(pn["full_cm"].mean())
        tot_cm = float(pn["full_cm"].sum())
        return _resp(
            f"**No on a fully allocated basis, yes on a variable basis:** Night orders earn **+₹{var_cm:.2f}/order variable CM** "
            f"but after **₹{pn['night_store_cost'].mean():.2f}/order** fixed store costs they lose **₹{full_cm:.2f}/order** "
            f"(**₹{tot_cm:,.2f}** total across {len(pn):,} orders).",
            "results/period_economics.csv (Q6)", metric="cm_per_order", value=full_cm, unit="INR",
            scope="post", filters_used="W9–W16 · Night", calculation="AVG(full_cm) and AVG(var_cm)",
        )
    if re.search(r"\bwhy\s+is\s+(hyderabad|gurugram|mumbai|bengaluru)\s+losing\s+money\b", ql):
        c_match = cities[0]
        be_df = pd.read_csv(ROOT / "results" / "city_economics.csv")
        row = be_df[be_df["city"].eq(c_match)].iloc[0]
        return _resp(
            f"**{c_match} loses money at night (₹{row['full_cm']:.2f}/order; total ₹{row['total_full_cm']:,.2f})** because of **low store-night density**: "
            f"{int(row['night_stores'])} stores average **{row['orders_per_store_night']:.1f} orders/store-night** vs **{row['breakeven_orders_per_sn']:.1f}** break-even, "
            f"pushing fixed store cost to **₹{row['store_cost']:.2f}/order** despite **+₹{row['var_cm']:.2f}/order** variable CM.",
            "results/city_economics.csv (Q7)", metric="cm_per_order", value=float(row["full_cm"]), unit="INR",
            scope="post", filters_used=f"W9–W16 · {c_match} · Night", calculation="AVG(full_cm) and 2300 / AVG(var_cm)",
        )

    # 7. Simulator intents
    if re.search(r"\bbreak[- ]?even\s+(?:demand\s+)?(?:decline|drop)\b|\bmax\s+demand\s+drop\b", ql):
        s = summary["base_simulation"]
        return _resp(
            f"Under the **Base scenario** (₹25 fee, 12 stores), night demand can fall by up to "
            f"**{s['breakeven_max_demand_drop_pct']:.2f}%** before 8-week contribution turns negative.",
            "src/simulator.py", metric="breakeven_demand_drop_pct", value=float(s["breakeven_max_demand_drop_pct"]),
            unit="%", scope="simulation", calculation="100 * (1 - fixed_12 / var_cm_at_actual_vol)",
        )
    if re.search(r"\bbreak[- ]?even\b", ql):
        pn = _apply_filters(delivered, "post", None, [], None, None, "Night", None)
        var_cm = float(pn["var_cm"].mean())
        be_all = 2300.0 / var_cm
        return _resp(
            f"**Night Store Break-Even Demand (₹2,300/store-night):** **{be_all:.1f} orders/store-night** at blended variable CM (**₹{var_cm:.2f}/order**).",
            "results/city_economics.csv", metric="breakeven_orders_per_sn", value=be_all, unit="orders/store-night",
            scope="post", calculation="2300 / AVG(var_cm)",
        )
    if ("fee" in ql and re.search(r"\bif\b|\bbecomes?\b|\bat\b|\bset\b|\bwhat happens\b", ql)) or _extract_demand_pct(ql) is not None:
        fee = _extract_fee_sim(ql) if "fee" in ql else 25.0
        dem = _extract_demand_pct(ql) or 0.0
        res = simulate_night_economics(delivered, stores, new_fee=fee if fee is not None else 25.0, demand_change_pct=dem)
        s = res["summary"]
        return _resp(
            f"Simulated 8-week night CM (**fee = ₹{s['new_fee']:.0f}**, **demand = {dem:+.0f}%**, **16 stores**): "
            f"**₹{s['simulated_cm_total']:,.2f}** (vs current **₹{s['current_cm_total']:,.2f}**).",
            "src/simulator.py", metric="simulated_cm_total", value=float(s["simulated_cm_total"]), unit="INR",
            scope="simulation", table=res["city_outcomes"][["city", "active_stores", "simulated_cm_per_order", "simulated_cm_total"]].round(2),
            calculation="Order-by-order fee delta (new_fee - actual_delivery_fee)",
        )

    # 8. Experiment queries (MULTI-WEEK CUMULATIVE + CITY-SPECIFIC SUBGROUPS!)
    is_exp_q = (
        re.search(r"\bconversion\b|\bfrequency\b|\blift\b|\bexperiment\b|\bnovelty\b|\bdecay\b|\btreatment\s+effect\b", ql)
        or (metric in ("var_cm_user", "full_cm_user"))
        or (re.search(r"\btreatment\b|\bfree[- ]delivery\b", ql) and re.search(r"\bcontrol\b", ql))
        or (cities and re.search(r"\bdid\s+free[- ]delivery\s+increase\b", ql))
    )
    if is_exp_q and customers is not None and exp is not None:
        if re.search(r"\bnovelty\b|\bdecay\b", ql):
            v = summary["experiment_validity"]
            return _resp(
                f"**Novelty Effect:** Paired Late (W13–16) minus Early (W9–12) change is "
                f"**{v['late_minus_early_diff']*1000:.2f} orders / 1,000 users** (p = {format_p_value(v['late_minus_early_p'])}).",
                "results/experiment_weekly.csv", metric="late_minus_early_diff", value=float(v["late_minus_early_diff"]),
                unit="orders/user", scope="experiment",
            )
        # Pre-launch check
        if (week_range is not None and week_range[1] < 9) or explicit_scope == "pre":
            return _resp(
                "The free-delivery night experiment **started in Week 9 (28 Sep 2026)** — there are no pre-launch treatment effects.",
                "experiment_pre_launch", scope="pre",
            )
        # Compare two experiment week ranges
        if len(week_periods) >= 2:
            r1 = _compute_experiment_slice(delivered, customers, exp, week_periods[0], cities, period or "Night")
            r2 = _compute_experiment_slice(delivered, customers, exp, week_periods[1], cities, period or "Night")
            l1 = f"W{week_periods[0][0]}–W{week_periods[0][1]}"
            l2 = f"W{week_periods[1][0]}–W{week_periods[1][1]}"
            tbl = pd.DataFrame([
                {"period": l1, "ctrl_freq": round(r1["ctrl_freq"], 5), "treat_freq": round(r1["treat_freq"], 5), "lift_pct": round(r1["lift_freq_pct"], 3), "p_value": format_p_value(r1["p_freq"])},
                {"period": l2, "ctrl_freq": round(r2["ctrl_freq"], 5), "treat_freq": round(r2["treat_freq"], 5), "lift_pct": round(r2["lift_freq_pct"], 3), "p_value": format_p_value(r2["p_freq"])},
            ])
            return _resp(
                f"**Experiment Lift Comparison:** **{l1}** lift = **+{r1['lift_freq_pct']:.3f}%** vs **{l2}** lift = **+{r2['lift_freq_pct']:.3f}%**.",
                "data/processed/facts.csv + experiment_assignment.csv",
                metric="experiment_lift_comparison", value=r1["lift_freq_pct"], unit="%",
                scope="experiment", table=tbl,
                comparison={"period_1": l1, "lift_1": r1["lift_freq_pct"], "period_2": l2, "lift_2": r2["lift_freq_pct"]},
            )
        # Compare conversion across all four cities
        if metric == "conversion" and re.search(r"\ball\s+four\s+cities\b|\bacross\s+(?:all\s+)?cities\b", ql):
            rows = []
            for c_name in sorted(canon_cities):
                rc = _compute_experiment_slice(delivered, customers, exp, week_range or (9, 16), [c_name], period or "Night")
                rows.append({
                    "city": c_name, "ctrl_users": rc["ctrl_users"], "treat_users": rc["treat_users"],
                    "ctrl_conv_pct": round(rc["ctrl_conv_pct"], 2), "treat_conv_pct": round(rc["treat_conv_pct"], 2),
                    "diff_pp": round(rc["diff_conv_pp"], 2),
                })
            tbl = pd.DataFrame(rows)
            return _resp(
                "**Night Conversion by City (subgroup analysis, lower power / multiple comparisons):**",
                "data/processed/customers.csv + experiment_assignment.csv + facts.csv",
                metric="conversion_by_city", scope="experiment_subgroup", table=tbl,
            )

        wr = week_range or (9, 16)
        res = _compute_experiment_slice(delivered, customers, exp, wr, cities, period or "Night")
        sub_tag = f" ({', '.join(cities)} subgroup — lower power, multiple comparisons)" if res["is_subgroup"] else ""
        wr_lbl = f"W{wr[0]}" if wr[0] == wr[1] else f"W{wr[0]}–W{wr[1]}"

        if metric == "conversion":
            val = res["treat_conv_pct"] if arm == "free_delivery" else (res["ctrl_conv_pct"] if arm == "control" else (res["ctrl_conv_pct"] + res["treat_conv_pct"]) / 2.0)
            if arm == "free_delivery":
                txt = f"**Free-delivery night conversion ({wr_lbl}{sub_tag}):** **{res['treat_conv_pct']:.2f}%** (n = {res['treat_users']:,} assigned)."
            elif arm == "control":
                txt = f"**Control night conversion ({wr_lbl}{sub_tag}):** **{res['ctrl_conv_pct']:.2f}%** (n = {res['ctrl_users']:,} assigned)."
            else:
                # Overall city conversion across all assigned users
                tot_u = res["ctrl_users"] + res["treat_users"]
                overall = (res["ctrl_conv_pct"] * res["ctrl_users"] + res["treat_conv_pct"] * res["treat_users"]) / tot_u
                val = overall
                txt = (
                    f"**Night conversion ({wr_lbl}{sub_tag}):** Overall **{overall:.2f}%** "
                    f"(Control **{res['ctrl_conv_pct']:.2f}%** of {res['ctrl_users']:,} · Free delivery **{res['treat_conv_pct']:.2f}%** of {res['treat_users']:,}, "
                    f"diff **{res['diff_conv_pp']:+.2f} pp**)."
                )
            return _resp(
                txt, "customers.csv + experiment_assignment.csv + facts.csv",
                metric="conversion", value=val, unit="%",
                scope="experiment_subgroup" if res["is_subgroup"] else "experiment",
                filters_used=f"{wr_lbl} · {flt_desc}",
                calculation="Unique assigned users with >=1 night order / total assigned users",
            )

        if metric == "aov" and not is_rank_word(ql):
            return _resp(
                f"**Night AOV ({wr_lbl}{sub_tag}):** Control **₹{res['ctrl_aov']:.2f}** vs Free delivery **₹{res['treat_aov']:.2f}** "
                f"(diff **₹{res['treat_aov'] - res['ctrl_aov']:+.2f}**).",
                "facts.csv + experiment_assignment.csv", metric="aov_comparison",
                value=res["treat_aov"] - res["ctrl_aov"], unit="INR",
                scope="experiment_subgroup" if res["is_subgroup"] else "experiment",
            )

        if metric in ("var_cm_user", "full_cm_user"):
            is_var = metric == "var_cm_user"
            vc = res["ctrl_var_cm_user"] if is_var else res["ctrl_cm_user"]
            vt = res["treat_var_cm_user"] if is_var else res["treat_cm_user"]
            lbl = "Variable CM" if is_var else "Full CM"
            return _resp(
                f"**{lbl} per assigned user ({wr_lbl}{sub_tag}):** Control **₹{vc:.2f}** vs Free delivery **₹{vt:.2f}** "
                f"(diff **₹{vt - vc:+.2f}**).",
                "customers.csv + experiment_assignment.csv + facts.csv",
                metric=metric, value=vt - vc, unit="INR",
                scope="experiment_subgroup" if res["is_subgroup"] else "experiment",
            )

        if arm == "control" and metric == "frequency":
            return _resp(
                f"**Control night frequency ({wr_lbl}{sub_tag}):** **{res['ctrl_freq']:.6f}** orders/assigned user "
                f"({res['ctrl_orders']:,} / {res['ctrl_users']:,}).",
                "customers.csv + experiment_assignment.csv + facts.csv",
                metric="frequency", value=res["ctrl_freq"], unit="orders/user",
                scope="experiment_subgroup" if res["is_subgroup"] else "experiment",
            )

        lift_s = f"{res['lift_freq_pct']:+.4f}%" if res["lift_freq_pct"] is not None else "N/A"
        return _resp(
            f"**Cumulative Experiment Lift ({wr_lbl}{sub_tag}):** "
            f"Control **{res['ctrl_freq']:.6f}** ({res['ctrl_orders']:,}/{res['ctrl_users']:,}) vs "
            f"Free delivery **{res['treat_freq']:.6f}** ({res['treat_orders']:,}/{res['treat_users']:,}) — "
            f"lift **{lift_s}** (diff **{res['diff_freq']:+.6f}**, 95% CI `[{res['ci_low_freq']:.5f}, {res['ci_high_freq']:.5f}]`, "
            f"p = {format_p_value(res['p_freq'])}).",
            "customers.csv + experiment_assignment.csv + facts.csv",
            metric="experiment_lift_pct", value=res["lift_freq_pct"], unit="%",
            scope="experiment_subgroup" if res["is_subgroup"] else "experiment",
            filters_used=f"{wr_lbl} · {flt_desc}",
            calculation="((treat_orders/treat_users) / (ctrl_orders/ctrl_users) - 1) * 100",
        )

    # 9. Standard central filtered calculation
    if metric is None:
        return _resp(
            "I couldn't identify a supported metric in that question. Try asking about **orders, GMV, net GMV, AOV, "
            "contribution/margin, repeat rate, refund rate, on-time %, night share, conversion, frequency, forecast, or fee simulation**.",
            "unsupported", scope=scope, filters_used=flt_desc,
        )

    sub = _apply_filters(delivered, scope, week_range, cities, store_id, hours,
                         None if metric == "night_share" else period, arm)
    if len(sub) == 0:
        reason = " (Night delivery had not launched before Week 9.)" if (period == "Night" and ((week_range and week_range[1] < 9) or scope == "pre")) else ""
        return _resp(
            f"**Unavailable / 0 matching orders** for **{flt_desc}**{reason}",
            "empty_result", metric=metric, value=0.0 if metric == "orders" else None,
            scope=scope, filters_used=flt_desc,
        )

    # Repeat customer count
    if metric == "repeat_rate" and re.search(r"\bhow many\b|\bcount\b", ql):
        freq = sub.groupby("customer_id").size()
        n_rep = int((freq >= 2).sum())
        pct = float(100.0 * (freq >= 2).mean())
        return _resp(
            f"**{n_rep:,}** customers (**{pct:.2f}%** of {len(freq):,}) placed 2 or more orders ({flt_desc}).",
            "data/processed/facts.csv", metric="repeat_customers", value=float(n_rep), unit="customers",
            scope=scope, filters_used=flt_desc, calculation="COUNT(customers with >= 2 orders)",
        )

    # Ranking (preserves ALL other filters!)
    is_rank_max = bool(re.search(r"\bhighest\b|\bbest\b|\btop\b|\bmax(?:imum)?\b", ql)) or (
        bool(re.search(r"\bmost\b", ql)) and not bool(re.search(r"\blosing\b|\bnegative\b|\bworst\b", ql))
    )
    is_rank_min = bool(re.search(r"\blowest\b|\bworst\b|\bleast\b|\bmin(?:imum)?\b|\bweakest\b|\blosing(?:\s+the\s+most)?\b|\bmost\s+negative\b", ql))
    if is_rank_max or is_rank_min:
        grp_col = (
            "store_id" if re.search(r"\bstore\b", ql)
            else "week_num" if re.search(r"\bweek\b", ql)
            else "hour" if re.search(r"\bhour\b", ql)
            else "city" if re.search(r"\bcity\b", ql)
            else None
        )
        if grp_col is not None:
            rank_df = sub
            if grp_col == "city" and len(cities) == 1:
                rank_df = _apply_filters(delivered, scope, week_range, [], store_id, hours, period, arm)
            tbl = _agg_table(rank_df, grp_col, metric)
            asc = is_rank_min and not is_rank_max
            tbl = tbl.sort_values("value", ascending=asc).reset_index(drop=True)
            top = tbl.iloc[0]
            label_top = f"Week {int(top[grp_col])}" if grp_col == "week_num" else (f"Hour {int(top[grp_col])}" if grp_col == "hour" else str(top[grp_col]))
            return _resp(
                f"**{label_top}** has the **{'lowest / weakest' if asc else 'highest / best'} {metric.replace('_', ' ')}** "
                f"for **{flt_desc}**: **{top['formatted']}** ({int(top['orders']):,} orders).",
                "data/processed/facts.csv", metric=metric, value=float(top["value"]), unit=str(top["unit"]),
                dimensions=[grp_col], filters_used=flt_desc, scope=scope,
                ranking=f"{grp_col} {'ASC' if asc else 'DESC'}",
                calculation=f"GROUP BY {grp_col} ORDER BY {metric} {'ASC' if asc else 'DESC'}",
                table=tbl.head(10),
            )

    # City / Day-vs-Night comparison
    if is_compare:
        if len(cities) >= 2:
            tbl = _agg_table(sub, "city", metric)
            return _resp(
                f"Comparison of **{metric.replace('_', ' ')}** across **{', '.join(cities)}** ({flt_desc}):",
                "data/processed/facts.csv", metric=metric, dimensions=["city"],
                filters_used=flt_desc, scope=scope, table=tbl, comparison={"dimension": "city", "entities": cities},
            )
        if re.search(r"\bday\b", ql) and re.search(r"\bnight\b", ql):
            tbl = _agg_table(sub, "period", metric)
            return _resp(
                f"**Day vs Night** comparison for **{metric.replace('_', ' ')}** ({flt_desc}):",
                "data/processed/facts.csv", metric=metric, dimensions=["period"],
                filters_used=flt_desc, scope=scope, table=tbl, comparison={"dimension": "period", "entities": ["Day", "Night"]},
            )

    val, unit, fmt, formula = _compute_metric(sub, metric)
    return _resp(
        f"**{metric.replace('_', ' ').title()}** for **{flt_desc}**: **{fmt}** ({len(sub):,} delivered orders).",
        "data/processed/facts.csv", metric=metric, value=val, unit=unit,
        filters_used=flt_desc, scope=scope, calculation=formula,
    )


def is_rank_word(ql: str) -> bool:
    return bool(re.search(r"\bhighest\b|\blowest\b|\bbest\b|\bworst\b|\bmost\b|\bleast\b|\btop\b|\bweakest\b", ql))
