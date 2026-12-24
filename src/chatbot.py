"""Deterministic rule-based Ask-the-Data conversational engine (offline, zero API keys).

Capabilities:
- Priority-ordered intent recognition (recommendations, follow-ups, scenarios, explanations,
  comparisons, store optimization, experiment interpretation, customer behaviour, forecasts,
  and direct metric retrieval).
- Structured conversational context for multi-turn follow-ups with explicit filter overrides.
- Evidence-based business recommendations backed by existing analytical results and simulator.
- Dataset-aware unknown city validation, strict hour/time validation, and empty-data guards.
- Machine-readable fields: text, metric, value, unit, scope, filters_used, calculation,
  source_ref, table, ranking, comparison, dimensions, mode, intent, context, follow_ups.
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
    "keep", "continue", "retain", "restore", "remove", "discontinue", "drop", "waive", "charge",
    "close", "consolidate", "prioritize", "prioritise", "focus", "habit", "halo", "cfo", "should",
    "would", "could", "might", "recommend", "recommendation", "decision", "strategy", "plan",
    "statistically", "significant", "significance", "causal", "correlation", "simpler", "simple",
    "terms", "save", "savings", "saved", "unprofitable", "earnings", "shipping", "instead", "owl",
    "successful", "working", "developing", "evidence", "effect", "effects", "impact", "happens",
    "decreases", "increases", "reduce", "reduces", "reduced", "decreases", "lower", "higher",
    "zippto", "company", "app", "service", "business", "terms", "pilot", "indian", "india",
}

TYPO_FIXES: dict[str, str] = {
    "delievery": "delivery",
    "delivry": "delivery",
    "delivary": "delivery",
    "profitabilty": "profitability",
    "proftable": "profitable",
    "profite": "profit",
    "contribtuion": "contribution",
    "contributon": "contribution",
    "revenew": "revenue",
    "revenu": "revenue",
    "hyderbad": "hyderabad",
    "hydrabad": "hyderabad",
    "hyderabd": "hyderabad",
    "bangaluru": "bengaluru",
    "bengalore": "bengaluru",
    "bengluru": "bengaluru",
    "mumbay": "mumbai",
    "gurgaun": "gurugram",
    "gurugran": "gurugram",
    "statisically": "statistically",
    "statistcally": "statistically",
    "signficant": "significant",
    "signifcant": "significant",
    "consoldate": "consolidate",
    "consolidat": "consolidate",
    "decreses": "decreases",
    "decrases": "decreases",
    "forcast": "forecast",
    "forecst": "forecast",
    "experimnt": "experiment",
    "expriment": "experiment",
    "recomend": "recommend",
    "recomendation": "recommendation",
    "shoud": "should",
    "continu": "continue",
    "discontinu": "discontinue",
    "breakevn": "breakeven",
}

TARGET_12_STORES: dict[str, int] = {"Bengaluru": 4, "Mumbai": 4, "Gurugram": 2, "Hyderabad": 2}
DEFAULT_16_STORES: dict[str, int] = {"Bengaluru": 4, "Mumbai": 4, "Gurugram": 4, "Hyderabad": 4}


def _normalize_text(ql: str) -> str:
    """Fix common spelling mistakes and normalize synonym phrases without conflating metrics."""
    for wrong, right in TYPO_FIXES.items():
        ql = re.sub(rf"\b{re.escape(wrong)}\b", right, ql)
    # Synonym normalization (preserve distinction between revenue, GMV, and contribution)
    ql = re.sub(r"\bshipping\s+fees?\b|\bdelivery\s+charges?\b", "delivery fee", ql)
    ql = re.sub(r"\bfee\s+waivers?\b|\bzero\s+delivery\s+fees?\b|\bno\s+delivery\s+fees?\b", "free delivery", ql)
    ql = re.sub(r"\bearnings\b", "revenue", ql)
    ql = re.sub(r"\bnight\s+owl\b", "night owl", ql)
    ql = re.sub(r"\blate[- ]night\b", "night", ql)
    ql = re.sub(r"\bprioritise\b", "prioritize", ql)
    ql = re.sub(r"\boptimise\b", "optimize", ql)
    ql = re.sub(r"\banalyse\b", "analyze", ql)
    ql = re.sub(r"\bbehaviour\b", "behavior", ql)
    ql = re.sub(r"\brs\.?\s*(\d)", r"₹\1", ql)
    ql = re.sub(r"\binr\s*(\d)", r"₹\1", ql)
    return ql


def _load_csv_safe(filename: str) -> pd.DataFrame | None:
    path = ROOT / "results" / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


def _metric_label(metric: str) -> str:
    return " ".join(word.upper() if word in ("aov", "gmv") else word.title()
                    for word in metric.split("_"))


def _p_label(p: float | None) -> str:
    value = format_p_value(p)
    return f"p {value}" if value.startswith("<") else f"p = {value}"


def _fmt_inr(val: float | None, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    sign = ("+" if val > 0 else "−" if val < 0 else "") if signed else ("−" if val < 0 else "")
    return f"{sign}₹{abs(val):,.2f}"


def _fmt_lakh(val: float | None, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    sign = ("+" if val > 0 else "−" if val < 0 else "") if signed else ("−" if val < 0 else "")
    av = abs(val)
    if av >= 1e5:
        return f"{sign}₹{av / 1e5:.2f} lakh"
    return f"{sign}₹{av:,.2f}"


def _empty_context() -> dict[str, Any]:
    return {
        "topic": None,
        "metric": None,
        "cities": [],
        "store_id": None,
        "arm": None,
        "scope": None,
        "hours": None,
        "hour_label": None,
        "date_range": None,
        "week_range": None,
        "period": None,
        "recommendation": None,
        "scenario_params": {},
        "last_intent": None,
        "last_subject": None,
        "last_statistical_result": None,
    }


def _copy_context(ctx: dict[str, Any] | None) -> dict[str, Any]:
    base = _empty_context()
    if ctx:
        for k in base:
            if k in ctx:
                val = ctx[k]
                if isinstance(val, list):
                    base[k] = list(val)
                elif isinstance(val, dict):
                    base[k] = dict(val)
                else:
                    base[k] = val
    return base


def _has_meaningful_context(ctx: dict[str, Any] | None) -> bool:
    if not ctx:
        return False
    return any([
        ctx.get("topic"),
        ctx.get("metric"),
        ctx.get("recommendation"),
        ctx.get("last_subject"),
        ctx.get("last_statistical_result"),
    ])


def _extract_closed_stores(ql: str) -> int | None:
    word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
    m = re.search(r"\b(?:close|shut|cut|reduce|consolidate|remove|drop)\s+(?:down\s+)?(?:to\s+)?(\d+|one|two|three|four|five|six|seven|eight)\s+(?:night\s+)?stores?\b", ql)
    if m:
        raw = m.group(1)
        return int(raw) if raw.isdigit() else word_to_num[raw]
    m2 = re.search(r"\bkeep\s+(?:only\s+)?(\d+|one|two|three|four|five|six|seven|eight|twelve|12)\s+(?:night\s+)?stores?\b", ql)
    if m2:
        raw = m2.group(1)
        keep_n = 12 if raw == "twelve" else (int(raw) if raw.isdigit() else word_to_num[raw])
        return 16 - keep_n
    return None


def _store_config_for_closures(n_close: int, cities=None, available=None) -> dict[str, int]:
    """Apply requested closures to the active configuration."""
    cfg = dict(available or DEFAULT_16_STORES)
    order = cities if cities else ["Hyderabad", "Gurugram", "Mumbai", "Bengaluru"]
    remaining = n_close
    # Close up to 2 per city first (matching base consolidation), then remaining
    for city in order:
        if remaining <= 0:
            break
        cut = min(remaining, cfg[city], 2 if len(order) > 1 else cfg[city])
        cfg[city] -= cut
        remaining -= cut
    if remaining > 0:
        for city in order:
            if remaining <= 0:
                break
            cut = min(remaining, cfg[city])
            cfg[city] -= cut
            remaining -= cut
    return cfg


def _get_experiment_effect(summary: dict[str, Any], substr: str) -> dict[str, Any] | None:
    for row in summary.get("experiment_effects", []):
        if substr.lower() in str(row.get("metric", "")).lower():
            return row
    return None


def _format_scope_summary(ctx: dict[str, Any]) -> str:
    parts = []
    if ctx.get("topic"):
        parts.append(f"Topic: {ctx['topic']}")
    if ctx.get("cities"):
        parts.append(f"City: {', '.join(ctx['cities'])}")
    else:
        parts.append("City: All 4")
    if ctx.get("week_range"):
        w1, w2 = ctx["week_range"]
        parts.append(f"Weeks: W{w1}" if w1 == w2 else f"Weeks: W{w1}–W{w2}")
    elif ctx.get("scope") == "pre":
        parts.append("Weeks: W1–W8 (Pre)")
    elif ctx.get("scope") == "all":
        parts.append("Weeks: W1–W16 (All)")
    else:
        parts.append("Weeks: W9–W16 (Post)")
    if ctx.get("period"):
        parts.append(f"Window: {ctx['period']}")
    for key in ("store_id", "hour_label"):
        if ctx.get(key):
            parts.append(ctx[key])
    if ctx.get("date_range"):
        parts.append(" to ".join(ctx["date_range"]))
    if ctx.get("arm"):
        parts.append(f"Arm: {ctx['arm']}")
    if ctx.get("scenario_params"):
        sp = ctx["scenario_params"]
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
        if m.group(1)[0].isupper() or re.search(r"\b(?:in|across|from)\s+$", raw_q[:m.start(1)]):
            candidates.append(m.group(1))

    # 2. Possessive: "Surat's", "Jaipur's"
    for m in re.finditer(r"\b([a-zA-Z]{3,})'s\b", raw_q):
        candidates.append(m.group(1))

    # 3. Compare X and Y / X vs Y
    for m in re.finditer(r"\bcompare\s+([a-zA-Z]{3,})\s+(?:and|vs\.?|versus|with)\s+([a-zA-Z]{3,})\b", raw_q, flags=re.I):
        candidates.extend([m.group(1), m.group(2)])

    # A proper name directly qualifying a metric, e.g. "Delhi night AOV".
    for m in re.finditer(r"(?<= )([A-Z][a-z]{2,}) (?=night|daytime|orders|AOV|GMV)", raw_q):
        candidates.append(m.group(1))
    for m in re.finditer(r"\b(?:about|with)\s+([A-Z][a-z]{2,})\b", raw_q):
        candidates.append(m.group(1))

    unknowns: list[dict[str, Any]] = []
    seen: set[str] = set()
    known_lower = set(lookup.keys())
    all_suggest = sorted(canon_cities | set(CITY_ALIASES.keys()))

    for cand in candidates:
        cl = cand.lower()
        if cl in seen or cl in known_lower or cl in NON_CITY_WORDS:
            continue
        if cl in {"your", "my", "our", "their", "this", "these", "its", "that",
                  "which", "each", "any", "both", "next", "last", "between", "me"}:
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
        if int(m_tr.group(2)) or int(m_tr.group(4)):
            return None, None, "Only whole-hour ranges are available. Use a range such as 01:00–03:00."
        if h1 < 0 or h1 > 23 or h2 < 0 or h2 > 24 or h1 >= h2:
            return None, None, f"Invalid hour range ({m_tr.group(0)}). Start must be before end within 00:00–24:00."
        return list(range(h1, h2)), f"{h1:02d}:00–{h2:02d}:00", None

    # 5. Range in 12-hour format: "between 1 AM and 3 AM"
    m_12r = re.search(r"\b(\d{1,2})\s*(am|pm)\s*(?:and|to|[-–—])\s*(\d{1,2})\s*(am|pm)\b", ql)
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
        ("net_revenue", r"\bnet\s*revenue\b|\brevenue\b"),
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
    if metric == "net_revenue":
        v = float(frame["net_revenue"].sum())
        return v, "INR", f"₹{v:,.2f}", "SUM(0.22 * (gmv - discount) + delivery_fee)"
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
    if re.search(r"\b(?:remove|drop|waive|eliminate) (?:the )?(?:delivery )?fee\b|"
                 r"\bmake delivery free\b|\bfee (?:to |is )?zero\b|"
                 r"\bwhat if (?:we (?:offer|have) )?free delivery\b", ql):
        return 0.0
    m = re.search(r"(?:\bfee\b|\bcharge\b|\bprice\b|₹|\binr|\brs\.?)\s*(?:at|becomes?|is|to|=|of|for)?\s*"
                  r"([-−]?)\s*(?:₹|inr|rs\.?)?\s*([-−]?\s*\d+(?:\.\d+)?)", ql)
    if m:
        amount = float(m[2].replace("−", "-").replace(" ", ""))
        return -abs(amount) if m[1] else amount
    if re.search(r"\b(?:restore|reinstate|bring back) (?:the )?delivery fee\b", ql):
        return 25.0
    return None


def _extract_demand_pct(ql: str) -> float | None:
    ql = re.sub(r"\bpercent\b", "%", ql)
    ql = re.sub(r"(\d+(?:\.\d+)?)\s*%\s+(?:demand (?:drop|decline|decrease)|(?:drop|decline|decrease) in demand)", r"demand down \1%", ql)
    ql = re.sub(r"\b(?:decrease|reduce|cut|drop) demand\b", "demand decreases", ql)
    ql = re.sub(r"\bdemand (?:is |by )?[-−]", "demand down ", ql)
    m = re.search(r"demand\s*(?:down|drop|drops|falls?|declines?|decreases?|reduced?|shrinks?)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%", ql)
    if m:
        return -float(m.group(1))
    m2 = re.search(r"demand\s*(?:up|rise|rises|increases?|grows?)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%", ql)
    if m2:
        return float(m2.group(1))
    return None


def _classify_intent(ql: str, has_context: bool) -> str:
    """Priority-ordered intent classifier so recommendations and reasoning beat keyword matches."""
    # Explicit short follow-ups
    if re.fullmatch(r"(?:why|explain(?: that| this)?(?: in simpler terms)?|in simpler terms|simpler|simplify|how so|what do you mean)[.?!]*", ql):
        return "follow_up"
    if re.search(r"\b(?:is|was)\s+(?:it|that|this|the lift|the effect)\s+statistically\s+significant\b|\bstatistically\s+significant\??\b", ql):
        return "follow_up"
    if re.search(r"\bshould\s+(?:it|that|this)\s+be\s+kept\b|\bshould\s+we\s+(?:keep|remove|drop|restore)\s+(?:it|that)\b", ql):
        return "follow_up"
    if re.search(r"\bwhat\s+if\s+we\s+(?:remove|drop|waive|eliminate|keep)\s+(?:it|that)\b", ql):
        return "follow_up"
    if re.search(r"\bhow\s+much\s+(?:would|could|can|will)\s+we\s+save\b|\bsavings\b", ql):
        return "follow_up" if has_context else "scenario"
    if re.search(r"^(?:(?:what|how)\s+about|and)\b", ql):
        return "follow_up"
    if re.search(r"\bcompare\s+(?:it|that|this)\s+with\b", ql):
        return "follow_up"

    # High-priority strategic & recommendation intents
    if re.search(r"\bwhat (?:if|happens if)\b", ql):
        return "scenario"
    if re.search(
        r"\bshould\s+(?:we|zippto|the\s+cfo)\b|\bwhat\s+should\s+(?:we|zippto|the\s+cfo)\s+do\b|"
        r"\bwhich\s+(?:cities|city)\s+should\s+we\s+prioritize\b|\bprioritize\b|"
        r"\bwhich\s+stores?\s+should\s+we\s+consolidate\b|\brecommend(?:ation)?\b|\bcfo\s+(?:decision|recommendation|memo|action)\b|"
        r"\bkeep\s+(?:or\s+not|the\s+delivery\s+fee|night\s+owl|free\s+delivery)\b|\bdelivery\s+(?:fee\s+)?remain\s+free\b|"
        r"\brestore\s+(?:the\s+)?(?:₹\s*25\s+)?delivery\s+fee\b|\bcontinue\s+night\s+owl\b|\bdiscontinue\s+night\s+owl\b",
        ql,
    ):
        return "recommendation"
    if _extract_fee_sim(ql) is not None:
        return "scenario"

    # What-if scenario intents
    if (
        _extract_demand_pct(ql) is not None
        or _extract_closed_stores(ql) is not None
        or re.search(r"\bwhat\s+(?:if|happens\s+if)\b|\bsimulat(?:e|ion)\b|\bscenario\b|\bbreak[- ]?even\b", ql)
        or ("fee" in ql and re.search(r"\b(?:charge|set|becomes?|restore|at)\s+(?:₹\s*)?\d+\b", ql))
    ):
        return "scenario"

    # Explanations and reasoning
    if re.search(r"\bwhy\s+(?:is|are|does|did|do)\b|\bexplain\b|\breason(?:s)?\s+(?:for|why)\b", ql):
        return "explanation"

    # Store optimization
    if re.search(r"\bconsolidat(?:e|ion)\b|\bunderperforming\s+stores?\b|\bstore\s+optimization\b", ql):
        return "store_optimization"

    # Customer behaviour (habit / daytime halo)
    if re.search(r"\bhabit\b|\bhalo\b|\bcannibaliz|\border(?:ing)?\s+more\s+(?:during\s+the\s+day|at\s+day)\b", ql):
        return "customer_behaviour"

    # Experiment success / interpretation
    if re.search(r"\bis\s+free\s+delivery\s+(?:successful|working|worth\s+it|effective)\b|\bdid\s+free\s+delivery\s+work\b|\binterpret\s+(?:the\s+)?experiment\b", ql):
        return "experiment"

    # Forecast interpretation
    if re.search(r"\bforecast\b|\bnext\s*(?:4|four)\s*weeks?\b|\bpredict\b", ql):
        return "forecast"

    return "standard"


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


def _build_followup_suggestions(ctx: dict[str, Any]) -> list[str]:
    topic = ctx.get("topic")
    if topic == "forecast":
        return ["Show the company-wide forecast", "What is the Week 17 forecast?"]
    if topic == "metric":
        return ["What about Week 13?", "What about daytime?", "What is the GMV?"]
    if topic == "delivery_fee":
        return [
            "Why?",
            "How much would we save?",
            "What about Hyderabad?",
            "What if demand decreases by 10%?",
        ]
    if topic == "night_owl":
        return [
            "Why is Night Owl unprofitable?",
            "Which stores should we consolidate?",
            "What if we close four night stores?",
            "What happens if we restore the ₹25 fee?",
        ]
    if topic == "experiment" and ctx.get("last_statistical_result"):
        return ["Is it statistically significant?", "Why?", "Did free delivery significantly increase AOV?"]
    if topic in ("experiment", "halo", "habit"):
        return [
            "Is it statistically significant?",
            "Explain that in simpler terms.",
            "Should we keep the delivery fee or not?",
            "Compare it with Bengaluru.",
        ]
    if topic == "city_priority":
        return [
            "What about Hyderabad?",
            "Compare it with Bengaluru.",
            "Which stores should we consolidate?",
        ]
    if topic == "store_consolidation":
        return [
            "What if we close four night stores?",
            "What if we close four stores and demand drops by 10%?",
            "What about Gurugram?",
        ]
    if topic == "scenario":
        return [
            "What if demand decreases by 10%?",
            "What about Hyderabad?",
            "What is the break-even point?",
        ]
    return [
        "Should we keep the delivery fee or not?",
        "Why is Night Owl unprofitable?",
        "Is there evidence of a daytime halo effect?",
    ]


def _empty_data_guard(delivered: pd.DataFrame) -> bool:
    return delivered is None or len(delivered) == 0


def answer_query(
    question: str,
    delivered: pd.DataFrame,
    stores: pd.DataFrame,
    summary: dict[str, Any],
    forecast_df: pd.DataFrame | None = None,
    default_filters: dict[str, Any] | None = None,
    customers: pd.DataFrame | None = None,
    exp: pd.DataFrame | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer analytics questions with intent routing, conversational memory, and full validation."""
    q = question.strip()
    ql_raw = re.sub(r"\s+", " ", q.lower())
    ql = _normalize_text(ql_raw)
    mode = "rule-based (deterministic, offline)"
    prev_ctx = _copy_context(context)
    has_ctx = _has_meaningful_context(prev_ctx)
    cur_ctx = _empty_context()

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
        intent: str = "metric",
        ctx_override: dict[str, Any] | None = None,
        follow_ups: list[str] | None = None,
        clarification: bool = False,
    ) -> dict[str, Any]:
        out_ctx = ctx_override if ctx_override is not None else cur_ctx
        out_ctx["last_intent"] = intent
        if metric and not out_ctx.get("metric"):
            out_ctx["metric"] = metric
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
            "intent": intent,
            "context": out_ctx,
            "follow_ups": follow_ups if follow_ups is not None else _build_followup_suggestions(out_ctx),
            "clarification": clarification,
        }

    if not q:
        return _resp(
            "Please enter a question about Zippto Night Owl.", "none", scope="none",
            intent="clarification", clarification=True,
        )

    if _empty_data_guard(delivered):
        return _resp(
            "**No delivered order data is available** to answer this question. Check that `data/processed/facts.csv` is loaded and non-empty.",
            "empty_data", scope="empty", intent="empty_data", follow_ups=[],
        )

    canon_cities, city_lookup = _build_city_lookup(stores)

    q_norm_for_city = _normalize_text(q.lower())
    # 1. Dataset-aware unknown city validation (BEFORE any fallback!)
    unknown_cities = _detect_unknown_cities(q, q_norm_for_city, canon_cities, city_lookup)
    # Ignore typo-corrected known cities (e.g. "Hyderbad" -> "Hyderabad")
    unknown_cities = [u for u in unknown_cities if _normalize_text(u["name"].lower()) not in city_lookup]
    if unknown_cities:
        names = ", ".join(u["name"] for u in unknown_cities)
        sug_parts = [f" Did you mean **{', '.join(u['suggestions'])}**?" for u in unknown_cities if u["suggestions"]]
        return _resp(
            f"**{names}** is unavailable in the Zippto Night Owl dataset.{''.join(sug_parts)} "
            f"Supported cities: **{', '.join(sorted(canon_cities))}**.",
            "unsupported_city", scope="none", intent="unsupported",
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
        if period == "Day" and any(h < 4 for h in hours):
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

    def _clarify(message: str, source: str = "clarification") -> dict[str, Any]:
        return _resp(message, source, scope="invalid", intent="clarification",
                     clarification=True, ctx_override=prev_ctx)

    intent = _classify_intent(ql, has_ctx)
    refinement = bool(re.match(r"^(?:(?:what|how) about|and)\b", ql))
    comparing = bool(re.search(r"\b(?:compare|comparison|vs|versus|between|difference)\b", ql))
    if re.search(r"\bweeks?\s*-\d|\b(?:weeks?|w)\s*\d{3,}", ql):
        return _clarify("Choose a valid week from W1–W20.", "invalid_week")
    if not comparing and (
        len(set(re.findall(r"\bs[a-z]{3}\d{2}\b", ql))) > 1
        or len(week_periods) > 1
        or ("control" in ql and "treatment" in ql and "experiment" not in ql)
        or (re.search(r"\bday(?:time)?\b", ql) and re.search(r"\bnight(?:time)?\b", ql)
            and "night owl" not in ql and "halo" not in ql)
        or (explicit_scope == "pre" and re.search(r"post[- ]launch|since launch|after launch", ql))
    ):
        return _clarify("Conflicting filters. Select one scope or ask for a comparison.", "conflicting_filters")

    dates = re.findall(r"\b\d{4}-\d{1,2}-\d{1,2}\b", ql)
    date_range = None
    if dates:
        try:
            parsed = [pd.Timestamp(d).date().isoformat() for d in dates]
        except ValueError:
            return _clarify("Invalid calendar date. Use YYYY-MM-DD.", "invalid_date")
        if len(parsed) > 2 or parsed[0] > parsed[-1]:
            return _clarify("Select a single chronological date range.", "invalid_date")
        date_range = (parsed[0], parsed[-1])

    prior_topic = prev_ctx["topic"]
    if prior_topic == "forecast" and re.fullmatch(r"(?:yes|show it|yes please)[.?!]*", ql):
        intent = "forecast"
        cities = sorted(canon_cities)
    if refinement and has_ctx:
        if prior_topic == "forecast":
            intent = "forecast"
        elif prior_topic == "scenario" and metric is None:
            intent = "scenario"
        elif prior_topic == "delivery_fee" and metric is None:
            intent = "follow_up"
        elif prior_topic in ("metric", "experiment") and (metric or prev_ctx["metric"]):
            metric = metric or prev_ctx["metric"]
            intent = "standard"

    defaults = default_filters or {}
    inherit = intent == "follow_up" or refinement or (
        intent == "standard" and metric and prior_topic in ("metric", "delivery_fee", "scenario", "experiment")
        and not re.search(r"\b(?:experiment|significant|significantly|did free delivery)\b", ql)
    ) or (intent == "scenario" and prior_topic in ("scenario", "delivery_fee", "metric"))
    prior = prev_ctx if inherit and prior_topic != "forecast" else {}
    if defaults.get("empty"):
        return _clarify("The dashboard selection is empty. Select filters with matching orders.")
    if re.search(r"\b(?:all (?:four |4 )?cities|company[- ]wide)\b", ql):
        cities = sorted(canon_cities)
    if not cities and not store_id:
        cities = list(prior.get("cities", defaults.get("cities")) or [])
        store_id = prior.get("store_id", defaults.get("store_id"))
    elif not store_id and cities == prior.get("cities"):
        store_id = prior.get("store_id")
    if "all stores" in ql:
        store_id = None
    if store_id:
        store_city = stores.loc[stores.store_id.eq(store_id), "city"].iloc[0]
        if cities and store_city not in cities:
            return _clarify("The store is outside the selected city.", "conflicting_filters")
        cities = [store_city]
    if not week_periods and not explicit_scope and not date_range:
        week_range = prior.get("week_range", defaults.get("week_range"))
        date_range = prior.get("date_range")
        if prior.get("scope") in ("pre", "post", "all"):
            explicit_scope = prior["scope"]
    if not period and hours is None and not re.search(r"\b(?:day|daytime) (?:vs|and|versus) night\b", ql):
        period = prior.get("period", defaults.get("period"))
        hours = prior.get("hours", defaults.get("hours"))
        hour_label = prior.get("hour_label", defaults.get("hour_label"))
    if intent in ("scenario", "recommendation") and "free delivery" in ql and "treatment" not in ql:
        arm = None
    if arm is None and not re.search(r"\b(?:both|control|treatment|all groups)\b", ql):
        arm = prior.get("arm", defaults.get("arm"))
    if date_range:
        start, end = map(pd.Timestamp, date_range)
        if start < delivered.order_date.min() or end > delivered.order_date.max():
            return _clarify("The dates fall outside the historical dataset.", "invalid_date")
        delivered = delivered[delivered.order_date.between(start, end)]
        if not week_range and not explicit_scope:
            explicit_scope = "all"
        if week_range and not delivered.week_num.between(*week_range).any():
            return _clarify("Dates and weeks do not overlap.", "conflicting_filters")
    if week_range and week_range[0] <= 16 < week_range[1]:
        return _clarify("Separate historical weeks from forecast weeks.", "invalid_week")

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
    if week_range is not None and explicit_scope == "pre" and week_range[1] >= 9:
        return _resp(
            f"**Contradictory filters:** Week {week_range[0]} is post-launch, which conflicts with 'before launch' (Weeks 1–8).",
            "conflicting_filters", scope="conflict",
        )
    if week_range is not None and week_range[0] >= 17 and intent != "forecast":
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

    cur_ctx.update(cities=cities, period=period, arm=arm, store_id=store_id,
                   hours=hours, hour_label=hour_label, week_range=week_range,
                   date_range=date_range, scope=scope)
    if intent == "follow_up":
        for key in ("topic", "metric", "last_subject", "scenario_params", "recommendation", "last_statistical_result"):
            cur_ctx[key] = prev_ctx[key]

    scope_label = (
        (f"W{week_range[0]}" if week_range[0] == week_range[1] else f"W{week_range[0]}–W{week_range[1]}")
        if week_range is not None
        else {"pre": "Pre-launch (W1–W8)", "post": "Since launch (W9–W16)", "all": "All 16 weeks (W1–W16)"}[scope]
    )
    flt_desc = " · ".join(filter(None, [
        " to ".join(date_range) if date_range else "",
        scope_label,
        ", ".join(cities) if cities else "All cities",
        store_id or "",
        hour_label or "",
        period or "Day + Night",
        arm or "",
    ]))

    def _effective_filters(default_period: str = "Night"):
        return cities, period or default_period, week_range, scope

    def _run_sim(
        new_fee: float = 25.0,
        store_counts: dict[str, int] | None = None,
        demand_change_pct: float = 0.0,
        focus_cities: list[str] | None = None,
    ) -> dict[str, Any]:
        return simulate_night_economics(
            delivered, stores, new_fee=new_fee,
            store_counts=store_counts, demand_change_pct=demand_change_pct,
        )

    def _sync_ctx(
        topic: str | None = None,
        eff_cities: list[str] | None = None,
        eff_period: str | None = None,
        eff_scope: str | None = None,
        eff_wr: tuple[int, int] | None = None,
        rec: str | None = None,
        scenario_params: dict[str, Any] | None = None,
        last_subject: str | None = None,
        stat_result: dict[str, Any] | None = None,
        eff_metric: str | None = None,
    ) -> dict[str, Any]:
        c = _copy_context(cur_ctx)
        if topic is not None:
            c["topic"] = topic
        if eff_cities is not None:
            c["cities"] = list(eff_cities)
        if eff_period is not None:
            c["period"] = eff_period
        if eff_scope is not None:
            c["scope"] = eff_scope
        if eff_wr is not None or (explicit_scope is not None):
            c["week_range"] = eff_wr
        if rec is not None:
            c["recommendation"] = rec
        if scenario_params is not None:
            c["scenario_params"] = dict(scenario_params)
        if last_subject is not None:
            c["last_subject"] = last_subject
        if stat_result is not None:
            c["last_statistical_result"] = dict(stat_result)
        if eff_metric is not None:
            c["metric"] = eff_metric
        if arm is not None:
            c["arm"] = arm
        if store_id is not None:
            c["store_id"] = store_id
        return c

    full_nights = (scope == "post" or week_range == (9, 16)) and not (
        date_range or store_id or hours is not None or arm or period == "Day"
    )
    all_cities = not cities or set(cities) == canon_cities

    def _fee_recovery(recommend: bool = False):
        window = period or ("Day" if hours and min(hours) >= 4 else "Night")
        rows = _apply_filters(delivered, scope, week_range, cities, store_id, hours, window, arm)
        if rows.empty:
            return _clarify("No orders match this fee recovery scope.", "empty_result")
        recovery = float((25.0 - rows["delivery_fee"]).sum())
        ctx = _sync_ctx(topic="delivery_fee", eff_period=window, eff_metric="fee_recovery",
                        rec="Restore the ₹25 delivery fee.",
                        scenario_params=dict(new_fee=25.0, total_stores=16,
                                             store_counts=DEFAULT_16_STORES, demand_change_pct=0.0))
        ctx["last_statistical_result"] = None
        label = _format_scope_summary(ctx)
        msg = ("**Restore the ₹25 delivery fee** based on the company-wide night experiment. "
               "The selected orders show the mechanical fee change only.\n\n" if recommend else "")
        compact = f" ({_fmt_lakh(recovery)})" if abs(recovery) >= 100_000 else ""
        msg += (f"**Incremental fee recovery for {label}** is **₹{recovery:,.2f}**{compact} "
                f"across {len(rows):,} orders at unchanged demand. "
                "Each order adds ₹25 less the fee already paid. Store counts stay unchanged.")
        if all_cities and full_nights and not recommend:
            base = summary["base_simulation"]
            msg += (f"\n\nSeparate published 12-store benchmark, excluded from this estimate: "
                    f"{_fmt_lakh(base['store_cost_savings'])} in store savings, "
                    f"{_fmt_lakh(base['cm_improvement'])} combined with fee recovery.")
        return _resp(msg, "data/processed/facts.csv", metric="fee_recovery", value=recovery,
                     unit="INR", scope="recommendation" if recommend else "simulation",
                     filters_used=label, calculation="SUM(25 - delivery_fee)",
                     intent="recommendation" if recommend else "follow_up", ctx_override=ctx)

    def _answer_delivery_fee_rec(eff_cities: list[str], eff_wr: tuple[int, int] | None, eff_scope: str) -> dict[str, Any]:
        if not full_nights or not all_cities:
            return _fee_recovery(recommend=True)
        eff_freq = _get_experiment_effect(summary, "Night orders / assigned user")
        eff_vcm = _get_experiment_effect(summary, "Night Variable CM / assigned user")
        eff_conv = _get_experiment_effect(summary, "Night conversion")
        eff_aov = _get_experiment_effect(summary, "Night AOV / order")
        wk_list = summary.get("experiment_weekly", [])
        w9 = wk_list[0] if wk_list else None
        w16 = wk_list[-1] if wk_list else None

        sim16 = _run_sim(new_fee=25.0, store_counts=DEFAULT_16_STORES, demand_change_pct=0.0)
        s16 = sim16["summary"]

        ctx_new = _sync_ctx(
            topic="delivery_fee", eff_cities=eff_cities, eff_period="Night",
            eff_scope=eff_scope, eff_wr=eff_wr,
            rec="Restore the ₹25 delivery fee (end the free-delivery waiver).",
            scenario_params={"new_fee": 25.0, "total_stores": 16, "store_counts": DEFAULT_16_STORES, "demand_change_pct": 0.0},
            last_subject="delivery_fee",
            stat_result={
                "label": "Free-delivery effect on night orders / assigned user (ITT)",
                "metric": "orders_per_user",
                "p_value": eff_freq["p_value"] if eff_freq else None,
                "ci_low": eff_freq["ci_low"] if eff_freq else None,
                "ci_high": eff_freq["ci_high"] if eff_freq else None,
                "significant": bool(eff_freq and eff_freq["p_value"] < 0.05),
                "business_impact": f"Variable CM/assigned user fell by {_fmt_inr(eff_vcm['diff'], signed=True)} ({_p_label(eff_vcm['p_value'])})" if eff_vcm else "",
            },
            eff_metric="delivery_fee",
        )
        w9_s = f"+{w9['lift_pct']:.1f}%" if w9 and w9.get("lift_pct") is not None else "N/A"
        w16_s = f"{w16['lift_pct']:+.2f}% ({_p_label(w16['p_value'])})" if w16 and w16.get("lift_pct") is not None else "N/A"
        txt = (
            "**Direct answer:** **Restore the ₹25 delivery fee** (end the free-delivery waiver). "
            "Do **not** keep delivery free.\n\n"
            "**Supporting metrics (historical W9–W16, ITT):**\n"
            f"- Orders / assigned user: **{eff_freq['control']:.4f}** (control) vs **{eff_freq['treatment']:.4f}** (waiver) "
            f"— **+{eff_freq['lift_pct']:.2f}%** lift ({_p_label(eff_freq['p_value'])})\n"
            f"- Variable CM / assigned user: **{_fmt_inr(eff_vcm['control'])}** vs **{_fmt_inr(eff_vcm['treatment'])}** "
            f"(**{_fmt_inr(eff_vcm['diff'], signed=True)}**, {_p_label(eff_vcm['p_value'])})\n"
            f"- Conversion diff: **{eff_conv['diff']:+.2f} pp** ({_p_label(eff_conv['p_value'])}, not significant) · "
            f"AOV diff: **{_fmt_inr(eff_aov['diff'], signed=True)}** ({_p_label(eff_aov['p_value'])}, not significant)\n"
            f"- Weekly lift faded from **{w9_s}** in W9 to **{w16_s}** in W16\n"
            f"- **Fee recovery alone (conditional, unchanged volume):** **{_fmt_lakh(s16['recovered_fees_at_actual_vol'])}** "
            "(only waiver-group orders add new revenue; control already paid ₹25).\n\n"
            "**Assumptions & limitations:** Projections assume unchanged demand unless shocked; "
            "the experiment tested the fee waiver vs ₹25, not night delivery vs no night delivery. "
            "Statistical significance in order lift does **not** imply positive business value."
        )
        return _resp(
            txt, "results/summary.json + src/simulator.py",
            metric="recovered_fees_at_actual_vol", value=float(s16["recovered_fees_at_actual_vol"]),
            unit="INR", scope="recommendation", filters_used=_format_scope_summary(ctx_new),
            calculation="Order-by-order fee delta (25 - actual_delivery_fee); ITT Welch t-tests",
            intent="recommendation", ctx_override=ctx_new,
        )

    def _answer_night_owl_rec(eff_cities: list[str], eff_wr: tuple[int, int] | None, eff_scope: str) -> dict[str, Any]:
        pn = _apply_filters(delivered, "post", None, eff_cities, None, None, "Night", None)
        var_cm = float(pn["var_cm"].mean()) if len(pn) else 0.0
        full_cm = float(pn["full_cm"].mean()) if len(pn) else 0.0
        tot_cm = float(pn["full_cm"].sum()) if len(pn) else 0.0
        sn_cost = float(pn["night_store_cost"].mean()) if len(pn) else 0.0
        sim12 = _run_sim(new_fee=25.0, store_counts=TARGET_12_STORES, demand_change_pct=0.0)["summary"]
        sc_df = _load_csv_safe("scenarios.csv")
        ctx_new = _sync_ctx(
            topic="night_owl", eff_cities=eff_cities, eff_period="Night",
            eff_scope=eff_scope, eff_wr=eff_wr,
            rec="Keep Night Owl as a paid-delivery pilot with 12 stores (restore ₹25 fee; consolidate 2 stores each in Hyderabad & Gurugram).",
            scenario_params={"new_fee": 25.0, "total_stores": 12, "store_counts": TARGET_12_STORES, "demand_change_pct": 0.0},
            last_subject="night_owl", eff_metric="cm_per_order",
        )
        txt = (
            "**Direct answer:** **Continue Night Owl selectively as a paid-delivery pilot — do not shut it down blindly, and do not expand.** "
            "Restore the **₹25 delivery fee** and consolidate from **16 to 12 night stores** (reducing Hyderabad and Gurugram from 4 to 2 stores each).\n\n"
            "**Supporting metrics (historical W9–W16):**\n"
            f"- Orders: **{len(pn):,}** deliveries · Variable CM: **{_fmt_inr(var_cm, signed=True)}/order**\n"
            f"- Fixed night store cost: **{_fmt_inr(sn_cost)}/order** · Full CM: **{_fmt_inr(full_cm, signed=True)}/order** (**{_fmt_lakh(tot_cm)}** total)\n"
            f"- **Conditional base projection (₹25 fee, 12 stores, 0% demand loss):** **{_fmt_lakh(sim12['simulated_cm_total'])}** "
            f"(**{_fmt_inr(sim12['simulated_cm_per_order'], signed=True)}/order**), break-even max demand drop **{sim12['breakeven_max_demand_drop_pct']:.1f}%**.\n\n"
            "**Assumptions & risks:** Not guaranteed profit — if waiver lift reverses **and** half of Hyderabad/Gurugram orders are lost, "
            "the scenario turns negative. Monitor order retention and SLA before expanding. "
            "Note: the A/B test evaluated the fee waiver, not night delivery vs shutting the service down."
        )
        return _resp(
            txt, "results/period_economics.csv + results/scenarios.csv",
            metric="cm_per_order", value=full_cm, unit="INR", scope="recommendation",
            filters_used=_format_scope_summary(ctx_new),
            calculation="AVG(var_cm), AVG(full_cm), and simulate_night_economics(fee=25, 12 stores)",
            table=sc_df, intent="recommendation", ctx_override=ctx_new,
        )

    def _answer_city_priority() -> dict[str, Any]:
        ce = _load_csv_safe("city_economics.csv")
        if ce is None or ce.empty:
            return _resp("City economics summary is unavailable.", "empty_data", scope="empty", intent="recommendation")
        ce_sorted = ce.sort_values("full_cm", ascending=False).reset_index(drop=True)
        top_c, bot_c = ce_sorted.iloc[0], ce_sorted.iloc[-1]
        ctx_new = _sync_ctx(
            topic="city_priority", eff_cities=[], eff_period="Night", eff_scope="post", eff_wr=None,
            rec="Protect Bengaluru & Mumbai (near break-even density); consolidate night footprint in Gurugram & Hyderabad.",
            last_subject="city_priority", eff_metric="cm_per_order",
        )
        txt = (
            "**Direct answer:** **Prioritize Bengaluru and Mumbai** for ongoing night operations; "
            "**consolidate Hyderabad and Gurugram** from 4 to 2 night stores each.\n\n"
            "**Why:**\n"
            f"- **Best density:** **{top_c['city']}** averages **{top_c['orders_per_store_night']:.1f}** orders/store-night "
            f"(vs **{top_c['breakeven_orders_per_sn']:.1f}** break-even), full CM **{_fmt_inr(top_c['full_cm'], signed=True)}/order**.\n"
            f"- **Weakest density:** **{bot_c['city']}** averages **{bot_c['orders_per_store_night']:.1f}** orders/store-night "
            f"(vs **{bot_c['breakeven_orders_per_sn']:.1f}** break-even), full CM **{_fmt_inr(bot_c['full_cm'], signed=True)}/order**.\n"
            "- Variable CM is positive in all four cities; **fixed-cost dilution** drives the city gap."
        )
        tbl = ce_sorted[["city", "orders", "night_stores", "orders_per_store_night", "breakeven_orders_per_sn", "var_cm", "full_cm"]].round(2)
        return _resp(
            txt, "results/city_economics.csv", metric="cm_per_order", value=float(top_c["full_cm"]),
            unit="INR", scope="recommendation", filters_used=_format_scope_summary(ctx_new),
            calculation="Ranked by historical night full CM/order (W9–W16)",
            table=tbl, intent="recommendation", ctx_override=ctx_new,
        )

    def _answer_store_consolidation() -> dict[str, Any]:
        se = _load_csv_safe("store_economics.csv")
        if se is None or se.empty:
            return _resp("Store economics table is unavailable.", "empty_data", scope="empty", intent="store_optimization")
        pn_se = se[se["period"].eq("Night")].sort_values("full_cm", ascending=True).reset_index(drop=True) if "period" in se.columns else se.sort_values("full_cm", ascending=True).reset_index(drop=True)
        bottom4 = pn_se.head(4)
        s_ids = ", ".join(bottom4["store_id"].astype(str).tolist())
        save_4 = 4 * 56 * 2300.0
        ctx_new = _sync_ctx(
            topic="store_consolidation", eff_cities=[], eff_period="Night", eff_scope="post", eff_wr=None,
            rec=f"Consolidate the 4 lowest-density night stores ({s_ids}) if shift costs are avoidable.",
            scenario_params={"new_fee": 25.0, "total_stores": 12, "store_counts": TARGET_12_STORES, "demand_change_pct": 0.0},
            last_subject="store_consolidation", eff_metric="cm_per_order",
        )
        txt = (
            f"**Direct answer:** **Consolidate 4 night stores** — starting with the lowest-margin/lowest-density stores: **{s_ids}**.\n\n"
            "**Supporting metrics (historical W9–W16, night):**\n"
            f"- Avoidable shift cost saving (4 stores × 56 nights × ₹2,300): **{_fmt_lakh(save_4)}** over 8 weeks.\n"
            "- **Assumption:** Requires that shift/staffing costs are actually avoidable and surviving stores can absorb demand without breaching SLA."
        )
        cols = [c for c in ["store_id", "city", "orders", "orders_per_store_night", "var_cm", "full_cm"] if c in pn_se.columns]
        return _resp(
            txt, "results/store_economics.csv", metric="store_cost_savings", value=float(save_4),
            unit="INR", scope="recommendation", filters_used=_format_scope_summary(ctx_new),
            calculation="4 * 56 nights * ₹2,300/store-night", table=pn_se[cols].head(8).round(2),
            intent="store_optimization", ctx_override=ctx_new,
        )

    def _answer_scenario(
        new_fee: float,
        store_counts: dict[str, int],
        dem_pct: float,
        eff_cities: list[str],
        eff_wr: tuple[int, int] | None,
        eff_scope: str,
        note_prefix: str = "",
    ) -> dict[str, Any]:
        if not full_nights:
            return _clarify("The simulator only supports the full eight-week period (W9–W16), "
                            "night orders, all stores and both groups within each selected city. "
                            "Would you like that full-period projection?", "simulation_scope")
        res = _run_sim(new_fee=new_fee, store_counts=store_counts, demand_change_pct=dem_pct)
        s = res["summary"]
        co = res["city_outcomes"]
        total_stores = int(s["total_active_stores"])
        cur_ctx.update(recommendation=None, last_statistical_result=None)
        ctx_new = _sync_ctx(
            topic="scenario", eff_cities=eff_cities, eff_period="Night",
            eff_scope=eff_scope, eff_wr=eff_wr,
            scenario_params={"new_fee": new_fee, "total_stores": total_stores, "store_counts": store_counts, "demand_change_pct": dem_pct},
            last_subject="scenario", eff_metric="simulated_cm_total",
        )
        scope_tbl = co[co["city"].isin(eff_cities)] if eff_cities else co
        focus_cur = float(scope_tbl["current_cm_total"].sum())
        focus_sim = float(scope_tbl["simulated_cm_total"].sum())
        focus_ord = float(scope_tbl["simulated_orders"].sum())
        focus_fee_rec = float(scope_tbl["fee_delta_at_actual_vol"].sum())
        focus_cpo = (focus_sim / focus_ord) if focus_ord > 0 else None
        scope_name = ", ".join(eff_cities) if eff_cities else f"All 4 cities ({total_stores} stores)"

        extra_all = ""
        if eff_cities:
            extra_all = f"\n- *Company-wide ({total_stores} stores, same levers):* **{_fmt_lakh(s['simulated_cm_total'])}** (vs baseline **{_fmt_lakh(s['current_cm_total'])}**)."

        txt = (
            f"{note_prefix}**Conditional Projection — {scope_name}** "
            f"(fee = **₹{new_fee:g}**, demand = **{dem_pct:+g}%**, **{total_stores}** total active night stores):\n\n"
            f"- **Historical actual CM (W9–W16):** **{_fmt_lakh(focus_cur)}**\n"
            f"- **Projected 8-week CM:** **{_fmt_inr(focus_sim)}** "
            f"({_fmt_inr(focus_cpo, signed=True)}/order across ~**{focus_ord:,.0f}** orders; change: **{_fmt_lakh(focus_sim - focus_cur, signed=True)}**)\n"
            f"- **Incremental fee recovery at actual volume:** **{_fmt_inr(focus_fee_rec)}** "
            f"*(order-by-order `new_fee − actual_delivery_fee`, never double-counting control orders)*"
            f"{extra_all}\n\n"
            "**Limitation:** This is a **conditional simulation**, not guaranteed profit. "
            "It assumes constant variable basket economics and avoidable fixed costs for any closed stores."
        )
        tbl_cols = ["city", "active_stores", "simulated_orders", "fee_delta_at_actual_vol", "simulated_cm_per_order", "simulated_cm_total"]
        return _resp(
            txt, "src/simulator.py", metric="simulated_cm_total",
            value=float(focus_sim if eff_cities else s["simulated_cm_total"]),
            unit="INR", scope="simulation", filters_used=_format_scope_summary(ctx_new),
            calculation="Order-by-order fee delta (new_fee - actual_delivery_fee); simulated_orders = actual * (1 + demand_pct/100)",
            table=scope_tbl[tbl_cols].round(2), intent="scenario", ctx_override=ctx_new,
        )

    def _answer_halo_or_habit(kind: str) -> dict[str, Any]:
        if kind == "halo":
            did = _get_experiment_effect(summary, "Day order change")
            day_ord = _get_experiment_effect(summary, "Day orders / assigned user")
            coh = _load_csv_safe("customer_cohorts.csv")
            ctx_new = _sync_ctx(
                topic="halo", eff_cities=[], eff_period="Day", eff_scope="post", eff_wr=None,
                last_subject="daytime_halo",
                stat_result={
                    "label": "Daytime order change (post - pre) DiD ITT",
                    "metric": "day_order_did",
                    "p_value": did["p_value"] if did else None,
                    "ci_low": did["ci_low"] if did else None,
                    "ci_high": did["ci_high"] if did else None,
                    "significant": bool(did and did["p_value"] < 0.05),
                    "business_impact": "Small point estimate; 95% CI spans zero, so no reliable daytime halo or cannibalization is established.",
                },
                eff_metric="orders",
            )
            txt = (
                "**Direct answer:** **No statistically significant evidence of a daytime halo effect** (nor cannibalization) from the free-delivery test.\n\n"
                "**Supporting metrics (causal ITT, W9–W16):**\n"
                f"- Post-launch day orders / assigned user: **{day_ord['control']:.3f}** (control) vs **{day_ord['treatment']:.3f}** (free delivery) "
                f"— diff **{day_ord['diff']:+.3f}** (95% CI `[{day_ord['ci_low']:.3f}, {day_ord['ci_high']:.3f}]`, {_p_label(day_ord['p_value'])})\n"
                f"- Difference-in-Differences (post − pre day orders/user): **{did['diff']:+.4f}** (95% CI `[{did['ci_low']:.4f}, {did['ci_high']:.4f}]`, {_p_label(did['p_value'])})\n\n"
                "**Correlation vs causation:** Comparing night buyers vs day-only buyers is **observational** and confounded by self-selection; "
                "use the randomized ITT / DiD estimate above for causal inference."
            )
            return _resp(
                txt, "results/summary.json + results/customer_cohorts.csv",
                metric="day_order_did", value=float(did["diff"]) if did else None,
                unit="orders/user", scope="experiment", filters_used=_format_scope_summary(ctx_new),
                calculation="ITT Welch t-test on (post_day_orders - pre_day_orders) per assigned user",
                table=coh, intent="customer_behaviour", ctx_override=ctx_new,
            )

        # habit
        rep = summary.get("night_repeat_rate_pct")
        wk_list = summary.get("experiment_weekly", [])
        w9 = wk_list[0] if wk_list else None
        w16 = wk_list[-1] if wk_list else None
        val_info = summary.get("experiment_validity", {})
        ctx_new = _sync_ctx(
            topic="habit", eff_cities=[], eff_period="Night", eff_scope="post", eff_wr=None,
            last_subject="night_habit",
            stat_result={
                "label": "Novelty decay (Late W13–16 minus Early W9–12 orders/user)",
                "metric": "late_minus_early_diff",
                "p_value": val_info.get("late_minus_early_p"),
                "ci_low": val_info.get("late_minus_early_ci_low"),
                "ci_high": val_info.get("late_minus_early_ci_high"),
                "significant": bool(val_info.get("late_minus_early_p", 1.0) < 0.05),
                "business_impact": "Initial free-delivery boost decayed sharply by week 16.",
            },
            eff_metric="repeat_rate",
        )
        txt = (
            "**Direct answer:** **Mixed evidence — high repeat among adopters, but the free-delivery habit effect faded.**\n\n"
            "**Supporting metrics (historical W9–W16):**\n"
            f"- Night repeat rate (2+ night orders among night buyers): **{rep:.2f}%** — shows strong engagement **among adopters** (not all assigned users).\n"
            f"- Free-delivery lift decayed from **+{w9['lift_pct']:.1f}%** (W9) to **{w16['lift_pct']:+.2f}%** (W16, {_p_label(w16['p_value'])}).\n"
            f"- Late minus Early paired diff: **{val_info['late_minus_early_diff']*1000:.2f} orders / 1,000 users** ({_p_label(val_info['late_minus_early_p'])}).\n\n"
            "**Interpretation:** Do not confuse **orders per buyer** (conditional on adopting) with **orders per assigned customer** (ITT), "
            "and do not treat an 8-week repeat rate as proof of permanent causal habit."
        )
        return _resp(
            txt, "results/summary.json + results/customer_freq_dist.csv",
            metric="repeat_rate", value=float(rep) if rep is not None else None,
            unit="%", scope="post", filters_used=_format_scope_summary(ctx_new),
            calculation="Share of night buyers with >= 2 night orders; paired Late-Early ITT test",
            intent="customer_behaviour", ctx_override=ctx_new,
        )

    fee_input = _extract_fee_sim(ql)
    demand_input = _extract_demand_pct(ql)
    if (fee_input is not None and fee_input < 0) or re.search(r"[-−]\s*₹\s*\d|(?:fee|charge) (?:to )?(?:negative|minus)\b", ql):
        return _clarify("Delivery fees cannot be negative.", "invalid_scenario")
    if demand_input is not None and demand_input < -100:
        return _clarify("Demand cannot decrease by more than 100%.", "invalid_scenario")
    if intent == "scenario" and re.search(r"\b(?:close|shut|consolidate)\b.*\bstores?\b", ql) and _extract_closed_stores(ql) is None:
        return _clarify("Specify the number of night stores to close using digits.", "invalid_scenario")
    if intent == "scenario" and "demand" in ql and "%" in ql and demand_input is None:
        return _clarify("Specify a demand increase or decrease and a percentage.", "invalid_scenario")
    if "limitations" in ql and "recommendation" in ql:
        return _resp("The experiment compared free delivery with ₹25 over eight weeks. "
                     "It cannot establish long-term demand or the effect of launching night service. "
                     "Fee recovery assumes unchanged orders. Store savings depend on avoidable shifts.",
                     "results/summary.json", intent="follow_up", ctx_override=prev_ctx)

    effect_names = {
        "conversion": "Night conversion", "frequency": "Night orders / assigned user",
        "aov": "Night AOV / order", "var_cm_user": "Night Variable CM / assigned user",
        "full_cm_user": "Night Full CM / assigned user",
        "var_cm_order": "Night Variable CM / order", "full_cm_order": "Night Full CM / order",
    }
    outcome = {"var_cm": "var_cm_user", "cm_per_order": "full_cm_user",
               "total_cm": "full_cm_user", "experiment_lift_pct": "frequency",
               "aov_comparison": "aov"}.get(metric, metric)
    if outcome in ("var_cm_user", "full_cm_user") and re.search(r"(?:per|/) order", ql):
        outcome = outcome.replace("_user", "_order")
    significance = bool(re.search(r"\bsignifican(?:tly|t|ce)\b|\bp[- ]?value\b|confidence interval", ql))
    causal = bool(re.search(r"\b(?:did|effect|impact|increase|improve|change|affect|reduce)\b", ql)
                  and re.search(r"free delivery|experiment|treatment", ql))
    if outcome in effect_names and (significance or causal or (
        refinement and prior_topic == "experiment" and prev_ctx["last_statistical_result"]
        and not re.search(r"\b(?:treatment|control)\b", ql)
    )):
        if not all_cities or period == "Day" or hours or store_id or date_range or (
            week_range and week_range != (9, 16)
        ) or explicit_scope in ("pre", "all"):
            return _clarify("The verified test covers all cities, W9–W16 nights and both groups. "
                            "Would you like that comparison?", "experiment_scope")
        row = _get_experiment_effect(summary, effect_names[outcome])
        if not row:
            return _clarify("No verified test is available for this outcome.")
        significant = row["p_value"] < 0.05
        stat = dict(row, label=row["metric"], metric=outcome, significant=significant)
        cur_ctx.update(topic="experiment", metric=outcome, period="Night", arm=None,
                       last_statistical_result=stat)
        direction = "increase" if row["diff"] > 0 else "decrease"
        verdict = f"Statistically significant {direction}" if significant else "No — not statistically significant"
        suffix = "%" if outcome == "conversion" else ""
        unit = "percentage points" if suffix else ("orders/user" if outcome == "frequency" else "INR")
        p = row["p_value"]
        p_text = f"p = {p:.3f}" if p >= .001 else _p_label(p)
        return _resp(
            f"**{verdict} at the 5% level** for {row['metric']} (W9–W16, all cities). "
            f"Control {row['control']:.2f}{suffix}, treatment {row['treatment']:.2f}{suffix}. "
            f"Difference {row['diff']:+.3f} {unit}, 95% CI [{row['ci_low']:+.3f}, "
            f"{row['ci_high']:+.3f}] {unit}, {p_text}. "
            "Statistical significance alone does not establish profitability.",
            "results/summary.json", metric=outcome, value=row["diff"], unit=unit,
            scope="experiment", filters_used=_format_scope_summary(cur_ctx),
            calculation=row["method"], intent="experiment")
    if significance and not metric:
        intent = "follow_up"

    if intent == "follow_up":
        if not has_ctx:
            return _resp(
                "I'm not sure what you're referring to yet. Ask a starting question such as "
                "**\"Should we keep the delivery fee or not?\"**, **\"Why is Night Owl unprofitable?\"**, or **\"Compare Bengaluru and Hyderabad night orders.\"**",
                "clarification", scope="clarification", intent="clarification", clarification=True,
            )

        eff_cities, eff_period, eff_wr, eff_scope = _effective_filters(prev_ctx.get("period") or "Night")

        if prior_topic == "experiment" and prev_ctx["last_statistical_result"] and re.search(r"\b(?:why|simpler|explain)\b", ql):
            sr = prev_ctx["last_statistical_result"]
            relation = "below" if sr["significant"] else "at or above"
            return _resp(f"For {sr['label']}, the p-value ({_p_label(sr['p_value'])}) is "
                         f"{relation} the 5% threshold. The test measures evidence of a difference. "
                         "Profitability also depends on margins and costs.", "results/summary.json",
                         scope="experiment", filters_used=_format_scope_summary(prev_ctx),
                         intent="follow_up", ctx_override=prev_ctx)

        # 1) "Explain that in simpler terms."
        if re.search(r"\bsimpler\b|\bsimple\b|\bsimplify\b", ql):
            topic = prev_ctx.get("topic")
            if topic == "delivery_fee":
                msg = (
                    "**In simple terms:** Giving free delivery made people order a bit more at first, "
                    "but Zippto gave up **₹25 on every free order** — losing more money overall. "
                    "By Week 16 the extra orders disappeared, so bringing back the ₹25 fee saves money without hurting a lasting habit."
                )
            elif topic == "night_owl":
                msg = (
                    "**In simple terms:** Each night order makes money on the groceries and rider fee (**+₹48.71**), "
                    "but keeping **16 dark stores open** costs too much (**₹70.23/order**). "
                    "Charging ₹25 and closing 4 low-order stores can turn the loss positive — *if* orders don't drop too much."
                )
            elif topic in ("halo", "habit", "experiment"):
                msg = (
                    "**In simple terms:** The data shows a short-lived bump in night orders from free delivery, "
                    "not strong proof that it drove extra daytime shopping or created a lasting habit."
                )
            else:
                msg = (
                    f"**In simple terms:** The previous answer focused on **{prev_ctx.get('topic') or prev_ctx.get('metric') or 'Night Owl'}** "
                    f"({_format_scope_summary(prev_ctx)}). Ask **\"Why?\"** or **\"What about Hyderabad?\"** to dig deeper."
                )
            return _resp(msg, "conversational_context", scope=prev_ctx.get("scope") or "post",
                         filters_used=_format_scope_summary(prev_ctx), intent="follow_up", ctx_override=prev_ctx)

        # 2) "Is it statistically significant?"
        if significance:
            sr = prev_ctx.get("last_statistical_result")
            if sr and sr.get("p_value") is not None:
                sig_word = "Yes — statistically significant" if sr["significant"] else "No — not statistically significant"
                ci_txt = f"95% CI `[{sr['ci_low']:.4f}, {sr['ci_high']:.4f}]`" if (sr.get("ci_low") is not None and sr.get("ci_high") is not None) else ""
                biz = f"\n- **Business significance:** {sr['business_impact']}" if sr.get("business_impact") else ""
                txt = (
                    f"**{sig_word}** (α = 0.05) for **{sr['label']}**:\n"
                    f"- **{_p_label(sr['p_value'])}** {ci_txt}{biz}\n\n"
                    "*Remember: statistical significance measures whether the difference is unlikely due to chance — not whether it is profitable.*"
                )
                return _resp(txt, "results/summary.json", metric=sr.get("metric"), value=float(sr["p_value"]),
                             unit="p-value", scope="experiment", filters_used=_format_scope_summary(prev_ctx),
                             intent="follow_up", ctx_override=prev_ctx)
            return _resp(
                "The previous answer was not a statistical hypothesis test. Ask about the **experiment lift**, "
                "**daytime halo**, or **free delivery impact** to inspect p-values and 95% confidence intervals.",
                "clarification", scope="clarification", intent="clarification", clarification=True, ctx_override=prev_ctx,
            )

        # 3) "How much would we save?"
        if re.search(r"\bhow\s+much\s+(?:would|could|can|will)\s+we\s+save\b|\bsavings\b", ql):
            if prior_topic != "delivery_fee":
                return _clarify("Which change should I evaluate for savings?")
            return _fee_recovery()

        # 4) "Why?"
        if re.fullmatch(r"(?:why|how so)[.?!]*", ql):
            topic = prev_ctx.get("topic")
            if topic == "metric":
                rows = _apply_filters(delivered, scope, week_range, cities, store_id, hours, period, arm)
                val, unit, fmt, formula = _compute_metric(rows, prev_ctx["metric"])
                return _resp(f"{fmt} comes from {formula} across {len(rows):,} orders ({flt_desc}). "
                             "This calculation alone cannot establish cause.", "data/processed/facts.csv",
                             metric=prev_ctx["metric"], value=val, unit=unit, calculation=formula,
                             filters_used=flt_desc, scope=scope, intent="follow_up")
            if topic == "delivery_fee" and (not full_nights or not all_cities):
                return _fee_recovery(recommend=True)
            if topic == "delivery_fee":
                eff_freq = _get_experiment_effect(summary, "Night orders / assigned user")
                eff_vcm = _get_experiment_effect(summary, "Night Variable CM / assigned user")
                wk_list = summary.get("experiment_weekly", [])
                w9, w16 = (wk_list[0], wk_list[-1]) if wk_list else (None, None)
                ctx_new = _sync_ctx(
                    eff_cities=eff_cities, eff_period="Night", eff_scope=eff_scope, eff_wr=eff_wr,
                    stat_result={
                        "label": "Free-delivery effect on Variable CM / assigned user (ITT)",
                        "metric": "var_cm_user",
                        "p_value": eff_vcm["p_value"] if eff_vcm else None,
                        "ci_low": eff_vcm["ci_low"] if eff_vcm else None,
                        "ci_high": eff_vcm["ci_high"] if eff_vcm else None,
                        "significant": bool(eff_vcm and eff_vcm["p_value"] < 0.05),
                        "business_impact": f"Each assigned user lost {_fmt_inr(abs(eff_vcm['diff']))} in variable margin." if eff_vcm else "",
                    },
                )
                txt = (
                    "**Why restore the ₹25 delivery fee?**\n"
                    f"1. **Margin erosion outweighs volume lift:** Orders/assigned user rose **+{eff_freq['lift_pct']:.2f}%** "
                    f"({_p_label(eff_freq['p_value'])}), but variable CM/assigned user fell **{_fmt_inr(eff_vcm['diff'], signed=True)}** "
                    f"(from **{_fmt_inr(eff_vcm['control'])}** to **{_fmt_inr(eff_vcm['treatment'])}**, {_p_label(eff_vcm['p_value'])}).\n"
                    f"2. **Novelty faded:** Weekly lift dropped from **+{w9['lift_pct']:.1f}%** (W9) to **{w16['lift_pct']:+.2f}%** (W16, {_p_label(w16['p_value'])}).\n"
                    "3. **No basket/conversion compensation:** AOV and conversion differences are not statistically significant."
                )
                return _resp(txt, "results/summary.json", metric="var_cm_user", value=float(eff_vcm["diff"]),
                             unit="INR", scope="experiment", filters_used=_format_scope_summary(ctx_new),
                             intent="follow_up", ctx_override=ctx_new)
            if topic == "night_owl" or prev_ctx.get("metric") == "cm_per_order":
                pn = _apply_filters(delivered, eff_scope, eff_wr, eff_cities, None, None, "Night", None)
                var_cm = float(pn["var_cm"].mean())
                sc = float(pn["night_store_cost"].mean())
                fcm = float(pn["full_cm"].mean())
                txt = (
                    f"**Why?** For **{', '.join(eff_cities) if eff_cities else 'All 4 cities'}** (Night), "
                    f"each order earns **{_fmt_inr(var_cm, signed=True)}** variable CM before store costs, "
                    f"but carries **{_fmt_inr(sc)}** in fixed store-night cost — leaving **{_fmt_inr(fcm, signed=True)}/order** full CM."
                )
                return _resp(txt, "results/period_economics.csv", metric="cm_per_order", value=fcm,
                             unit="INR", scope=eff_scope, filters_used=_format_scope_summary(prev_ctx),
                             intent="follow_up", ctx_override=prev_ctx)
            return _resp(
                f"I don't have a deeper causal explanation stored for **{prev_ctx.get('topic') or prev_ctx.get('metric') or 'that topic'}**. "
                "Try asking **\"Why is Night Owl unprofitable?\"** or **\"Why is Hyderabad losing money?\"**.",
                "clarification", scope="clarification", intent="clarification", clarification=True, ctx_override=prev_ctx,
            )

        # 5) "Should it be kept or not?" / "What if we remove it?"
        if re.search(r"\bshould\s+(?:it|that|this)\s+be\s+kept\b|\bshould\s+we\s+(?:keep|remove|drop|restore)\s+(?:it|that)\b", ql):
            if prev_ctx.get("topic") == "delivery_fee":
                return _answer_delivery_fee_rec(eff_cities, eff_wr, eff_scope)
            if prev_ctx.get("topic") == "night_owl":
                return _answer_night_owl_rec(eff_cities, eff_wr, eff_scope)
            return _resp(
                "Could you clarify what **\"it\"** refers to — the **₹25 delivery fee** or the **Night Owl service**?",
                "clarification", scope="clarification", intent="clarification", clarification=True, ctx_override=prev_ctx,
            )

        if re.search(r"\bwhat\s+if\s+we\s+(?:remove|drop|waive|eliminate)\s+(?:it|that)\b", ql):
            if prev_ctx.get("topic") == "delivery_fee":
                sp = prev_ctx.get("scenario_params") or {}
                return _answer_scenario(
                    new_fee=0.0, store_counts=sp.get("store_counts") or DEFAULT_16_STORES,
                    dem_pct=sp.get("demand_change_pct", 0.0), eff_cities=eff_cities,
                    eff_wr=eff_wr, eff_scope=eff_scope,
                    note_prefix="*(Removing the delivery fee → fee = ₹0)*\n\n",
                )
            return _resp(
                "Could you clarify what you want to remove (e.g., **the ₹25 delivery fee** or **4 night stores**)?",
                "clarification", scope="clarification", intent="clarification", clarification=True, ctx_override=prev_ctx,
            )

        # 6) "Compare it with <city>"
        if re.search(r"\bcompare\s+(?:it|that|this)\s+with\b", ql) and cities:
            prev_cities = prev_ctx.get("cities") or []
            if prev_cities:
                pair = list(dict.fromkeys(prev_cities + cities))
                m_use = prev_ctx.get("metric") or "cm_per_order"
                if prior_topic != "metric":
                    return _clarify("Which historical metric should I compare?")
                eff_period = period
                sub_cmp = _apply_filters(delivered, eff_scope, eff_wr, pair, None, hours, eff_period, arm)
                tbl = _agg_table(sub_cmp, "city", m_use)
                ctx_new = _sync_ctx(eff_cities=pair, eff_period=eff_period, eff_scope=eff_scope, eff_wr=eff_wr, eff_metric=m_use)
                return _resp(
                    f"Comparison of **{_metric_label(m_use)}** across **{', '.join(pair)}** ({eff_period}):",
                    "data/processed/facts.csv", metric=m_use, dimensions=["city"],
                    filters_used=_format_scope_summary(ctx_new), scope=eff_scope, table=tbl,
                    comparison={"dimension": "city", "entities": pair}, intent="follow_up", ctx_override=ctx_new,
                )
            return _resp(
                f"Which city would you like to compare with **{', '.join(cities)}**?",
                "clarification", scope="clarification", intent="clarification", clarification=True, ctx_override=prev_ctx,
            )

        if refinement and prior_topic == "delivery_fee" and (not full_nights or not cities):
            return _fee_recovery()
        if re.search(r"\bwhat\s+about\b|\band\s+[a-z]+\??$|\bhow\s+about\b", ql) and cities:
            topic = prev_ctx.get("topic")
            if topic in ("delivery_fee", "scenario", "store_consolidation", "city_priority", "night_owl"):
                sp = prev_ctx.get("scenario_params") or {}
                new_fee = float(sp.get("new_fee", 25.0))
                dem_pct = float(sp.get("demand_change_pct", 0.0))
                sc_cfg = sp.get("store_counts") or DEFAULT_16_STORES
                ce = _load_csv_safe("city_economics.csv")
                c_name = cities[0]
                c_row = ce[ce["city"].eq(c_name)].iloc[0] if (ce is not None and not ce.empty and c_name in set(ce["city"])) else None
                note = ""
                if c_row is not None:
                    note = (
                        f"**{c_name} historical snapshot (W9–W16 Night):** "
                        f"**{int(c_row['orders']):,}** orders · **{c_row['orders_per_store_night']:.1f}** orders/store-night "
                        f"(vs **{c_row['breakeven_orders_per_sn']:.1f}** break-even) · "
                        f"Var CM **{_fmt_inr(c_row['var_cm'], signed=True)}/order** · "
                        f"Full CM **{_fmt_inr(c_row['full_cm'], signed=True)}/order**.\n\n"
                    )
                return _answer_scenario(
                    new_fee=new_fee, store_counts=sc_cfg, dem_pct=dem_pct,
                    eff_cities=cities, eff_wr=eff_wr, eff_scope=eff_scope, note_prefix=note,
                )
            # Metric follow-up with city override
            m_use = prev_ctx.get("metric") or "orders"
            sub_c = _apply_filters(delivered, eff_scope, eff_wr, cities, None, None, eff_period, arm)
            val, unit, fmt, formula = _compute_metric(sub_c, m_use)
            ctx_new = _sync_ctx(eff_cities=cities, eff_period=eff_period, eff_scope=eff_scope, eff_wr=eff_wr, eff_metric=m_use)
            return _resp(
                f"**{_metric_label(m_use)}** for **{', '.join(cities)}** ({eff_period}): **{fmt}** ({len(sub_c):,} delivered orders).",
                "data/processed/facts.csv", metric=m_use, value=val, unit=unit,
                filters_used=_format_scope_summary(ctx_new), scope=eff_scope, calculation=formula,
                intent="follow_up", ctx_override=ctx_new,
            )

    if intent == "recommendation":
        eff_cities, eff_period, eff_wr, eff_scope = _effective_filters("Night")
        if re.search(r"\bdelivery\s+fee\b|\bfree\s+delivery\b|\bfree\b|\brestore\b", ql) and not re.search(r"\bnight\s+owl\b", ql):
            return _answer_delivery_fee_rec(eff_cities, eff_wr, eff_scope)
        if re.search(r"\bcities\b|\bcity\b|\bprioritize\b", ql):
            return _answer_city_priority()
        if re.search(r"\bstores?\b|\bconsolidat", ql):
            return _answer_store_consolidation()
        return _answer_night_owl_rec(eff_cities, eff_wr, eff_scope)

    if intent == "store_optimization":
        return _answer_store_consolidation()

    if intent == "customer_behaviour":
        if re.search(r"\bhalo\b|\bcannibaliz|\bduring\s+the\s+day\b|\bat\s+day\b", ql):
            return _answer_halo_or_habit("halo")
        return _answer_halo_or_habit("habit")

    if intent == "explanation":
        eff_cities, eff_period, eff_wr, eff_scope = _effective_filters("Night")
        if re.search(r"\bunprofitable\b|\blosing\s+money\b", ql) and not cities:
            pn = _apply_filters(delivered, "post", None, [], None, None, "Night", None)
            var_cm = float(pn["var_cm"].mean())
            sc = float(pn["night_store_cost"].mean())
            fcm = float(pn["full_cm"].mean())
            tot_cm = float(pn["full_cm"].sum())
            ctx_new = _sync_ctx(topic="night_owl", eff_cities=[], eff_period="Night", eff_scope="post", eff_wr=None,
                                last_subject="night_owl_profitability", eff_metric="cm_per_order")
            txt = (
                "**Direct answer:** Night Owl is unprofitable because **fixed store-night staffing costs exceed variable order contribution**.\n\n"
                "**Unit economics per night order (historical W9–W16):**\n"
                f"- Variable CM (after merchandise margin, fee, rider & packaging): **{_fmt_inr(var_cm, signed=True)}/order**\n"
                f"- Fixed night store cost (₹2,300 × 16 stores × 56 nights ÷ {len(pn):,} orders): **−{_fmt_inr(sc)}/order**\n"
                f"- **Full CM:** **{_fmt_inr(fcm, signed=True)}/order** (**{_fmt_lakh(tot_cm)}** total)\n\n"
                "**Business interpretation:** Every city earns positive variable CM; low store-night density in Hyderabad and Gurugram drives the loss."
            )
            return _resp(txt, "results/period_economics.csv (Q6)", metric="cm_per_order", value=fcm,
                         unit="INR", scope="post", filters_used=_format_scope_summary(ctx_new),
                         calculation="AVG(var_cm) - AVG(night_store_cost)", intent="explanation", ctx_override=ctx_new)

    if intent == "experiment" and re.search(r"\bsuccessful\b|\bworking\b|\bworth\s+it\b|\beffective\b|\bdid\s+free\s+delivery\s+work\b|\binterpret\b", ql):
        return _answer_delivery_fee_rec(cities, week_range, scope)

    if intent == "scenario":
        eff_cities, eff_period, eff_wr, eff_scope = _effective_filters("Night")
        sp = prev_ctx["scenario_params"] if prior_topic == "scenario" else {}
        if not full_nights and re.search(r"\bbreak[- ]?even\b", ql):
            return _clarify("This break-even model covers full W9–W16 nights only. "
                            "Would you like the full-period result?", "simulation_scope")
        if re.search(r"\bbreak[- ]?even\s+(?:demand\s+)?(?:decline|drop)\b|\bmax\s+demand\s+drop\b", ql):
            if not all_cities:
                return _clarify("The base demand threshold is company-wide. Show it?", "simulation_scope")
            s = summary["base_simulation"]
            ctx_new = _sync_ctx(topic="scenario", eff_cities=[], eff_period="Night", eff_scope="post", eff_wr=None,
                                scenario_params=sp, eff_metric="breakeven_demand_drop_pct")
            return _resp(
                f"Under the **Base scenario** (₹25 fee, 12 stores), night demand can fall by up to "
                f"**{s['breakeven_max_demand_drop_pct']:.2f}%** before 8-week contribution turns negative *(conditional projection)*.",
                "src/simulator.py", metric="breakeven_demand_drop_pct", value=float(s["breakeven_max_demand_drop_pct"]),
                unit="%", scope="simulation", calculation="100 * (1 - fixed_12 / var_cm_at_actual_vol)",
                intent="scenario", ctx_override=ctx_new,
            )
        if re.search(r"\bbreak[- ]?even\b", ql):
            pn = _apply_filters(delivered, "post", None, eff_cities, None, None, "Night", None)
            var_cm = float(pn["var_cm"].mean())
            be_all = 2300.0 / var_cm if var_cm > 0 else None
            c_lbl = ", ".join(eff_cities) if eff_cities else "All 4 cities"
            ctx_new = _sync_ctx(topic="scenario", eff_cities=eff_cities, eff_period="Night", eff_scope="post", eff_wr=None,
                                scenario_params=sp, eff_metric="breakeven_orders_per_sn")
            return _resp(
                f"**Night Store Break-Even Demand ({c_lbl}, ₹2,300/store-night):** "
                f"**{be_all:.1f} orders/store-night** at blended variable CM (**{_fmt_inr(var_cm)}/order**).",
                "results/city_economics.csv", metric="breakeven_orders_per_sn", value=be_all, unit="orders/store-night",
                scope="post", calculation="2300 / AVG(var_cm)", intent="scenario", ctx_override=ctx_new,
            )
        fee_val = fee_input
        if fee_val is None:
            fee_val = sp.get("new_fee", 25.0)
        dem_val = demand_input
        if dem_val is None:
            dem_val = float(sp.get("demand_change_pct", 0.0))
        n_close = _extract_closed_stores(ql)
        if fee_input is None and demand_input is None and n_close is None and not refinement:
            return _clarify("Specify a delivery fee, a demand percentage change or a store count.")
        if n_close is not None:
            available = sp.get("store_counts", DEFAULT_16_STORES)
            if n_close < 0 or n_close > sum(available[c] for c in (cities or canon_cities)):
                return _clarify("Cannot close more night stores than are available.", "invalid_scenario")
            sc_cfg = _store_config_for_closures(n_close, cities or None, available)
        elif sp.get("store_counts"):
            sc_cfg = dict(sp["store_counts"])
        else:
            sc_cfg = dict(DEFAULT_16_STORES)
        return _answer_scenario(
            new_fee=fee_val,
            store_counts=sc_cfg,
            dem_pct=dem_val,
            eff_cities=eff_cities,
            eff_wr=eff_wr,
            eff_scope=eff_scope,
        )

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
    if intent == "forecast":
        cur_ctx = _empty_context()
        cur_ctx.update(topic="forecast", period="Night", scope="forecast", week_range=(17, 20))
        if not all_cities or store_id or hours is not None or period == "Day" or arm or date_range:
            requested = ", ".join(cities) if not all_cities else "this selection"
            return _resp(f"No verified forecast exists for {requested}. The validated forecast covers "
                         "company-wide night orders only. Would you like to see it?", "forecast_scope",
                         scope="forecast", intent="forecast", clarification=True,
                         filters_used="Company-wide forecast available only")
        if week_range and week_range[0] < 17:
            return _clarify("Forecasts cover W17–W20 only.", "invalid_week")
        cur_ctx["week_range"] = week_range or (17, 20)
        if forecast_df is not None and len(forecast_df) > 0:
            wk_df = forecast_df.groupby(["week_num", "week_label"], as_index=False)["orders"].sum()
            if week_range is not None and week_range[0] >= 17:
                wk_df = wk_df[wk_df["week_num"].between(*week_range)]
            total = float(wk_df["orders"].sum())
            horizon = wk_df["week_label"].iloc[0]
            breakdown = ""
            if len(wk_df) > 1:
                horizon += f"–{wk_df['week_label'].iloc[-1]}"
                parts = ", ".join(f"{r.week_label}: **{r.orders:,.0f}**" for r in wk_df.itertuples())
                breakdown = f" ({parts})"
            return _resp(
                f"**Forecast Night Demand ({horizon}):** "
                f"**{total:,.0f}** orders{breakdown} using `{summary['forecast']['best_model']}`.",
                "results/forecast.csv", metric="forecast_orders", value=total, unit="orders",
                scope="forecast", intent="forecast", filters_used=_format_scope_summary(cur_ctx),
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
            f"**{_metric_label(m_use)} Comparison:** **{l1}** = **{s1}** vs **{l2}** = **{s2}** "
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
            f"**Pre- vs Post-Launch ({_metric_label(m_use)}):** Pre = **{s1}** vs Post = **{s2}**.",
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


    # 8. Experiment queries (MULTI-WEEK CUMULATIVE + CITY-SPECIFIC SUBGROUPS!)
    is_exp_q = (
        re.search(r"\bconversion\b|\bfrequency\b|\blift\b|\bexperiment\b|\bnovelty\b|\bdecay\b|\btreatment\s+effect\b", ql)
        or (metric in ("var_cm_user", "full_cm_user", "conversion", "frequency"))
        or (re.search(r"\btreatment\b|\bfree[- ]delivery\b", ql) and re.search(r"\bcontrol\b", ql))
        or (cities and re.search(r"\bdid\s+free[- ]delivery\s+increase\b", ql))
    )
    if is_exp_q and customers is not None and exp is not None:
        if store_id or hours is not None or date_range or period == "Day":
            return _clarify("Night experiment comparisons support cities and whole weeks only. "
                            "Choose a city or week range, or ask about the daytime halo.", "experiment_scope")
        if re.search(r"\bnovelty\b|\bdecay\b", ql):
            v = summary["experiment_validity"]
            return _resp(
                f"**Novelty Effect:** Paired Late (W13–16) minus Early (W9–12) change is "
                f"**{v['late_minus_early_diff']*1000:.2f} orders / 1,000 users** ({_p_label(v['late_minus_early_p'])}).",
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

        cur_ctx.update(topic="experiment", period=period or "Night")
        test_metric = outcome if outcome in effect_names else "frequency"
        if full_nights and all_cities:
            row = _get_experiment_effect(summary, effect_names[test_metric])
            if row:
                cur_ctx["last_statistical_result"] = dict(
                    row, metric=test_metric, label=row["metric"], significant=row["p_value"] < .05)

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

        if arm == "free_delivery" and metric == "frequency":
            return _resp(
                f"Treatment night frequency ({wr_lbl}{sub_tag}): {res['treat_freq']:.6f} orders/assigned user.",
                "customers.csv + experiment_assignment.csv + facts.csv",
                metric="frequency", value=res["treat_freq"], unit="orders/user",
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
            f"{_p_label(res['p_freq'])}).",
            "customers.csv + experiment_assignment.csv + facts.csv",
            metric="experiment_lift_pct", value=res["lift_freq_pct"], unit="%",
            scope="experiment_subgroup" if res["is_subgroup"] else "experiment",
            filters_used=f"{wr_lbl} · {flt_desc}",
            calculation="((treat_orders/treat_users) / (ctrl_orders/ctrl_users) - 1) * 100",
        )

    # 9. Standard central filtered calculation
    if metric is None:
        return _resp(
            "I couldn't identify a supported question or metric. Try asking about:\n"
            "- **Recommendations:** *\"Should we keep the delivery fee or not?\"*, *\"Should Zippto continue Night Owl?\"*, *\"Which stores should we consolidate?\"*\n"
            "- **Scenarios:** *\"What if we charge ₹15 instead?\"*, *\"What if we close four night stores?\"*, *\"What if demand decreases by 10%?\"*\n"
            "- **Analysis & metrics:** orders, GMV, net GMV, net revenue, AOV, variable/full contribution, repeat rate, refund rate, on-time %, experiment lift, daytime halo, or forecast.",
            "unsupported", scope=scope, filters_used=flt_desc, intent="unsupported",
        )

    sub = _apply_filters(delivered, scope, week_range, cities, store_id, hours,
                         None if metric == "night_share" else period, arm)
    if len(sub) == 0:
        reason = " (Night delivery had not launched before Week 9.)" if (period == "Night" and ((week_range and week_range[1] < 9) or scope == "pre")) else ""
        return _resp(
            f"**Unavailable / 0 matching orders** for **{flt_desc}**{reason}",
            "empty_result", metric=metric, value=0.0 if metric == "orders" else None,
            scope=scope, filters_used=flt_desc, intent="empty_result",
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
                f"**{label_top}** has the **{'lowest / weakest' if asc else 'highest / best'} {_metric_label(metric)}** "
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
                f"Comparison of **{_metric_label(metric)}** across **{', '.join(cities)}** ({flt_desc}):",
                "data/processed/facts.csv", metric=metric, dimensions=["city"],
                filters_used=flt_desc, scope=scope, table=tbl, comparison={"dimension": "city", "entities": cities},
            )
        if re.search(r"\bday\b", ql) and re.search(r"\bnight\b", ql):
            tbl = _agg_table(sub, "period", metric)
            return _resp(
                f"**Day vs Night** comparison for **{_metric_label(metric)}** ({flt_desc}):",
                "data/processed/facts.csv", metric=metric, dimensions=["period"],
                filters_used=flt_desc, scope=scope, table=tbl, comparison={"dimension": "period", "entities": ["Day", "Night"]},
            )

    val, unit, fmt, formula = _compute_metric(sub, metric)
    ctx_new = _sync_ctx(
        topic="metric", eff_cities=cities, eff_period=period, eff_scope=scope,
        eff_wr=week_range, last_subject=metric, eff_metric=metric,
    )
    return _resp(
        f"**{_metric_label(metric)}** for **{flt_desc}**: **{fmt}** ({len(sub):,} delivered orders).",
        "data/processed/facts.csv", metric=metric, value=val, unit=unit,
        filters_used=flt_desc, scope=scope, calculation=formula, intent="metric", ctx_override=ctx_new,
    )


def is_rank_word(ql: str) -> bool:
    return bool(re.search(r"\bhighest\b|\blowest\b|\bbest\b|\bworst\b|\bmost\b|\bleast\b|\btop\b|\bweakest\b", ql))
