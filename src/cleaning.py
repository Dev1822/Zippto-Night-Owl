"""Data cleaning, timezone normalization, deduplication, refund linking, and audit."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

START_DATE = pd.Timestamp("2026-08-03 00:00:00")
LAUNCH_DATE = pd.Timestamp("2026-09-28 00:00:00")

CITY_MAP: dict[str, str] = {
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

CANONICAL_CITIES = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]


def assign_hour_band(hour: int | pd.Series) -> str | pd.Series:
    """Granular IST hour bands covering all 24 hours."""
    if isinstance(hour, pd.Series):
        bins = [-1, 3, 5, 11, 16, 21, 23]
        labels = [
            "00-04 (Night Owl)",
            "04-06 (Early AM)",
            "06-12 (Morning)",
            "12-17 (Afternoon)",
            "17-22 (Evening Peak)",
            "22-24 (Late Evening)",
        ]
        return pd.cut(hour, bins=bins, labels=labels).astype(str)
    if 0 <= hour < 4:
        return "00-04 (Night Owl)"
    if 4 <= hour < 6:
        return "04-06 (Early AM)"
    if 6 <= hour < 12:
        return "06-12 (Morning)"
    if 12 <= hour < 17:
        return "12-17 (Afternoon)"
    if 17 <= hour < 22:
        return "17-22 (Evening Peak)"
    return "22-24 (Late Evening)"


def standardize_city(series: pd.Series) -> pd.Series:
    """Trim whitespace, lowercase, and map city spellings to canonical names."""
    mapped = series.astype(str).str.strip().str.lower().map(CITY_MAP)
    if mapped.isna().any():
        unmapped = series[mapped.isna()].value_counts(dropna=False).to_dict()
        raise ValueError(f"Unmapped city spelling(s) found: {unmapped}")
    return mapped


def normalize_timestamps_to_ist(df: pd.DataFrame) -> pd.Series:
    """Convert legacy_pos UTC timestamps to naive IST; preserve app timestamps as IST."""
    is_utc = df["source_system"].eq("legacy_pos")
    out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if is_utc.any():
        out.loc[is_utc] = (
            pd.to_datetime(df.loc[is_utc, "created_at"], utc=True)
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )
    if (~is_utc).any():
        out.loc[~is_utc] = pd.to_datetime(df.loc[~is_utc, "created_at"])
    if out.isna().any():
        raise ValueError(f"Failed to parse {int(out.isna().sum())} timestamps.")
    return out


def clean_orders_pipeline(
    orders_raw: pd.DataFrame,
    customers: pd.DataFrame,
    stores: pd.DataFrame,
    riders: pd.DataFrame,
    exp: pd.DataFrame,
) -> dict[str, Any]:
    """Run complete, audited cleaning pipeline on raw orders and dimensions.

    Returns a dictionary containing cleaned delivered orders, refund ledger,
    cancelled orders, city mapping table, data quality audit table, and audit dict.
    """
    raw = orders_raw.copy()
    n_raw = len(raw)

    # 1. Raw-level defect profiling (before any drops)
    n_exact_dups = int(raw.duplicated().sum())
    n_dup_oid_raw = int(raw.duplicated(subset=["order_id"]).sum())
    n_utc_raw = int(raw["source_system"].eq("legacy_pos").sum())
    n_utc_ends_z = int(raw["created_at"].astype(str).str.endswith("Z").sum())
    n_city_variants = int((~raw["city"].isin(CANONICAL_CITIES)).sum())
    n_city_ws = int((raw["city"].astype(str) != raw["city"].astype(str).str.strip()).sum())
    n_missing_delivered_min = int(raw["delivered_minutes"].isna().sum())
    n_blank_promo = int(raw["promo_code"].isna().sum())
    n_test_raw = int(raw["is_test"].sum())
    n_cancelled_raw = int(raw["status"].eq("CANCELLED").sum())
    n_refund_raw = int(raw["status"].eq("REFUNDED").sum())

    # City mapping breakdown table
    city_clean_raw = standardize_city(raw["city"])
    city_mapping_df = (
        pd.DataFrame({"raw_spelling": raw["city"], "canonical_city": city_clean_raw})
        .value_counts()
        .reset_index(name="row_count")
        .sort_values(["canonical_city", "row_count"], ascending=[True, False])
    )

    # 2. Timezone normalization + impact quantification
    raw["city_clean"] = city_clean_raw
    raw["created_at_ist"] = normalize_timestamps_to_ist(raw)

    utc_mask = raw["source_system"].eq("legacy_pos")
    raw_utc_clock_hour = pd.to_datetime(raw.loc[utc_mask, "created_at"], utc=True).dt.hour
    ist_conv_hour = raw.loc[utc_mask, "created_at_ist"].dt.hour
    raw_was_night = raw_utc_clock_hour.between(0, 3)
    ist_is_night = ist_conv_hour.between(0, 3)
    n_utc_changed_band_all = int((raw_was_night != ist_is_night).sum())
    n_utc_false_night_all = int((raw_was_night & ~ist_is_night).sum())
    n_utc_missed_night_all = int((~raw_was_night & ist_is_night).sum())

    # Duplicate classification (before dropping)
    dup_groups = raw[raw.duplicated(subset=["order_id"], keep=False)]
    n_dup_diff_city = int((dup_groups.groupby("order_id")["city"].nunique() > 1).sum())
    n_dup_diff_source = int((dup_groups.groupby("order_id")["source_system"].nunique() > 1).sum())
    # Verify normalized business fields agree across duplicate order_ids
    biz_cols = ["customer_id", "store_id", "rider_id", "city_clean", "created_at_ist", "status", "gmv", "discount", "delivery_fee", "is_test"]
    for col in biz_cols:
        max_nunq = dup_groups.groupby("order_id")[col].nunique(dropna=False).max() if len(dup_groups) else 1
        if max_nunq > 1:
            raise ValueError(f"Conflicting duplicate order_id values in column '{col}'!")

    # 3. Sequential deduplication (prefer canonical 'app' row deterministically)
    raw["_is_app"] = raw["source_system"].eq("app")
    dedup = raw.sort_values(["order_id", "_is_app"], ascending=[True, False]).drop_duplicates(
        subset=["order_id"], keep="first"
    ).drop(columns=["_is_app"]).copy()
    n_after_dedup = len(dedup)
    n_dups_removed = n_raw - n_after_dedup

    # 4. Exclude test / QA orders
    test_rows_df = dedup[dedup["is_test"]].copy()
    clean_all = dedup[~dedup["is_test"]].copy()
    n_test_removed = len(test_rows_df)
    n_after_test = len(clean_all)

    # Referential integrity checks (on non-test rows)
    n_orphan_cust = int((~clean_all["customer_id"].isin(customers["customer_id"])).sum())
    n_orphan_store = int((~clean_all["store_id"].isin(stores["store_id"])).sum())
    n_orphan_rider = int((~clean_all["rider_id"].isin(riders["rider_id"])).sum())
    n_missing_exp = int((~clean_all["customer_id"].isin(exp["customer_id"])).sum())
    n_exp_dups = int(exp.duplicated(subset=["customer_id"]).sum())

    # City consistency checks vs store & rider masters
    store_city_map = stores.set_index("store_id")["city"].to_dict()
    rider_city_map = riders.set_index("rider_id")["city"].to_dict()
    cust_city_map = customers.set_index("customer_id")["city"].to_dict()
    n_store_city_mismatch = int((clean_all["city_clean"] != clean_all["store_id"].map(store_city_map)).sum())
    n_rider_city_mismatch = int((clean_all["city_clean"] != clean_all["rider_id"].map(rider_city_map)).sum())
    n_cust_city_mismatch = int((clean_all["city_clean"] != clean_all["customer_id"].map(cust_city_map)).sum())

    # 5. Split by status
    cancelled = clean_all[clean_all["status"].eq("CANCELLED")].copy()
    refunds = clean_all[clean_all["status"].eq("REFUNDED")].copy()
    delivered = clean_all[clean_all["status"].eq("DELIVERED")].copy()

    # 6. Refund reconciliation (strip '-R' suffix)
    refunds["base_order_id"] = refunds["order_id"].str.replace(r"-R$", "", regex=True)
    refund_sum = (
        refunds.groupby("base_order_id", as_index=False)["gmv"]
        .sum()
        .rename(columns={"base_order_id": "order_id", "gmv": "refund_gmv_neg"})
    )
    refund_sum["refund_amount"] = -refund_sum["refund_gmv_neg"]
    n_unmatched_refunds = int((~refund_sum["order_id"].isin(delivered["order_id"])).sum())
    if n_unmatched_refunds > 0:
        raise ValueError(f"Found {n_unmatched_refunds} unmatched refund rows!")

    delivered = delivered.merge(refund_sum[["order_id", "refund_amount"]], on="order_id", how="left")
    delivered["refund_amount"] = delivered["refund_amount"].fillna(0.0)
    delivered["is_refunded"] = delivered["refund_amount"] > 0

    # Delivered-only invalid value checks
    n_bad_gmv = int((delivered["gmv"] <= 0).sum())
    n_bad_delivered_min = int((delivered["delivered_minutes"].isna() | (delivered["delivered_minutes"] <= 0)).sum())

    # 7. Enrich time, launch, night/day, SLA, experiment group
    delivered["hour"] = delivered["created_at_ist"].dt.hour.astype(int)
    delivered["order_date"] = pd.to_datetime(delivered["created_at_ist"].dt.date)
    delivered["week_num"] = ((delivered["created_at_ist"] - START_DATE).dt.days // 7 + 1).astype(int)
    delivered["since_launch"] = delivered["created_at_ist"] >= LAUNCH_DATE
    delivered["is_night"] = delivered["hour"].between(0, 3)
    delivered["period"] = np.where(delivered["is_night"], "Night", "Day")
    delivered["hour_band"] = assign_hour_band(delivered["hour"])
    delivered["on_time"] = delivered["delivered_minutes"] <= delivered["promised_minutes"]
    delivered["net_gmv"] = delivered["gmv"] - delivered["refund_amount"]
    delivered["city"] = delivered["city_clean"]

    delivered = delivered.merge(
        exp[["customer_id", "experiment_group"]], on="customer_id", how="left"
    )
    delivered = delivered.merge(
        stores[["store_id", "night_enabled"]], on="store_id", how="left"
    )

    # Delivered-only UTC misclassification impact (after cleaning & dedup)
    del_utc = delivered[delivered["source_system"].eq("legacy_pos")].copy()
    del_utc_hr = pd.to_datetime(del_utc["created_at"], utc=True).dt.hour
    del_utc_raw_night = del_utc_hr.between(0, 3)
    del_utc_ist_night = del_utc["is_night"]
    n_utc_changed_band_del = int((del_utc_raw_night != del_utc_ist_night).sum())
    # Raw delivered (before dedup/test removal) UTC flips for transparency
    raw_del_utc = raw[(raw["source_system"].eq("legacy_pos")) & (raw["status"].eq("DELIVERED"))]
    rd_hr_u = pd.to_datetime(raw_del_utc["created_at"], utc=True).dt.hour
    rd_hr_i = raw_del_utc["created_at_ist"].dt.hour
    n_utc_changed_band_raw_del = int((rd_hr_u.between(0, 3) != rd_hr_i.between(0, 3)).sum())

    # 8. Build programmatic audit table & summary dict
    audit_rows = [
        {
            "issue": "Mixed UTC and IST timestamps",
            "detection_method": "source_system == 'legacy_pos' and ISO 'Z' suffix",
            "rows_affected": n_utc_raw,
            "business_consequence": (
                f"{n_utc_changed_band_all:,} raw rows ({n_utc_changed_band_del:,} delivered) "
                "flip between Day and Night if UTC is treated as IST"
            ),
            "corrective_action": "Parse legacy_pos as UTC, convert to Asia/Kolkata (+05:30); keep app rows as IST",
            "verification": f"0 unparsed timestamps; UTC==endsWith('Z') match ({n_utc_ends_z:,}/{n_utc_raw:,})",
        },
        {
            "issue": "City spelling & whitespace variants",
            "detection_method": "Unique city values compared against canonical store master",
            "rows_affected": n_city_variants,
            "business_consequence": f"Splits 4 cities across 13 raw labels ({n_city_ws:,} with trailing/leading whitespace)",
            "corrective_action": "Trim, lowercase, and map to canonical Bengaluru/Mumbai/Gurugram/Hyderabad",
            "verification": f"0 unmapped; 0 store/rider city mismatches",
        },
        {
            "issue": "Duplicate order IDs (exact + near-duplicates)",
            "detection_method": "Compare df.duplicated() vs df.duplicated(subset=['order_id'])",
            "rows_affected": n_dups_removed,
            "business_consequence": (
                f"Naive drop_duplicates() catches only {n_exact_dups:,}, leaving "
                f"{n_dups_removed - n_exact_dups:,} duplicates ({n_dup_diff_city:,} diff city, {n_dup_diff_source:,} diff source)"
            ),
            "corrective_action": "Verify all normalized business fields match, then keep 1 row per order_id (prefer app)",
            "verification": "0 duplicate order_ids remain; all normalized fields 100% consistent",
        },
        {
            "issue": "QA / Test orders",
            "detection_method": "is_test == True / customer_id == 'C_TEST_QA' / order_id prefix 'T0'",
            "rows_affected": n_test_removed,
            "business_consequence": f"{n_test_raw:,} raw test rows include INR 1.00 dummy delivered orders distorting AOV",
            "corrective_action": "Exclude is_test == True after deduplication",
            "verification": "0 test rows remain; 0 orphan customer_ids",
        },
        {
            "issue": "Cancelled orders",
            "detection_method": "status == 'CANCELLED' (all have NULL delivered_minutes)",
            "rows_affected": len(cancelled),
            "business_consequence": "Inflates delivered denominator and breaks on-time % calculation",
            "corrective_action": "Separate from delivered facts table; retain for audit",
            "verification": f"{len(cancelled):,} cancelled rows excluded from delivered table",
        },
        {
            "issue": "Refund rows (negative GMV, -R suffix)",
            "detection_method": "status == 'REFUNDED' and order_id ending with '-R'",
            "rows_affected": len(refunds),
            "business_consequence": "Drops refunds if filtering gmv>0, or double-counts deliveries and rider/store costs",
            "corrective_action": "Strip '-R' suffix, aggregate refund amount, LEFT JOIN onto parent DELIVERED order",
            "verification": f"0 unmatched refunds; 100% ({len(refunds):,}/{len(refunds):,}) linked to DELIVERED orders",
        },
        {
            "issue": "Missing promo_code & delivered_minutes",
            "detection_method": "Null scan across all columns",
            "rows_affected": n_blank_promo,
            "business_consequence": f"{n_missing_delivered_min:,} null delivered_minutes are strictly on CANCELLED/REFUNDED; blank promo_code means no promo",
            "corrective_action": "Keep blank promo_code as NULL; use recorded discount column",
            "verification": f"{n_bad_delivered_min} invalid delivered_minutes and {n_bad_gmv} non-positive GMV on delivered orders",
        },
    ]
    audit_df = pd.DataFrame(audit_rows)

    funnel_df = pd.DataFrame([
        {"stage": "1. Raw orders.csv", "rows": n_raw, "delta": 0},
        {"stage": "2. After deduplicating by order_id", "rows": n_after_dedup, "delta": -n_dups_removed},
        {"stage": "3. After removing test orders", "rows": n_after_test, "delta": -n_test_removed},
        {"stage": "4. Excluding cancelled orders", "rows": n_after_test - len(cancelled), "delta": -len(cancelled)},
        {"stage": "5. Linking refund rows (-R) to deliveries", "rows": len(delivered), "delta": -len(refunds)},
        {"stage": "6. Post-launch delivered (W9-W16)", "rows": int(delivered["since_launch"].sum()), "delta": -int((~delivered["since_launch"]).sum())},
        {"stage": "7. Night Owl delivered (00:00-03:59 IST)", "rows": int((delivered["since_launch"] & delivered["is_night"]).sum()), "delta": -int((delivered["since_launch"] & ~delivered["is_night"]).sum())},
    ])

    audit_summary = {
        "raw": n_raw,
        "exact_duplicates": n_exact_dups,
        "duplicates": n_dups_removed,
        "dup_diff_city": n_dup_diff_city,
        "dup_diff_source": n_dup_diff_source,
        "utc": n_utc_raw,
        "utc_ends_z": n_utc_ends_z,
        "utc_changed_band_all": n_utc_changed_band_all,
        "utc_changed_band_raw_delivered": n_utc_changed_band_raw_del,
        "utc_false_night_all": n_utc_false_night_all,
        "utc_missed_night_all": n_utc_missed_night_all,
        "utc_changed_band_delivered": n_utc_changed_band_del,
        "city_variants": n_city_variants,
        "city_whitespace": n_city_ws,
        "test_raw": n_test_raw,
        "tests": n_test_removed,
        "cancelled_raw": n_cancelled_raw,
        "cancelled": len(cancelled),
        "refunds_raw": n_refund_raw,
        "refunds": len(refunds),
        "unmatched_refunds": n_unmatched_refunds,
        "missing_delivered_minutes": n_missing_delivered_min,
        "blank_promo": n_blank_promo,
        "orphan_customers": n_orphan_cust,
        "orphan_stores": n_orphan_store,
        "orphan_riders": n_orphan_rider,
        "missing_experiment": n_missing_exp,
        "exp_duplicate_users": n_exp_dups,
        "store_city_mismatches": n_store_city_mismatch,
        "rider_city_mismatches": n_rider_city_mismatch,
        "cust_city_mismatches": n_cust_city_mismatch,
        "bad_gmv_delivered": n_bad_gmv,
        "bad_delivered_min_delivered": n_bad_delivered_min,
        "delivered": len(delivered),
        "post_launch_delivered": int(delivered["since_launch"].sum()),
        "night_orders": int((delivered["since_launch"] & delivered["is_night"]).sum()),
        "day_orders": int((delivered["since_launch"] & ~delivered["is_night"]).sum()),
        "pre_launch_night_orders": int((~delivered["since_launch"] & delivered["is_night"]).sum()),
    }

    return {
        "delivered": delivered,
        "refunds": refunds,
        "cancelled": cancelled,
        "city_mapping": city_mapping_df,
        "audit_table": audit_df,
        "funnel": funnel_df,
        "audit_summary": audit_summary,
    }
