"""Tests for data cleaning, UTC->IST conversion, city normalization, dedup, and refunds."""
import pandas as pd
from src.cleaning import assign_hour_band, normalize_timestamps_to_ist, standardize_city


def test_city_standardization():
    s = pd.Series(["bengaluru ", "BLR", "Bangalore", "Bombay", " mumbai", "Gurgaon", "Hyd"])
    out = standardize_city(s).tolist()
    assert out == ["Bengaluru", "Bengaluru", "Bengaluru", "Mumbai", "Mumbai", "Gurugram", "Hyderabad"]


def test_utc_to_ist_midnight_boundaries():
    df = pd.DataFrame({
        "source_system": ["legacy_pos", "legacy_pos", "app", "app"],
        "created_at": [
            "2026-09-27T18:30:00Z",  # 2026-09-28 00:00:00 IST -> Night launch!
            "2026-09-27T22:30:00Z",  # 2026-09-28 04:00:00 IST -> Day (04:00 excluded!)
            "2026-09-28 03:59:59",   # Night
            "2026-09-28 04:00:00",   # Day
        ],
    })
    ist = normalize_timestamps_to_ist(df)
    assert ist.iloc[0] == pd.Timestamp("2026-09-28 00:00:00")
    assert ist.iloc[1] == pd.Timestamp("2026-09-28 04:00:00")
    assert ist.dt.hour.between(0, 3).tolist() == [True, False, True, False]


def test_hour_bands_cover_all_24_hours():
    bands = assign_hour_band(pd.Series(range(24)))
    assert bands.nunique() == 6
    assert bands.iloc[0] == "00-04 (Night Owl)"
    assert bands.iloc[3] == "00-04 (Night Owl)"
    assert bands.iloc[4] == "04-06 (Early AM)"
    assert bands.iloc[23] == "22-24 (Late Evening)"


def test_processed_audit_invariants():
    import json
    from pathlib import Path
    s = json.loads(Path("results/summary.json").read_text(encoding="utf-8"))
    a = s["audit"]
    assert a["delivered"] == 316981
    assert a["duplicates"] == 3702
    assert a["exact_duplicates"] == 1133
    assert a["tests"] == 900
    assert a["cancelled"] == 8661
    assert a["refunds"] == 10005
    assert a["utc"] == 102224
    assert a["unmatched_refunds"] == 0
    assert a["orphan_customers"] == 0
    assert a["orphan_stores"] == 0
    assert a["orphan_riders"] == 0
