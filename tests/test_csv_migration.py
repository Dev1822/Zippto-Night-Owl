"""Dedicated CSV migration integrity, schema, precision, and error-handling tests."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    _parse_bool_series,
    load_customers,
    load_experiment_assignment,
    load_facts,
    load_stores,
)

ROOT = Path(__file__).resolve().parents[1]


def test_csv_dimensions_and_no_unnamed_index():
    facts = load_facts()
    cust = load_customers()
    exp = load_experiment_assignment()
    stores = load_stores()

    assert facts.shape == (316981, 33)
    assert cust.shape == (42000, 3)
    assert exp.shape == (42000, 3)
    assert stores.shape == (28, 3)

    for df in (facts, cust, exp, stores):
        assert not any(str(c).startswith("Unnamed:") for c in df.columns)


def test_csv_bool_and_datetime_types():
    facts = load_facts()
    stores = load_stores()

    for col in ["since_launch", "is_night", "night_enabled", "is_refunded", "on_time"]:
        assert pd.api.types.is_bool_dtype(facts[col]), f"{col} should be bool"
    assert pd.api.types.is_bool_dtype(stores["night_enabled"])
    assert pd.api.types.is_datetime64_any_dtype(facts["order_date"])

    # String "False" must NEVER become True
    parsed = _parse_bool_series(pd.Series(["True", "False", "false", "true"]), "flag")
    assert parsed.tolist() == [True, False, False, True]


def test_csv_identifiers_and_financial_reconciliation():
    facts = load_facts()
    cust = load_customers()
    exp = load_experiment_assignment()

    assert facts["order_id"].nunique() == 316981
    assert facts["customer_id"].str.startswith("C").all()
    assert cust["customer_id"].nunique() == 42000
    assert exp["customer_id"].nunique() == 42000

    post = facts[facts["since_launch"]]
    night = post[post["is_night"]]
    day = post[~post["is_night"]]
    assert len(post) == 173726
    assert len(night) == 29343
    assert len(day) == 144383
    assert np.isclose(night["gmv"].mean(), 475.075972, atol=1e-4)
    assert np.isclose(day["gmv"].mean(), 575.300771, atol=1e-4)
    assert np.isclose(night["full_cm"].sum(), -631513.43, atol=0.05)
    assert np.isclose(night["night_store_cost"].sum(), 2060800.0, atol=0.01)


def test_missing_file_raises_filenotfound(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_facts(tmp_path / "does_not_exist.csv")
    with pytest.raises(FileNotFoundError):
        load_stores(tmp_path / "does_not_exist.csv")


def test_no_parquet_files_remain_in_processed():
    proc = ROOT / "data" / "processed"
    assert list(proc.glob("*.parquet")) == []
