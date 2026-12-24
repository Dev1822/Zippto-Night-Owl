"""Comprehensive Streamlit AppTest suite using reliable absolute paths."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(ROOT / "app.py")


def test_all_8_pages_load_without_error():
    app = AppTest.from_file(APP_PATH, default_timeout=100).run()
    assert not app.exception, app.exception
    pages = [
        "Executive Overview",
        "Unit Economics & Simulator",
        "Experiment Analysis",
        "Data Quality Audit",
        "Customer Behaviour",
        "12 Questions & SQL",
        "Demand Forecasting",
        "Ask the Data",
    ]
    for p in pages:
        app.sidebar.radio[0].set_value(p).run()
        assert not app.exception, f"Exception on page '{p}': {app.exception}"


def test_overview_kpis_and_filters():
    app = AppTest.from_file(APP_PATH, default_timeout=100).run()
    assert not app.exception
    # Post-launch default (all cities, all hour bands): 173,726 delivered orders
    assert app.metric[0].value == "173,726"

    # Filter to Mumbai only
    app.sidebar.multiselect[0].set_value(["Mumbai"]).run()
    assert not app.exception
    assert app.metric[0].value == "53,326"

    # Filter to Night Owl only
    app.sidebar.multiselect[1].set_value(["00-04 (Night Owl)"]).run()
    assert not app.exception
    assert app.metric[0].value == "8,973"

    # Pre-launch + Night -> empty state handled gracefully
    app.sidebar.radio[1].set_value("All 16 Weeks (W1–W16)").run()
    app.sidebar.slider[0].set_value((1, 8)).run()
    assert not app.exception
    assert len(app.warning) >= 1

    # Reset filters button restores post-launch all-cities view
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "173,726"


def test_refund_toggle_and_simulator():
    app = AppTest.from_file(APP_PATH, default_timeout=100).run()
    app.sidebar.toggle[0].set_value(True).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Unit Economics & Simulator").run()
    assert not app.exception
    assert any("2,77,536" in m.value or "277,536" in m.value for m in app.metric)
