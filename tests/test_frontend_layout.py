"""Automated tests for the frontend layout foundation."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import importlib
import tomllib

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.frontend.state import (
    PAGE_IDS,
    STATE_DEFAULTS,
    initialize_session_state,
    set_active_page,
    reset_application_state,
    get_state_snapshot
)

from src.frontend.components.layout import (
    PAGE_CATALOG,
    get_page_definition
)

from src.frontend.components.metrics import (
    format_metric
)

from src.frontend.components.charts import (
    build_time_series,
    build_bar_chart,
    build_histogram,
    validate_chart_data
)

from src.frontend.components.forms import (
    validate_calendar_date,
    validate_complaint_count,
    validate_required_text,
    validate_finite_number,
    validate_batch_records,
    validate_daily_history
)

from src.frontend.components.feedback import (
    ERROR_FEEDBACK,
    GENERIC_ERROR_MESSAGE,
    get_error_feedback,
    render_api_error
)


ROOT = Path(__file__).resolve().parents[1]


def test_state_initialization():
    state = {}
    initialize_session_state(state)
    assert state == STATE_DEFAULTS


@pytest.mark.parametrize("page_id", PAGE_IDS)
def test_valid_navigation(page_id):
    state = {}
    set_active_page(state, page_id)
    assert state["nyc311_active_page"] == page_id


def test_invalid_navigation():
    with pytest.raises(ValueError):
        set_active_page({}, "invalid")


def test_navigation_count():
    state = {}
    set_active_page(state, "forecasting")
    set_active_page(state, "forecasting")
    assert state["nyc311_navigation_count"] == 1


def test_state_reset():
    state = {"external": 1}
    set_active_page(state, "anomaly")
    reset_application_state(state)
    assert get_state_snapshot(state) == STATE_DEFAULTS
    assert state["external"] == 1


def test_invalid_state_repaired():
    state = {
        "nyc311_active_page": "invalid",
        "nyc311_show_help": "yes",
        "nyc311_navigation_count": -1
    }

    initialize_session_state(state)
    assert state == STATE_DEFAULTS


def test_page_catalog():
    assert tuple(PAGE_CATALOG) == PAGE_IDS
    assert len(PAGE_CATALOG) == 6


@pytest.mark.parametrize("page_id", PAGE_IDS)
def test_page_module_available(page_id):
    module = importlib.import_module(
        f"src.frontend.pages.{page_id}"
    )

    assert callable(module.render)


def test_page_definition_copy():
    definition = get_page_definition("overview")
    definition["title"] = "Changed"

    assert PAGE_CATALOG["overview"]["title"] == (
        "Historical Overview"
    )


@pytest.mark.parametrize(
    "value,kind,expected",
    [
        (3655041, "integer", "3,655,041"),
        (98.55, "percent", "98.55%"),
        (6.61, "hours", "6.61 h"),
        (1.25, "days", "1.25 d"),
        (None, "number", "N/A"),
        (0, "integer", "0")
    ]
)
def test_metric_format(value, kind, expected):
    assert format_metric(value, kind) == expected


@pytest.mark.parametrize(
    "value",
    [True, "10", float("inf"), float("nan")]
)
def test_invalid_metric(value):
    with pytest.raises(ValueError):
        format_metric(value)


def test_fractional_integer_metric():
    with pytest.raises(ValueError):
        format_metric(1.5, "integer")


def test_invalid_metric_kind():
    with pytest.raises(ValueError):
        format_metric(10, "unknown")


def test_time_series():
    frame = pd.DataFrame({
        "date": ["2025-01-02", "2025-01-01"],
        "value": [20, 10]
    })

    figure = build_time_series(
        frame, "date", "value", "Test"
    )

    assert figure.data[0].type == "scatter"
    assert list(figure.data[0].y) == [10, 20]


def test_bar_chart():
    frame = pd.DataFrame({
        "category": ["A", "B", "C"],
        "value": [10, 20, 30]
    })

    figure = build_bar_chart(
        frame,
        "category",
        "value",
        "Test",
        top_n=2
    )

    assert figure.data[0].type == "bar"
    assert len(figure.data[0].x) == 2


def test_histogram():
    frame = pd.DataFrame({"value": [1, 2, 3]})

    figure = build_histogram(
        frame, "value", "Test", bins=5
    )

    assert figure.data[0].type == "histogram"
    assert figure.data[0].nbinsx == 5


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame(),
        pd.DataFrame({"other": [1]}),
        pd.DataFrame({"value": [float("nan")]}),
        pd.DataFrame({"value": [float("inf")]}),
        pd.DataFrame({"value": ["invalid"]})
    ]
)
def test_invalid_chart_data(frame):
    with pytest.raises(ValueError):
        validate_chart_data(
            frame, ["value"], ["value"]
        )


@pytest.mark.parametrize(
    "value",
    ["2025-12-31", date(2025, 12, 31)]
)
def test_valid_calendar_date(value):
    assert validate_calendar_date(value) == "2025-12-31"


@pytest.mark.parametrize(
    "value",
    [
        "2025-02-30",
        "12/31/2025",
        "2025-12-31T00:00:00",
        None
    ]
)
def test_invalid_calendar_date(value):
    with pytest.raises(ValueError):
        validate_calendar_date(value)


@pytest.mark.parametrize("value", [0, 1, 10000])
def test_valid_count(value):
    assert validate_complaint_count(value) == value


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.0, "1", None]
)
def test_invalid_count(value):
    with pytest.raises(ValueError):
        validate_complaint_count(value)


def test_required_text():
    assert validate_required_text(" NYPD ") == "NYPD"

    with pytest.raises(ValueError):
        validate_required_text("   ")


def test_finite_number():
    assert validate_finite_number(6.61) == 6.61

    with pytest.raises(ValueError):
        validate_finite_number(float("inf"))


def test_valid_batch():
    records = [{"value": 1}]

    result = validate_batch_records(records)

    assert result == records
    assert result[0] is not records[0]


@pytest.mark.parametrize(
    "records",
    [[], [{}] * 101, [1], None]
)
def test_invalid_batch(records):
    with pytest.raises(ValueError):
        validate_batch_records(records)


def make_history():
    return [
        {
            "request_date": timestamp.date().isoformat(),
            "total_requests": 9000 + index
        }
        for index, timestamp in enumerate(
            pd.date_range("2025-12-04", periods=28)
        )
    ]


def test_valid_history():
    result = validate_daily_history(
        make_history(),
        "2026-01-01",
        exact_days=28
    )

    assert len(result) == 28


@pytest.mark.parametrize(
    "scenario",
    ["short", "duplicate", "reversed", "wrong_target"]
)
def test_invalid_history(scenario):
    records = make_history()
    target = "2026-01-01"

    if scenario == "short":
        records = records[:-1]

    elif scenario == "duplicate":
        records[1]["request_date"] = (
            records[0]["request_date"]
        )

    elif scenario == "reversed":
        records.reverse()

    elif scenario == "wrong_target":
        target = "2026-01-02"

    with pytest.raises(ValueError):
        validate_daily_history(
            records,
            target,
            exact_days=28
        )


@pytest.mark.parametrize(
    "code",
    list(ERROR_FEEDBACK)
)
def test_known_feedback(code):
    result = get_error_feedback(code)
    assert result["code"] == code
    assert result["message"] == ERROR_FEEDBACK[code]


def test_unknown_feedback():
    result = get_error_feedback("private raw message")

    assert result["code"] == "UNKNOWN_ERROR"
    assert result["message"] == GENERIC_ERROR_MESSAGE


def test_request_identifier():
    assert get_error_feedback(
        "TIMEOUT", "a" * 32
    )["request_id"] == "a" * 32

    assert get_error_feedback(
        "TIMEOUT", "invalid"
    )["request_id"] is None


def test_error_rendering_sanitized(monkeypatch):
    messages = []

    monkeypatch.setattr(
        "src.frontend.components.feedback.st.error",
        messages.append
    )

    error = SimpleNamespace(
        code="CONNECTION_ERROR",
        request_id=None,
        message="private raw message"
    )

    render_api_error(error)

    assert messages == [
        ERROR_FEEDBACK["CONNECTION_ERROR"]
    ]


def test_streamlit_configuration():
    with (ROOT / ".streamlit/config.toml").open("rb") as file:
        config = tomllib.load(file)

    assert config["server"]["address"] == "127.0.0.1"
    assert config["server"]["port"] == 8501
    assert config["server"]["maxUploadSize"] == 1
    assert config["server"]["enableXsrfProtection"]
    assert config["server"]["enableCORS"]
    assert config["browser"]["gatherUsageStats"] is False


@pytest.mark.parametrize("page_id", PAGE_IDS)
def test_individual_page_rendering(page_id):
    source = (
        "from src.frontend.pages."
        + page_id
        + " import render\nrender()"
    )

    application = AppTest.from_string(
        source,
        default_timeout=20
    ).run()

    assert len(application.exception) == 0

    assert PAGE_CATALOG[page_id]["title"] in [
        element.value
        for element in application.header
    ]

    expected_descriptions = {
        "overview": (
            "Explore historical NYC 311 service requests "
            "created in 2025."
        ),
        "forecasting": (
            "Estimate next-day citywide NYC 311 request volume."
        ),
        "resolution": (
            "Estimate administrative closure duration "
            "for NYC 311 requests."
        ),
        "anomaly": (
            "Evaluate observed daily NYC 311 complaint volumes "
            "against their preceding 28 days of historical context."
        ),
        "performance": (
            "Review historical evaluation evidence for all three "
            "NYC 311 modeling systems."
        ),
        "system_status": (
            "Inspect API connectivity, technical readiness "
            "and model availability."
        )
    }

    captions = [
        element.value
        for element in application.caption
    ]

    assert expected_descriptions[page_id] in captions

    if page_id == "overview":
        assert any(
            "Historical dataset | Not live data" in value
            for value in captions
        )
    else:
        assert any(
            "Research application only" in element.value
            and "not production ready" in element.value.lower()
            for element in application.warning
        )


def test_main_application_rendering():
    application = AppTest.from_file(
        str(ROOT / "src/frontend/app.py"),
        default_timeout=20
    ).run()

    assert len(application.exception) == 0

    assert "Historical Overview" in [
        element.value
        for element in application.header
    ]

    assert (
        application.session_state["nyc311_active_page"]
        == "overview"
    )
