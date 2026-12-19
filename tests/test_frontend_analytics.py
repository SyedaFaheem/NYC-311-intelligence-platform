"""Tests for historical frontend analytics."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.frontend.services import analytics_service as service
from src.frontend.pages import overview as overview_page


@pytest.fixture
def historical_source(tmp_path):
    frame = pd.DataFrame({
        "created_date": pd.to_datetime([
            "2025-01-01",
            "2025-01-02",
            "2025-02-01",
            "2025-02-02",
            "2025-12-01",
            "2024-12-31",
        ]),
        "agency": ["A", "A", "B", "B", "A", "A"],
        "complaint_type": ["X", "Y", "X", "Y", "X", "X"],
        "borough": ["BRONX", "BRONX", "QUEENS", None, "QUEENS", "BRONX"],
        "is_closed": [True, False, True, True, True, True],
        "resolution_hours": [2.0, None, 10.0, 0.0, None, 99.0],
        "has_valid_resolution": [True, False, True, True, False, True],
        "has_valid_coordinates": [True, True, False, True, False, True],
        "is_negative_duration": [False, False, False, False, True, False],
        "is_zero_duration": [False, False, False, True, False, False],
    })

    path = tmp_path / "historical.parquet"

    with duckdb.connect(":memory:") as connection:
        connection.register("fixture_data", frame)

        connection.execute(
            "COPY fixture_data TO ? (FORMAT PARQUET)",
            [str(path)],
        )

    return path


@pytest.mark.parametrize("month", [1, 2, 6, 12, None])
def test_valid_month(month):
    assert service.HistoricalFilters(month=month).month == month


@pytest.mark.parametrize(
    "month",
    [0, 13, -1, True, False, 1.0, "1"],
)
def test_invalid_month(month):
    with pytest.raises(ValueError):
        service.HistoricalFilters(month=month)


@pytest.mark.parametrize(
    "field",
    ["agency", "borough", "complaint_type"],
)
@pytest.mark.parametrize("value", ["", " ", 123, True, "x" * 501])
def test_invalid_category(field, value):
    with pytest.raises(ValueError):
        service.HistoricalFilters(**{field: value})


def test_full_kpis(historical_source):
    kpis = service.calculate_overview(historical_source)["kpis"]

    assert kpis["total_requests"] == 5
    assert kpis["closed_requests"] == 4
    assert kpis["non_closed_requests"] == 1
    assert kpis["closure_rate"] == 80
    assert kpis["valid_resolution_records"] == 3
    assert kpis["valid_resolution_coverage"] == 60
    assert kpis["median_resolution_hours"] == 2
    assert kpis["average_resolution_hours"] == 4
    assert kpis["missing_resolution_records"] == 2
    assert kpis["complaint_categories"] == 2
    assert kpis["agencies"] == 2


def test_quality_flags(historical_source):
    kpis = service.calculate_overview(historical_source)["kpis"]

    assert kpis["valid_coordinate_records"] == 3
    assert kpis["invalid_coordinate_records"] == 2
    assert kpis["negative_duration_records"] == 1
    assert kpis["zero_duration_records"] == 1


@pytest.mark.parametrize(
    "filters,expected",
    [
        (service.HistoricalFilters(month=1), 2),
        (service.HistoricalFilters(month=2), 2),
        (service.HistoricalFilters(month=12), 1),
        (service.HistoricalFilters(month=6), 0),
        (service.HistoricalFilters(agency="A"), 3),
        (service.HistoricalFilters(agency="B"), 2),
        (service.HistoricalFilters(borough="BRONX"), 2),
        (service.HistoricalFilters(borough="QUEENS"), 2),
        (service.HistoricalFilters(borough="__MISSING__"), 1),
        (service.HistoricalFilters(complaint_type="X"), 3),
        (
            service.HistoricalFilters(
                month=1, agency="A", complaint_type="X"
            ),
            1,
        ),
        (
            service.HistoricalFilters(
                month=1, agency="B"
            ),
            0,
        ),
    ],
)
def test_filtered_population(historical_source, filters, expected):
    result = service.calculate_overview(
        historical_source,
        filters,
    )

    assert result["kpis"]["total_requests"] == expected

    for key in ("monthly", "complaints", "boroughs", "agencies"):
        assert int(result[key]["total_requests"].sum()) == expected


def test_empty_population(historical_source):
    result = service.calculate_overview(
        historical_source,
        service.HistoricalFilters(agency="NOT_FOUND"),
    )

    kpis = result["kpis"]

    assert kpis["total_requests"] == 0
    assert kpis["closure_rate"] is None
    assert kpis["median_resolution_hours"] is None
    assert kpis["average_resolution_hours"] is None
    assert kpis["valid_resolution_coverage"] is None

    assert result["complaints"].empty
    assert result["boroughs"].empty
    assert result["agencies"].empty


def test_monthly_calendar(historical_source):
    result = service.calculate_overview(historical_source)

    monthly = result["monthly"]

    assert len(monthly) == 12
    assert monthly["total_requests"].tolist() == [
        2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1
    ]


def test_selected_month_calendar(historical_source):
    result = service.calculate_overview(
        historical_source,
        service.HistoricalFilters(month=2),
    )

    monthly = result["monthly"]

    assert len(monthly) == 1
    assert monthly.iloc[0]["month"].month == 2


@pytest.mark.parametrize(
    "key",
    ["complaints", "boroughs", "agencies"],
)
def test_category_reconciliation(historical_source, key):
    frame = service.calculate_overview(historical_source)[key]

    assert frame["total_requests"].sum() == 5
    assert frame["closed_requests"].sum() == 4
    assert frame["non_closed_requests"].sum() == 1
    assert frame["valid_resolution_records"].sum() == 3
    assert frame["request_share"].sum() == pytest.approx(100)
    assert frame["closure_rate"].between(0, 100).all()


def test_filtered_median(historical_source):
    result = service.calculate_overview(
        historical_source,
        service.HistoricalFilters(agency="B"),
    )

    assert result["kpis"]["median_resolution_hours"] == 5


def test_no_valid_duration(historical_source):
    result = service.calculate_overview(
        historical_source,
        service.HistoricalFilters(month=12),
    )

    assert result["kpis"]["total_requests"] == 1
    assert result["kpis"]["valid_resolution_records"] == 0
    assert result["kpis"]["median_resolution_hours"] is None


@pytest.mark.parametrize(
    "value",
    ["' OR 1=1 --", "'; DROP TABLE filtered_requests; --"],
)
def test_parameterized_filter(historical_source, value):
    result = service.calculate_overview(
        historical_source,
        service.HistoricalFilters(agency=value),
    )

    assert result["kpis"]["total_requests"] == 0


def test_filter_options(historical_source):
    options = service.load_filter_options(historical_source)

    assert options["month"] == list(range(1, 13))
    assert options["agency"] == ["A", "B"]
    assert options["complaint_type"] == ["X", "Y"]
    assert "__MISSING__" in options["borough"]


def test_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        service.calculate_overview(
            tmp_path / "missing.parquet"
        )


def test_invalid_filter_object(historical_source):
    with pytest.raises(TypeError):
        service.calculate_overview(
            historical_source,
            {"month": 1},
        )


def test_cache_copy_isolation(historical_source):
    filters = service.HistoricalFilters(month=1)

    first = service.load_overview(filters, historical_source)
    first["kpis"]["total_requests"] = -100

    second = service.load_overview(filters, historical_source)

    assert second["kpis"]["total_requests"] == 2


def test_cache_filter_isolation(historical_source):
    first = service.load_overview(
        service.HistoricalFilters(month=1),
        historical_source,
    )

    second = service.load_overview(
        service.HistoricalFilters(month=12),
        historical_source,
    )

    assert first["kpis"]["total_requests"] == 2
    assert second["kpis"]["total_requests"] == 1


def test_source_signature(historical_source):
    signature = service._source_signature(historical_source)

    assert signature[1] == historical_source.stat().st_size
    assert signature[2] == historical_source.stat().st_mtime_ns


def _render_overview():
    from src.frontend.pages.overview import render
    render()


def test_page_rendering(historical_source, monkeypatch):
    monkeypatch.setattr(
        overview_page,
        "load_filter_options",
        lambda: service.load_filter_options(historical_source),
    )

    monkeypatch.setattr(
        overview_page,
        "load_overview",
        lambda filters: service.calculate_overview(
            historical_source, filters
        ),
    )

    app = AppTest.from_function(
        _render_overview,
        default_timeout=30,
    ).run()

    assert len(app.exception) == 0
    assert len(app.error) == 0

    metric = next(
        item for item in app.metric
        if item.label == "Total requests"
    )

    assert metric.value == "5"


def test_page_filter_interaction(historical_source, monkeypatch):
    monkeypatch.setattr(
        overview_page,
        "load_filter_options",
        lambda: service.load_filter_options(historical_source),
    )

    monkeypatch.setattr(
        overview_page,
        "load_overview",
        lambda filters: service.calculate_overview(
            historical_source, filters
        ),
    )

    app = AppTest.from_function(
        _render_overview,
        default_timeout=30,
    ).run()

    widget = next(
        item for item in app.selectbox
        if item.label == "Creation month"
    )

    widget.set_value(12).run()

    metric = next(
        item for item in app.metric
        if item.label == "Total requests"
    )

    assert metric.value == "1"
    assert len(app.exception) == 0


def test_page_empty_result(historical_source, monkeypatch):
    monkeypatch.setattr(
        overview_page,
        "load_filter_options",
        lambda: service.load_filter_options(historical_source),
    )

    monkeypatch.setattr(
        overview_page,
        "load_overview",
        lambda filters: service.calculate_overview(
            historical_source, filters
        ),
    )

    app = AppTest.from_function(
        _render_overview,
        default_timeout=30,
    ).run()

    widget = next(
        item for item in app.selectbox
        if item.label == "Creation month"
    )

    widget.set_value(6).run()

    assert len(app.exception) == 0

    assert any(
        "No historical requests" in item.value
        for item in app.warning
    )


def test_page_missing_source(monkeypatch):
    def missing_source():
        raise FileNotFoundError("Private diagnostic")

    monkeypatch.setattr(
        overview_page,
        "load_filter_options",
        missing_source,
    )

    app = AppTest.from_function(
        _render_overview,
        default_timeout=30,
    ).run()

    assert len(app.exception) == 0
    assert len(app.error) == 1
    assert "Historical dataset unavailable" in app.error[0].value
    assert "Private diagnostic" not in app.error[0].value


def test_page_sanitized_error(monkeypatch):
    def invalid_source():
        raise RuntimeError("Private diagnostic")

    monkeypatch.setattr(
        overview_page,
        "load_filter_options",
        invalid_source,
    )

    app = AppTest.from_function(
        _render_overview,
        default_timeout=30,
    ).run()

    assert len(app.exception) == 0
    assert len(app.error) == 1
    assert "Private diagnostic" not in app.error[0].value
