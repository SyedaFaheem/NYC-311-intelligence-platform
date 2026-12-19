"""Regression tests for the forecasting frontend."""

import copy
import json

from datetime import date, timedelta
from unittest.mock import patch

import httpx
import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.frontend.api_client import APIResult, FrontendAPIError
from src.frontend.config import get_frontend_settings

from src.frontend.services.forecast_service import (
    build_forecast_payload,
    parse_history_csv,
    load_demonstration,
    request_forecast,
    summarize_history,
    forecast_comparison,
)


@pytest.fixture
def records():
    return [
        {
            "request_date": (
                date(2025, 12, 4) + timedelta(days=i)
            ).isoformat(),
            "total_requests": 9000 + i * 25,
        }
        for i in range(28)
    ]


@pytest.fixture
def payload(records):
    return build_forecast_payload(records)


@pytest.fixture
def response():
    return {
        "forecast_date": "2026-01-01",
        "predicted_daily_requests": 9231.5,
        "forecast_horizon": 1,
        "artifact_version": "1.0.0",
        "production_ready": False,
        "warning": "Experimental forecast.",
    }


def test_valid_payload(records):
    result = build_forecast_payload(records)
    assert result["forecast_date"] == "2026-01-01"
    assert result["historical_daily_counts"] == records
    assert result["historical_daily_counts"] is not records


@pytest.mark.parametrize("length", [0, 1, 7, 27])
def test_insufficient_history(records, length):
    with pytest.raises(ValueError):
        build_forecast_payload(records[:length])


@pytest.mark.parametrize(
    "count",
    [-1, 1.5, True, False, None, "100", float("nan"), float("inf")],
)
def test_invalid_counts(records, count):
    records[0]["total_requests"] = count
    with pytest.raises(ValueError):
        build_forecast_payload(records)


@pytest.mark.parametrize(
    "value",
    ["2025-02-30", "12/04/2025", "2025-12-04T00:00:00", None],
)
def test_invalid_dates(records, value):
    records[0]["request_date"] = value
    with pytest.raises(ValueError):
        build_forecast_payload(records)


@pytest.mark.parametrize("case", ["duplicate", "gap", "reverse", "extra"])
def test_invalid_history_structure(records, case):
    if case == "duplicate":
        records[1]["request_date"] = records[0]["request_date"]
    elif case == "gap":
        records[5]["request_date"] = "2025-11-01"
    elif case == "reverse":
        records.reverse()
    else:
        records[0]["extra"] = 1

    with pytest.raises(ValueError):
        build_forecast_payload(records)


@pytest.mark.parametrize("target", ["2025-12-31", "2026-01-02"])
def test_wrong_forecast_date(records, target):
    with pytest.raises(ValueError):
        build_forecast_payload(records, target)


def test_zero_count(records):
    records[0]["total_requests"] = 0
    assert build_forecast_payload(records)[
        "historical_daily_counts"
    ][0]["total_requests"] == 0


def test_more_than_minimum_history(records):
    records.insert(
        0,
        {"request_date": "2025-12-03", "total_requests": 8000},
    )
    assert len(build_forecast_payload(records)[
        "historical_daily_counts"
    ]) == 29


@pytest.mark.parametrize("bom", [False, True])
def test_valid_csv(records, bom):
    content = pd.DataFrame(records).to_csv(index=False).encode()
    if bom:
        content = b"\xef\xbb\xbf" + content

    assert parse_history_csv(content) == build_forecast_payload(records)


@pytest.mark.parametrize("content", [
    b"",
    b"\xff",
    b"date,count\n",
    b"request_date,request_date\n",
    b"request_date,total_requests,extra\n",
    b"request_date,total_requests\n2025-12-04,-1\n",
    b"request_date,total_requests\n2025-12-04,1.5\n",
    b"request_date,total_requests\n2025-12-04,True\n",
    b"request_date,total_requests\n2025-12-04\n",
])
def test_invalid_csv(content):
    with pytest.raises(ValueError):
        parse_history_csv(content)


def test_upload_limit():
    settings = get_frontend_settings().model_copy(
        update={"maximum_upload_bytes": 10}
    )
    with pytest.raises(ValueError):
        parse_history_csv(b"x" * 11, settings)


def test_payload_limit(records):
    settings = get_frontend_settings().model_copy(
        update={"maximum_request_body_bytes": 10}
    )
    with pytest.raises(ValueError):
        build_forecast_payload(records, settings=settings)


@pytest.mark.parametrize("name", ["historical", "synthetic"])
def test_demonstration(name):
    result = load_demonstration(name)
    assert len(result["historical_daily_counts"]) == 28
    assert result["forecast_date"] == "2026-01-01"


def test_demonstrations_distinct():
    assert load_demonstration("historical") != load_demonstration("synthetic")


def test_unknown_demonstration():
    with pytest.raises(ValueError):
        load_demonstration("unknown")


def test_history_summary(payload):
    result = summarize_history(payload)
    assert result["history_days"] == 28
    assert result["last_observed_requests"] == 9675
    assert result["mean_last_7_days"] == 9600
    assert result["mean_last_28_days"] == 9337.5


@pytest.mark.parametrize(
    "prediction,reference,expected",
    [(120, 100, 20), (80, 100, -20), (100, 100, 0), (100, 0, None)],
)
def test_comparison(prediction, reference, expected):
    assert forecast_comparison(prediction, reference) == expected


def test_http_success(payload, response):
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "POST"
        assert request.url.path == "/api/v1/forecast/predict"
        assert json.loads(request.content) == payload
        return httpx.Response(
            200,
            json=response,
            headers={"X-Request-ID": "a" * 32},
        )

    result = request_forecast(
        payload, transport=httpx.MockTransport(handler)
    )

    assert result.data == response
    assert result.status_code == 200
    assert len(calls) == 1


@pytest.mark.parametrize("status,code", [
    (400, "BAD_REQUEST"),
    (413, "PAYLOAD_TOO_LARGE"),
    (422, "VALIDATION_ERROR"),
    (500, "INTERNAL_SERVER_ERROR"),
    (503, "MODEL_UNAVAILABLE"),
])
def test_http_error(payload, status, code):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            status,
            json={"message": "Untrusted backend detail"},
        )
    )

    with pytest.raises(FrontendAPIError) as caught:
        request_forecast(payload, transport=transport)

    assert caught.value.code == code
    assert "Untrusted backend detail" not in str(caught.value)


@pytest.mark.parametrize("exception,code", [
    (httpx.ReadTimeout, "TIMEOUT"),
    (httpx.ConnectError, "CONNECTION_ERROR"),
])
def test_transport_error(payload, exception, code):
    def handler(request):
        raise exception("Internal detail", request=request)

    with pytest.raises(FrontendAPIError) as caught:
        request_forecast(
            payload, transport=httpx.MockTransport(handler)
        )

    assert caught.value.code == code


@pytest.mark.parametrize("field,value", [
    ("forecast_date", "2026-01-02"),
    ("forecast_horizon", 7),
    ("production_ready", True),
    ("predicted_daily_requests", -1),
])
def test_invalid_response(payload, response, field, value):
    response[field] = value

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json=response,
            headers={"X-Request-ID": "a" * 32},
        )
    )

    with pytest.raises(FrontendAPIError) as caught:
        request_forecast(payload, transport=transport)

    assert caught.value.code == "RESPONSE_CONTRACT_ERROR"


def make_app():
    return AppTest.from_string(
        "from src.frontend.pages.forecasting import render\nrender()",
        default_timeout=30,
    )


def test_initial_render():
    with patch(
        "src.frontend.pages.forecasting.request_forecast"
    ) as mocked:
        app = make_app().run()
        assert not app.exception
        assert len(app.radio[0].options) == 3
        assert len(app.button) == 1
        mocked.assert_not_called()


def test_prediction_submission(response):
    result = APIResult(response, 200, "a" * 32)

    with patch(
        "src.frontend.pages.forecasting.request_forecast",
        return_value=result,
    ) as mocked:
        app = make_app().run()
        app.button[0].click().run()

        assert not app.exception
        assert mocked.call_count == 1

        assert any(
            metric.label == "Predicted daily requests"
            for metric in app.metric
        )

        app.radio[0].set_value("Synthetic demonstration").run()

        assert mocked.call_count == 1
        assert not any(
            metric.label == "Predicted daily requests"
            for metric in app.metric
        )


def test_empty_upload():
    app = make_app().run()
    app.radio[0].set_value("Upload CSV").run()

    assert not app.exception
    assert len(app.button) == 0


def test_page_api_failure():
    error = FrontendAPIError(
        "CONNECTION_ERROR",
        "Untrusted internal detail",
    )

    with patch(
        "src.frontend.pages.forecasting.request_forecast",
        side_effect=error,
    ):
        app = make_app().run()
        app.button[0].click().run()

        assert not app.exception
        assert len(app.error) >= 1
        assert all(
            "Untrusted internal detail" not in item.value
            for item in app.error
        )
        assert not any(
            metric.label == "Predicted daily requests"
            for metric in app.metric
        )
