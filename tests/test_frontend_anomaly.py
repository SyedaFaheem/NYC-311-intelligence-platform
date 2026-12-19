"""Automated tests for the frontend anomaly detection page."""

import json
import math

from copy import deepcopy
from datetime import date, timedelta
from unittest.mock import patch

import httpx
import pytest

from streamlit.testing.v1 import AppTest

from src.frontend.config import get_frontend_settings

from src.frontend.api_client import (
    APIResult,
    FrontendAPIError,
)

from src.frontend.services import anomaly_service as service


SETTINGS = get_frontend_settings()

THRESHOLD = SETTINGS.anomaly_threshold
MEDIUM = 0.5742872428964421
HIGH = 0.5816079030106531

REQUEST_ID = "a" * 32

APP_SOURCE = """
from src.frontend.pages.anomaly import render
render()
"""


def series(days=29):
    return [
        {
            "request_date": (
                date(2025, 1, 1) + timedelta(days=index)
            ).isoformat(),
            "total_requests": 9000 + index * 25,
        }
        for index in range(days)
    ]


def payload():
    return service.build_single_from_series(series())


def csv_bytes(records):
    lines = ["request_date,total_requests"]

    lines.extend(
        f"{row['request_date']},{row['total_requests']}"
        for row in records
    )

    return ("\n".join(lines) + "\n").encode("utf-8")


def prediction(record=None, score=0.60):
    record = record or payload()

    counts = [
        item["total_requests"]
        for item in record["history"]
    ]

    mean_28 = sum(counts) / 28
    mean_14 = sum(counts[-14:]) / 14
    mean_7 = sum(counts[-7:]) / 7

    std_28 = math.sqrt(
        sum((value-mean_28)**2 for value in counts) / 27
    )

    std_14 = math.sqrt(
        sum(
            (value-mean_14)**2
            for value in counts[-14:]
        ) / 13
    )

    deviation = record["total_requests"] - mean_28

    benchmark_score = abs(
        record["total_requests"] - mean_14
    ) / std_14

    if score < THRESHOLD:
        severity, rank = "normal", 0
    elif score < MEDIUM:
        severity, rank = "low", 1
    elif score < HIGH:
        severity, rank = "medium", 2
    else:
        severity, rank = "high", 3

    return {
        "request_date": record["request_date"],
        "total_requests": record["total_requests"],
        "history_days": 28,
        "rolling_mean_7": mean_7,
        "rolling_mean_14": mean_14,
        "rolling_mean_28": mean_28,
        "rolling_std_28": std_28,
        "deviation_28": deviation,
        "direction": (
            "above_reference" if deviation > 0
            else "below_reference" if deviation < 0
            else "at_reference"
        ),
        "benchmark_score": benchmark_score,
        "anomaly_score": score,
        "threshold": THRESHOLD,
        "threshold_margin": score - THRESHOLD,
        "is_anomaly": score >= THRESHOLD,
        "severity": severity,
        "severity_rank": rank,
        "benchmark_detector": "rolling_deviation_14",
        "benchmark_threshold": 2.0,
        "benchmark_is_anomaly": benchmark_score >= 2.0,
        "detector": "isolation_forest",
        "artifact_version": "1.0.0",
        "severity_provisional": True,
        "production_ready": False,
        "warning": "Controlled test response.",
    }


@pytest.mark.parametrize("count", [0, 1, 6216, 100000])
def test_valid_observation_count(count):
    result = service.normalize_observation({
        "request_date": "2025-12-25",
        "total_requests": count,
    })

    assert result["total_requests"] == count


@pytest.mark.parametrize(
    "count",
    [-1, True, False, 1.0, "1", None, float("nan"), float("inf")],
)
def test_invalid_observation_count(count):
    with pytest.raises(ValueError):
        service.normalize_observation({
            "request_date": "2025-12-25",
            "total_requests": count,
        })


@pytest.mark.parametrize(
    "value",
    ["2025-02-30", "2025-1-1", "01/01/2025",
     "2025-01-01T00:00:00", ""],
)
def test_invalid_observation_date(value):
    with pytest.raises(ValueError):
        service.normalize_observation({
            "request_date": value,
            "total_requests": 100,
        })


@pytest.mark.parametrize(
    "record",
    [
        None,
        [],
        {},
        {"request_date": "2025-01-01"},
        {
            "request_date": "2025-01-01",
            "total_requests": 100,
            "extra": 1,
        },
    ],
)
def test_invalid_observation_fields(record):
    with pytest.raises(ValueError):
        service.normalize_observation(record)


def test_valid_single_payload():
    result = payload()

    assert len(result["history"]) == 28
    assert result["request_date"] == series()[-1]["request_date"]


@pytest.mark.parametrize("days", [0, 1, 27, 29, 30])
def test_invalid_history_length(days):
    records = series(days)

    with pytest.raises(ValueError):
        service.build_anomaly_payload(
            "2025-12-25",
            100,
            records,
        )


@pytest.mark.parametrize(
    "modification",
    ["duplicate", "reverse", "negative", "future", "extra"],
)
def test_invalid_history(modification):
    record = payload()
    history = deepcopy(record["history"])

    if modification == "duplicate":
        history[1] = deepcopy(history[0])

    elif modification == "reverse":
        history.reverse()

    elif modification == "negative":
        history[0]["total_requests"] = -1

    elif modification == "future":
        history[-1]["request_date"] = "2026-01-01"

    elif modification == "extra":
        history[0]["extra"] = 1

    with pytest.raises(ValueError):
        service.build_anomaly_payload(
            record["request_date"],
            record["total_requests"],
            history,
        )


def test_input_not_mutated():
    records = series()
    original = deepcopy(records)

    service.build_single_from_series(records)

    assert records == original


@pytest.mark.parametrize("days", [28, 30, 31])
def test_invalid_single_series_length(days):
    with pytest.raises(ValueError):
        service.build_single_from_series(series(days))


@pytest.mark.parametrize("days", [29, 30, 31, 128])
def test_valid_batch_series(days):
    result = service.build_batch_from_series(series(days))

    assert len(result["records"]) == days - 28


@pytest.mark.parametrize("days", [0, 28, 129])
def test_invalid_batch_series(days):
    with pytest.raises(ValueError):
        service.build_batch_from_series(series(days))


def test_rolling_window_alignment():
    records = series(35)

    result = service.build_batch_from_series(records)

    for index, record in enumerate(result["records"]):
        assert record["history"] == records[index:index+28]

        assert record["request_date"] == (
            records[index+28]["request_date"]
        )

        assert record["total_requests"] == (
            records[index+28]["total_requests"]
        )


@pytest.mark.parametrize("size", [1, 2, 100])
def test_valid_batch_size(size):
    result = service.build_anomaly_batch_payload(
        [payload()] * size
    )

    assert len(result["records"]) == size


@pytest.mark.parametrize("size", [0, 101])
def test_invalid_batch_size(size):
    with pytest.raises(ValueError):
        service.build_anomaly_batch_payload(
            [payload()] * size
        )


def test_atomic_batch_validation():
    invalid = payload()
    invalid["total_requests"] = -1

    with pytest.raises(ValueError):
        service.build_anomaly_batch_payload([
            payload(),
            invalid,
        ])


def test_request_body_limit():
    with pytest.raises(ValueError):
        service.validate_payload_size(
            {
                "data": "x" * (
                    SETTINGS.maximum_request_body_bytes + 1
                )
            },
            SETTINGS,
        )


def test_csv_payload_parity():
    parsed = service.parse_observation_csv(
        csv_bytes(series())
    )

    assert service.build_single_from_series(parsed) == payload()


def test_csv_bom():
    parsed = service.parse_observation_csv(
        b"\xef\xbb\xbf" + csv_bytes(series())
    )

    assert parsed == series()


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\xff\xfe\xff",
        b"request_date,total_requests\n",
        b"request_date\n2025-01-01\n",
        b"request_date,request_date\n2025-01-01,2025-01-01\n",
        b"request_date,total_requests\n2025-01-01,-1\n",
        b"request_date,total_requests\n2025-01-01,1.0\n",
        b"request_date,total_requests\n2025-02-30,1\n",
        b"request_date,total_requests\n2025-01-01\n",
    ],
)
def test_invalid_csv(content):
    with pytest.raises(ValueError):
        service.parse_observation_csv(content)


@pytest.mark.parametrize("kind", ["duplicate", "gap", "reverse"])
def test_invalid_csv_sequence(kind):
    records = series()

    if kind == "duplicate":
        records[1] = deepcopy(records[0])

    elif kind == "gap":
        records.pop(1)

    else:
        records.reverse()

    with pytest.raises(ValueError):
        service.parse_observation_csv(csv_bytes(records))


def test_csv_upload_limit():
    with pytest.raises(ValueError):
        service.parse_observation_csv(
            b"x" * (SETTINGS.maximum_upload_bytes + 1)
        )


def test_csv_row_limit():
    with pytest.raises(ValueError):
        service.parse_observation_csv(
            csv_bytes(series(129))
        )


@pytest.mark.parametrize("name", ["historical", "synthetic"])
def test_demonstrations(name):
    result = service.load_anomaly_demonstration(name)

    assert len(result["history"]) == 28


def test_unknown_demonstration():
    with pytest.raises(ValueError):
        service.load_anomaly_demonstration("unknown")


@pytest.mark.parametrize(
    "score,severity,rank",
    [
        (0.40, "normal", 0),
        (THRESHOLD, "low", 1),
        (MEDIUM, "medium", 2),
        (HIGH, "high", 3),
        (0.70, "high", 3),
    ],
)
def test_severity_boundaries(score, severity, rank):
    result = prediction(score=score)

    validated = service.validate_anomaly_response(
        result,
        payload(),
    )

    assert validated["severity"] == severity
    assert validated["severity_rank"] == rank


@pytest.mark.parametrize(
    "field,value",
    [
        ("request_date", "2026-01-01"),
        ("total_requests", -1),
        ("history_days", 27),
        ("threshold", 0.5),
        ("anomaly_score", float("nan")),
        ("threshold_margin", 0.0),
        ("is_anomaly", False),
        ("severity", "normal"),
        ("severity_rank", 0),
        ("deviation_28", 0.0),
        ("direction", "below_reference"),
        ("benchmark_threshold", 3.0),
        ("production_ready", True),
        ("severity_provisional", False),
        ("detector", "unknown"),
    ],
)
def test_invalid_response_consistency(field, value):
    result = prediction()
    result[field] = value

    with pytest.raises(ValueError):
        service.validate_anomaly_response(
            result,
            payload(),
        )


def test_single_http_integration():
    record = payload()

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/v1/anomaly/predict"
        assert json.loads(request.content) == record

        return httpx.Response(
            200,
            json=prediction(record),
            headers={"X-Request-ID": REQUEST_ID},
        )

    result = service.request_anomaly(
        record,
        transport=httpx.MockTransport(handler),
    )

    assert result.request_id == REQUEST_ID
    assert result.data == prediction(record)


def test_batch_http_integration():
    batch = service.build_batch_from_series(series(31))

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/v1/anomaly/predict/batch"
        assert json.loads(request.content) == batch

        return httpx.Response(
            200,
            json={
                "predictions": [
                    prediction(record)
                    for record in batch["records"]
                ]
            },
            headers={"X-Request-ID": REQUEST_ID},
        )

    result = service.request_anomaly_batch(
        batch,
        transport=httpx.MockTransport(handler),
    )

    assert result.request_id == REQUEST_ID

    assert [
        item["request_date"]
        for item in result.data["predictions"]
    ] == [
        item["request_date"]
        for item in batch["records"]
    ]


def test_batch_response_length_mismatch():
    batch = service.build_batch_from_series(series(30))

    def handler(request):
        assert len(json.loads(request.content)["records"]) == 2

        return httpx.Response(
            200,
            json={
                "predictions": [
                    prediction(batch["records"][0])
                ]
            },
            headers={"X-Request-ID": REQUEST_ID},
        )

    with pytest.raises(FrontendAPIError) as captured:
        service.request_anomaly_batch(
            batch,
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"


def test_service_batch_length_validation():
    batch = service.build_batch_from_series(series(30))

    result = APIResult(
        data={
            "predictions": [
                prediction(batch["records"][0])
            ]
        },
        status_code=200,
        request_id=REQUEST_ID,
    )

    with patch.object(
        service.FrontendAPIClient,
        "anomaly_batch",
        return_value=result,
    ):
        with pytest.raises(ValueError, match="Batch response length"):
            service.request_anomaly_batch(batch)


def test_invalid_request_never_sent():
    record = payload()
    record["total_requests"] = -1

    def handler(request):
        pytest.fail("Invalid request reached HTTP transport.")

    with pytest.raises(ValueError):
        service.request_anomaly(
            record,
            transport=httpx.MockTransport(handler),
        )


@pytest.mark.parametrize(
    "status,code",
    [
        (400, "BAD_REQUEST"),
        (413, "PAYLOAD_TOO_LARGE"),
        (422, "VALIDATION_ERROR"),
        (500, "INTERNAL_SERVER_ERROR"),
        (503, "MODEL_UNAVAILABLE"),
    ],
)
def test_http_error(status, code):
    def handler(request):
        return httpx.Response(
            status,
            json={
                "error": {
                    "code": code,
                    "message": "Controlled test error.",
                    "details": [],
                },
                "request_id": REQUEST_ID,
            },
            headers={"X-Request-ID": REQUEST_ID},
        )

    with pytest.raises(FrontendAPIError) as captured:
        service.request_anomaly(
            payload(),
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == code


@pytest.mark.parametrize(
    "exception,code",
    [
        (httpx.ReadTimeout, "TIMEOUT"),
        (httpx.ConnectError, "CONNECTION_ERROR"),
    ],
)
def test_transport_error(exception, code):
    def handler(request):
        raise exception("Controlled transport failure.")

    with pytest.raises(FrontendAPIError) as captured:
        service.request_anomaly(
            payload(),
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == code


def test_invalid_response():
    def handler(request):
        return httpx.Response(
            200,
            json={"unexpected": True},
            headers={"X-Request-ID": REQUEST_ID},
        )

    with pytest.raises(FrontendAPIError) as captured:
        service.request_anomaly(
            payload(),
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"


def test_initial_render():
    with patch(
        "src.frontend.pages.anomaly.request_anomaly"
    ) as mocked:

        app = AppTest.from_string(
            APP_SOURCE,
            default_timeout=120,
        ).run(timeout=120)

        assert not app.exception
        assert not app.error
        assert mocked.call_count == 0
        assert len(app.radio) == 2


def test_single_prediction_submission():
    historical = service.load_anomaly_demonstration(
        "historical"
    )

    result = APIResult(
        data=prediction(historical),
        status_code=200,
        request_id=REQUEST_ID,
    )

    with patch(
        "src.frontend.pages.anomaly.request_anomaly",
        return_value=result,
    ) as mocked:

        app = AppTest.from_string(
            APP_SOURCE,
            default_timeout=120,
        ).run(timeout=120)

        app.button(
            key="anomaly_submit"
        ).click().run(timeout=120)

        assert mocked.call_count == 1
        assert not app.exception

        assert any(
            metric.label == "Anomaly score"
            for metric in app.metric
        )

        app.radio(
            key="anomaly_single_source"
        ).set_value(
            "Synthetic demonstration"
        ).run(timeout=120)

        assert mocked.call_count == 1

        assert not any(
            metric.label == "Anomaly score"
            for metric in app.metric
        )


def test_manual_confirmation_required():
    app = AppTest.from_string(
        APP_SOURCE,
        default_timeout=120,
    ).run(timeout=120)

    app.radio(
        key="anomaly_single_source"
    ).set_value(
        "Manual observation"
    ).run(timeout=120)

    assert not app.exception
    assert len(app.button) == 0


def test_empty_single_upload():
    app = AppTest.from_string(
        APP_SOURCE,
        default_timeout=120,
    ).run(timeout=120)

    app.radio(
        key="anomaly_single_source"
    ).set_value(
        "Upload CSV"
    ).run(timeout=120)

    assert not app.exception
    assert len(app.button) == 0


def test_batch_prediction_submission():
    records = [
        service.load_anomaly_demonstration("historical"),
        service.load_anomaly_demonstration("synthetic"),
    ]

    result = APIResult(
        data={
            "predictions": [
                prediction(record)
                for record in records
            ]
        },
        status_code=200,
        request_id=REQUEST_ID,
    )

    with patch(
        "src.frontend.pages.anomaly.request_anomaly_batch",
        return_value=result,
    ) as mocked:

        app = AppTest.from_string(
            APP_SOURCE,
            default_timeout=120,
        ).run(timeout=120)

        app.radio(
            key="anomaly_input_mode"
        ).set_value(
            "Batch observations"
        ).run(timeout=120)

        assert mocked.call_count == 0

        app.button(
            key="anomaly_submit"
        ).click().run(timeout=120)

        assert mocked.call_count == 1
        assert not app.exception

        assert any(
            metric.label == "Evaluated observations"
            for metric in app.metric
        )

        app.radio(
            key="anomaly_batch_source"
        ).set_value(
            "Upload CSV"
        ).run(timeout=120)

        assert len(app.button) == 0

        assert not any(
            metric.label == "Evaluated observations"
            for metric in app.metric
        )


def test_page_error_feedback():
    with patch(
        "src.frontend.pages.anomaly.request_anomaly",
        side_effect=ValueError("Controlled invalid response."),
    ):

        app = AppTest.from_string(
            APP_SOURCE,
            default_timeout=120,
        ).run(timeout=120)

        app.button(
            key="anomaly_submit"
        ).click().run(timeout=120)

        assert not app.exception
        assert len(app.error) >= 1

        assert not any(
            metric.label == "Anomaly score"
            for metric in app.metric
        )
