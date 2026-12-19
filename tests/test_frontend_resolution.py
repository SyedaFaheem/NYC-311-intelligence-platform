"""Automated tests for the resolution prediction frontend."""

import csv
import io
import json

from unittest.mock import patch

import httpx
import pytest

from streamlit.testing.v1 import AppTest

from src.frontend.config import get_frontend_settings
from src.frontend.api_client import APIResult, FrontendAPIError
from src.frontend.services import resolution_service as service


SETTINGS = get_frontend_settings()
REQUEST_ID = "c" * 32

RECORD = {
    "created_date": "2026-01-01T22:00:00",
    "agency": "NYPD",
    "complaint_type": "NOISE - RESIDENTIAL",
}


def prediction(hours=24.0, estimator="complaint_median"):
    return {
        "predicted_resolution_hours": float(hours),
        "predicted_resolution_days": float(hours) / 24,
        "estimator": estimator,
        "fallback_used": False,
        "artifact_version": "1.0.0",
        "production_ready": False,
        "warning": "Experimental administrative closure estimate.",
    }


def csv_bytes(records, fields=None):
    fields = fields or service.RECORD_FIELDS

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)

    writer.writeheader()
    writer.writerows(records)

    return buffer.getvalue().encode("utf-8")


def make_app():
    return AppTest.from_string(
        "from src.frontend.pages.resolution import render\n"
        "render()",
        default_timeout=120,
    )


@pytest.mark.parametrize("value", [
    "2026-01-01T22:00:00",
    "2026-01-01T22:00",
    "2026-01-01 22:00:00",
    "2026-01-01T22:00:00-05:00",
    "2026-01-02T03:00:00Z",
])
def test_valid_timestamp(value):
    assert service.validate_created_date(value) == value.replace(" ", "T", 1)


@pytest.mark.parametrize("value", [
    None,
    "",
    "2026-01-01",
    "2026-02-30T22:00:00",
    "2026-01-01T25:00:00",
    "01/01/2026 22:00",
    "2026-01-01T22:00:00+99:00",
])
def test_invalid_timestamp(value):
    with pytest.raises(ValueError):
        service.validate_created_date(value)


@pytest.mark.parametrize(
    "estimator",
    SETTINGS.resolution_supported_estimators,
)
def test_supported_estimator(estimator):
    payload = service.build_resolution_payload(RECORD, estimator)
    assert payload["estimator"] == estimator


@pytest.mark.parametrize("estimator", [
    "unknown",
    "",
    "XGBOOST",
    1,
    True,
])
def test_invalid_estimator(estimator):
    with pytest.raises(ValueError):
        service.validate_estimator(estimator)


def test_default_estimator():
    assert service.build_resolution_payload(RECORD)["estimator"] == (
        "complaint_median"
    )


def test_minimal_record():
    payload = service.build_resolution_payload(RECORD)

    assert set(payload) == set(service.RECORD_FIELDS) | {"estimator"}

    assert all(
        payload[field] is None
        for field in service.OPTIONAL_TEXT_FIELDS + service.COORDINATE_FIELDS
    )


@pytest.mark.parametrize("field", service.REQUIRED_FIELDS)
def test_missing_required_field(field):
    record = RECORD.copy()
    record.pop(field)

    with pytest.raises(ValueError):
        service.build_resolution_payload(record)


@pytest.mark.parametrize("field,value", [
    ("agency", ""),
    ("complaint_type", " "),
    ("agency", 1),
    ("incident_zip", 10452),
    ("descriptor", True),
    ("latitude", float("nan")),
    ("longitude", float("inf")),
    ("latitude", True),
    ("longitude", "12.0"),
    ("status", "Closed"),
])
def test_invalid_record_field(field, value):
    with pytest.raises(ValueError):
        service.build_resolution_payload({
            **RECORD,
            field: value,
        })


def test_zip_preservation():
    payload = service.build_resolution_payload({
        **RECORD,
        "incident_zip": "01234",
    })

    assert payload["incident_zip"] == "01234"


def test_input_not_mutated():
    record = RECORD.copy()
    original = record.copy()

    service.build_resolution_payload(record)

    assert record == original


@pytest.mark.parametrize("size", [1, 2, 100])
def test_valid_batch_size(size):
    payload = service.build_resolution_batch_payload(
        [RECORD] * size
    )

    assert len(payload["records"]) == size


@pytest.mark.parametrize("records", [
    [],
    [RECORD] * 101,
    RECORD,
    None,
    [RECORD, {"agency": "NYPD"}],
])
def test_invalid_batch(records):
    with pytest.raises(ValueError):
        service.build_resolution_batch_payload(records)


def test_batch_order():
    records = [
        {**RECORD, "agency": "NYPD"},
        {**RECORD, "agency": "HPD"},
    ]

    payload = service.build_resolution_batch_payload(records)

    assert [
        record["agency"]
        for record in payload["records"]
    ] == ["NYPD", "HPD"]


def test_request_body_limit():
    with pytest.raises(ValueError):
        service.build_resolution_payload({
            **RECORD,
            "descriptor": "x" * (
                SETTINGS.maximum_request_body_bytes + 1
            ),
        })


def test_csv_payload_parity():
    records = [
        {
            **RECORD,
            "incident_zip": "01234",
            "latitude": 40.8,
            "longitude": -73.9,
        },
    ]

    parsed = service.parse_resolution_csv(csv_bytes(records))

    assert parsed == service.build_resolution_batch_payload(records)


def test_csv_bom():
    parsed = service.parse_resolution_csv(
        b"\xef\xbb\xbf" + csv_bytes([RECORD])
    )

    assert len(parsed["records"]) == 1


@pytest.mark.parametrize("content", [
    b"",
    b"\xff\xff",
    b"created_date,agency,complaint_type\n",
    b"agency,complaint_type\nNYPD,NOISE\n",
    b"created_date,agency,complaint_type,agency\n",
    b"created_date,agency,complaint_type,status\n",
    b"created_date,agency,complaint_type\n2026-01-01T22:00:00,NYPD\n",
    b"created_date,agency,complaint_type\ninvalid,NYPD,NOISE\n",
])
def test_invalid_csv(content):
    with pytest.raises(ValueError):
        service.parse_resolution_csv(content)


@pytest.mark.parametrize("value", ["nan", "inf", "abc"])
def test_invalid_csv_coordinate(value):
    with pytest.raises(ValueError):
        service.parse_resolution_csv(csv_bytes([
            {**RECORD, "latitude": value},
        ]))


def test_csv_upload_limit():
    with pytest.raises(ValueError):
        service.parse_resolution_csv(
            b"x" * (SETTINGS.maximum_upload_bytes + 1)
        )


def test_csv_batch_limit():
    with pytest.raises(ValueError):
        service.parse_resolution_csv(csv_bytes([RECORD] * 101))


@pytest.mark.parametrize("name,count", [
    ("single", 1),
    ("batch", 2),
])
def test_demonstrations(name, count):
    payload = service.load_resolution_demonstration(name)

    actual = len(payload["records"]) if name == "batch" else 1

    assert actual == count
    assert payload["estimator"] == "complaint_median"


def test_unknown_demonstration():
    with pytest.raises(ValueError):
        service.load_resolution_demonstration("unknown")


@pytest.mark.parametrize("hours", [0, 1.25, 24, 10000])
def test_valid_response_consistency(hours):
    data = prediction(hours)

    assert service.validate_prediction_consistency(
        data,
        "complaint_median",
    ) == data


@pytest.mark.parametrize("changes", [
    {"predicted_resolution_days": 3.0},
    {"predicted_resolution_hours": -1.0},
    {"predicted_resolution_hours": float("inf")},
    {"production_ready": True},
    {"estimator": "global_mean"},
])
def test_invalid_response_consistency(changes):
    with pytest.raises(ValueError):
        service.validate_prediction_consistency(
            {**prediction(), **changes},
            "complaint_median",
        )


@pytest.mark.parametrize("estimator", SETTINGS.resolution_supported_estimators)
def test_single_http_integration(estimator):
    payload = service.build_resolution_payload(RECORD, estimator)
    calls = []

    def handler(request):
        calls.append(request)

        assert request.method == "POST"
        assert request.url.path == "/api/v1/resolution/predict"
        assert json.loads(request.content) == payload

        return httpx.Response(
            200,
            json=prediction(estimator=estimator),
            headers={"X-Request-ID": REQUEST_ID},
        )

    result = service.request_resolution(
        payload,
        transport=httpx.MockTransport(handler),
    )

    assert len(calls) == 1
    assert result.status_code == 200
    assert result.request_id == REQUEST_ID
    assert result.data["estimator"] == estimator


def test_batch_http_integration():
    payload = service.build_resolution_batch_payload([RECORD, RECORD])

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/v1/resolution/predict/batch"
        assert json.loads(request.content) == payload

        return httpx.Response(
            200,
            json={"predictions": [prediction(24), prediction(48)]},
            headers={"X-Request-ID": REQUEST_ID},
        )

    result = service.request_resolution_batch(
        payload,
        transport=httpx.MockTransport(handler),
    )
    assert result.request_id == REQUEST_ID

    assert [
        item["predicted_resolution_hours"]
        for item in result.data["predictions"]
    ] == [24.0, 48.0]



def test_batch_response_length_mismatch():
    payload = service.build_resolution_batch_payload(
        [RECORD, RECORD]
    )

    def handler(request):
        assert len(json.loads(request.content)["records"]) == 2

        return httpx.Response(
            200,
            json={"predictions": [prediction()]},
            headers={"X-Request-ID": REQUEST_ID},
        )

    with pytest.raises(FrontendAPIError) as captured:
        service.request_resolution_batch(
            payload,
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"

def test_invalid_request_never_sent():
    calls = []

    def handler(request):
        calls.append(request)
        raise AssertionError("Invalid input reached HTTP transport.")

    with pytest.raises(ValueError):
        service.request_resolution(
            {**RECORD, "agency": ""},
            transport=httpx.MockTransport(handler),
        )

    assert not calls


@pytest.mark.parametrize("status,code", [
    (400, "BAD_REQUEST"),
    (413, "PAYLOAD_TOO_LARGE"),
    (422, "VALIDATION_ERROR"),
    (500, "INTERNAL_SERVER_ERROR"),
    (503, "MODEL_UNAVAILABLE"),
])
def test_http_error(status, code):
    def handler(request):
        return httpx.Response(
            status,
            json={
                "error": {
                    "code": code,
                    "message": "Controlled error.",
                    "details": [],
                },
                "request_id": REQUEST_ID,
            },
        )

    with pytest.raises(FrontendAPIError) as captured:
        service.request_resolution(
            service.build_resolution_payload(RECORD),
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == code


@pytest.mark.parametrize("exception,code", [
    (httpx.ReadTimeout, "TIMEOUT"),
    (httpx.ConnectError, "CONNECTION_ERROR"),
])
def test_transport_error(exception, code):
    def handler(request):
        raise exception("Controlled error.", request=request)

    with pytest.raises(FrontendAPIError) as captured:
        service.request_resolution(
            service.build_resolution_payload(RECORD),
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == code


def test_invalid_response():
    def handler(request):
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(FrontendAPIError) as captured:
        service.request_resolution(
            service.build_resolution_payload(RECORD),
            transport=httpx.MockTransport(handler),
        )

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"


def test_initial_render():
    app = make_app().run()

    assert not app.exception
    assert not app.error
    assert len(app.radio) == 1
    assert len(app.selectbox) == 1
    assert app.selectbox[0].value == "complaint_median"
    assert len(app.selectbox[0].options) == 5
    assert len(app.text_input) == 11
    assert len(app.button) == 1
    assert not app.success


def test_single_prediction_submission():
    result = APIResult(prediction(), 200, REQUEST_ID)

    with patch(
        "src.frontend.pages.resolution.request_resolution",
        return_value=result,
    ) as mocked:

        app = make_app().run()

        assert mocked.call_count == 0

        app.button(key="resolution_submit").click().run()

        assert not app.exception
        assert mocked.call_count == 1

        assert any(
            metric.label == "Estimated closure hours"
            for metric in app.metric
        )

        app.text_input(
            key="resolution_agency"
        ).set_value("HPD").run()

        assert mocked.call_count == 1

        assert not any(
            metric.label == "Estimated closure hours"
            for metric in app.metric
        )


def test_estimator_selection():
    result = APIResult(
        prediction(estimator="xgboost"),
        200,
        REQUEST_ID,
    )

    with patch(
        "src.frontend.pages.resolution.request_resolution",
        return_value=result,
    ) as mocked:

        app = make_app().run()

        app.selectbox(
            key="resolution_estimator"
        ).set_value("xgboost").run()

        assert mocked.call_count == 0

        app.button(key="resolution_submit").click().run()

        assert mocked.call_count == 1
        assert mocked.call_args.args[0]["estimator"] == "xgboost"


def test_invalid_form_blocks_submission():
    with patch(
        "src.frontend.pages.resolution.request_resolution"
    ) as mocked:

        app = make_app().run()

        app.text_input(
            key="resolution_agency"
        ).set_value("").run()

        assert not app.exception
        assert app.error
        assert not app.button
        assert mocked.call_count == 0


def test_batch_prediction_submission():
    result = APIResult(
        {"predictions": [prediction(24), prediction(48)]},
        200,
        REQUEST_ID,
    )

    with patch(
        "src.frontend.pages.resolution.request_resolution_batch",
        return_value=result,
    ) as mocked:

        app = make_app().run()

        app.radio(
            key="resolution_input_mode"
        ).set_value("Batch CSV").run()

        assert mocked.call_count == 0

        app.button(key="resolution_submit").click().run()

        assert not app.exception
        assert mocked.call_count == 1

        assert any(
            metric.label == "Predicted records"
            for metric in app.metric
        )

        app.radio(
            key="resolution_batch_source"
        ).set_value("Upload CSV").run()

        assert mocked.call_count == 1
        assert not app.button

        assert not any(
            metric.label == "Predicted records"
            for metric in app.metric
        )


def test_page_error_feedback():
    with patch(
        "src.frontend.pages.resolution.request_resolution",
        side_effect=ValueError("Sensitive internal diagnostic."),
    ) as mocked:

        app = make_app().run()

        app.button(key="resolution_submit").click().run()

        assert mocked.call_count == 1
        assert not app.exception
        assert app.error

        assert all(
            "Sensitive internal diagnostic" not in error.value
            for error in app.error
        )
