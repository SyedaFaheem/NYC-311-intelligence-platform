"""Automated tests for frontend HTTP communication."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import json

import httpx
import pytest

from src.frontend.api_client import (
    FrontendAPIClient,
    FrontendAPIError,
    ResponseContract,
    ContractViolation,
    APIResult,
    OPERATIONS,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "docs/openapi.json"

SPEC = json.loads(
    SPEC_PATH.read_text(encoding="utf-8")
)

REQUEST_ID = "a" * 32
HEADERS = {"X-Request-ID": REQUEST_ID}


@pytest.fixture
def settings():
    return SimpleNamespace(
        api_base_url="http://127.0.0.1:8000",
        api_timeout_seconds=30,
        api_connect_timeout_seconds=5,
        maximum_batch_size=100,
        maximum_request_body_bytes=1048576,
        anomaly_threshold=0.5355093104846681,
    )


def example(operation, status=200):
    method, path = OPERATIONS[operation]

    media = (
        SPEC["paths"][path][method.lower()]
        ["responses"][str(status)]
        ["content"]["application/json"]
    )

    if "example" in media:
        return deepcopy(media["example"])

    for item in media.get("examples", {}).values():
        if "value" in item:
            return deepcopy(item["value"])

    raise AssertionError("Missing documented response example.")


def payload(operation):
    return json.loads(
        (
            ROOT / "examples/payloads" / f"{operation}.json"
        ).read_text(encoding="utf-8")
    )


def make_client(settings, handler):
    return FrontendAPIClient(
        settings,
        openapi_path=SPEC_PATH,
        transport=httpx.MockTransport(handler)
    )


def health_response(request):
    return httpx.Response(
        200,
        json=example("health"),
        headers=HEADERS
    )


@pytest.mark.parametrize("operation", list(OPERATIONS))
def test_public_operations(settings, operation):
    method, path = OPERATIONS[operation]
    data = example(operation)

    expected_payload = (
        payload(operation)
        if method == "POST"
        else None
    )

    if operation == "model_metadata":
        path = path.replace("{model_name}", data["name"])

    calls = []

    def handler(request):
        calls.append(request)

        assert request.method == method
        assert request.url.path == path
        assert request.url.host == "127.0.0.1"

        if expected_payload is not None:
            assert json.loads(request.content) == expected_payload
            assert request.headers["Content-Type"] == "application/json"
        else:
            assert request.content == b""

        return httpx.Response(
            200,
            json=data,
            headers=HEADERS
        )

    with make_client(settings, handler) as client:
        call = getattr(client, operation)

        if method == "POST":
            result = call(expected_payload)
        elif operation == "model_metadata":
            result = call(data["name"])
        else:
            result = call()

    assert isinstance(result, APIResult)
    assert result.data == data
    assert result.status_code == 200
    assert result.request_id == REQUEST_ID
    assert len(calls) == 1


@pytest.mark.parametrize(
    "status,code",
    [
        (400, "BAD_REQUEST"),
        (404, "NOT_FOUND"),
        (405, "METHOD_NOT_ALLOWED"),
        (413, "PAYLOAD_TOO_LARGE"),
        (422, "VALIDATION_ERROR"),
        (500, "INTERNAL_SERVER_ERROR"),
        (503, "MODEL_UNAVAILABLE"),
        (429, "HTTP_ERROR"),
    ]
)
def test_http_errors(settings, status, code):
    def handler(request):
        return httpx.Response(
            status,
            headers=HEADERS,
            json={
                "error": {
                    "code": code,
                    "message": "PRIVATE_MARKER",
                    "details": []
                },
                "request_id": REQUEST_ID
            }
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.health()

    error = captured.value

    assert error.code == code
    assert error.status_code == status
    assert error.request_id == REQUEST_ID
    assert "PRIVATE_MARKER" not in str(error.to_dict())


@pytest.mark.parametrize(
    "exception_class,code",
    [
        (httpx.ConnectError, "CONNECTION_ERROR"),
        (httpx.ReadError, "CONNECTION_ERROR"),
        (httpx.RemoteProtocolError, "CONNECTION_ERROR"),
        (httpx.ConnectTimeout, "TIMEOUT"),
        (httpx.ReadTimeout, "TIMEOUT"),
        (httpx.WriteTimeout, "TIMEOUT"),
        (httpx.PoolTimeout, "TIMEOUT"),
    ]
)
def test_transport_errors(settings, exception_class, code):
    def handler(request):
        raise exception_class(
            "PRIVATE_MARKER",
            request=request
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.health()

    assert captured.value.code == code
    assert "PRIVATE_MARKER" not in str(captured.value)


@pytest.mark.parametrize(
    "invalid_payload",
    [
        None,
        [],
        "text",
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": float("-inf")},
        {1: "value"},
        {"value": {1, 2}},
        {"value": object()},
    ]
)
def test_invalid_serialization(settings, invalid_payload):
    def handler(request):
        pytest.fail("Invalid request reached transport.")

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.resolution(invalid_payload)

    assert captured.value.code == "REQUEST_VALIDATION_ERROR"


@pytest.mark.parametrize(
    "records",
    [
        None,
        [],
        "invalid",
        [1],
        [{}] * 101,
    ]
)
@pytest.mark.parametrize(
    "operation",
    ["resolution_batch", "anomaly_batch"]
)
def test_invalid_batch(settings, records, operation):
    def handler(request):
        pytest.fail("Invalid batch reached transport.")

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            getattr(client, operation)({"records": records})

    assert captured.value.code == "REQUEST_VALIDATION_ERROR"


def test_reduced_batch_limit(settings):
    settings.maximum_batch_size = 2

    with make_client(settings, health_response) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.resolution_batch({"records": [{}] * 3})

    assert captured.value.code == "REQUEST_VALIDATION_ERROR"


def test_oversized_body(settings):
    def handler(request):
        pytest.fail("Oversized request reached transport.")

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.resolution({"value": "x" * 1048576})

    assert captured.value.code == "PAYLOAD_TOO_LARGE"


def test_exact_serialized_byte_limit(settings):
    data = {"value": "é" * 10}

    body = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":")
    ).encode("utf-8")

    settings.maximum_request_body_bytes = len(body)

    with make_client(settings, health_response) as client:
        assert client._serialize("resolution", data) == body

    settings.maximum_request_body_bytes -= 1

    with make_client(settings, health_response) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client._serialize("resolution", data)

    assert captured.value.code == "PAYLOAD_TOO_LARGE"


@pytest.mark.parametrize(
    "destination",
    [
        "http://localhost:8000",
        "http://0.0.0.0:8000",
        "https://127.0.0.1:8000",
        "http://example.com:8000",
        "http://127.0.0.1:8000/path",
        "http://127.0.0.1:8000?query=1",
        "http://127.0.0.1:8000#fragment",
        "http://user@127.0.0.1:8000",
        "http://127.0.0.1:80",
        "http://127.0.0.1:65536",
        "http://127.0.0.1",
        "http://127.0.0.1:8000\n",
    ]
)
def test_invalid_destinations(settings, destination):
    settings.api_base_url = destination

    with pytest.raises(ValueError):
        FrontendAPIClient(settings, openapi_path=SPEC_PATH)


@pytest.mark.parametrize(
    "destination",
    [
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8000/",
        "http://127.0.0.1:9000",
    ]
)
def test_valid_destinations(settings, destination):
    settings.api_base_url = destination

    with make_client(settings, health_response) as client:
        assert client.health().status_code == 200


@pytest.mark.parametrize(
    "name",
    ["unknown", "../health", "", None, "FORECASTING"]
)
def test_invalid_model_selection(settings, name):
    def handler(request):
        pytest.fail("Invalid model name reached transport.")

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.model_metadata(name)

    assert captured.value.code == "REQUEST_VALIDATION_ERROR"


@pytest.mark.parametrize(
    "scenario",
    [
        "invalid_json",
        "wrong_media_type",
        "missing_field",
        "extra_field",
        "wrong_type",
        "production_ready_true",
        "missing_request_id",
        "invalid_request_id",
        "duplicate_json_key",
        "nonfinite_json",
    ]
)
def test_malformed_success_response(settings, scenario):
    data = example("health")
    headers = dict(HEADERS)

    def handler(request):
        if scenario == "invalid_json":
            return httpx.Response(
                200,
                content=b"invalid",
                headers={
                    **headers,
                    "Content-Type": "application/json"
                }
            )

        if scenario == "wrong_media_type":
            return httpx.Response(
                200,
                text=json.dumps(data),
                headers=headers
            )

        if scenario == "duplicate_json_key":
            return httpx.Response(
                200,
                content=b'{"alive":true,"alive":false}',
                headers={
                    **headers,
                    "Content-Type": "application/json"
                }
            )

        if scenario == "nonfinite_json":
            return httpx.Response(
                200,
                content=b'{"alive":NaN}',
                headers={
                    **headers,
                    "Content-Type": "application/json"
                }
            )

        if scenario == "missing_field":
            response_schema = (
                SPEC["paths"]["/health"]["get"]
                ["responses"]["200"]["content"]
                ["application/json"]["schema"]
            )

            if "$ref" in response_schema:
                response_schema = ResponseContract(SPEC).resolve(
                    response_schema["$ref"]
                )

            required_fields = response_schema.get("required", [])
            assert required_fields, (
                "Health response schema must define required fields."
            )
            required_field = required_fields[0]
            assert required_field in data
            data.pop(required_field)
        elif scenario == "extra_field":
            data["unexpected"] = "value"
        elif scenario == "wrong_type":
            data["alive"] = "true"
        elif scenario == "production_ready_true":
            data["production_ready"] = True
        elif scenario == "missing_request_id":
            headers.clear()
        elif scenario == "invalid_request_id":
            headers["X-Request-ID"] = "invalid"

        return httpx.Response(
            200,
            json=data,
            headers=headers
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.health()

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"


@pytest.mark.parametrize(
    "operation,field,value",
    [
        ("forecast", "forecast_date", "2030-01-01"),
        ("forecast", "forecast_horizon", 7),
        ("resolution", "estimator", "global_mean"),
        ("resolution", "predicted_resolution_days", 999999),
        ("anomaly", "threshold", 0.9),
        ("anomaly", "history_days", 27),
        ("anomaly", "request_date", "2030-01-01"),
        ("anomaly", "severity_provisional", False),
    ]
)
def test_prediction_semantic_mismatch(
    settings, operation, field, value
):
    data = example(operation)
    request_payload = payload(operation)

    if data[field] == value:
        pytest.fail("Mutation must change original value.")

    data[field] = value

    def handler(request):
        return httpx.Response(
            200,
            json=data,
            headers=HEADERS
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            getattr(client, operation)(request_payload)

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"


@pytest.mark.parametrize(
    "operation",
    ["resolution_batch", "anomaly_batch"]
)
def test_batch_response_length(settings, operation):
    data = example(operation)
    data["predictions"].append(
        deepcopy(data["predictions"][0])
    )

    def handler(request):
        return httpx.Response(
            200,
            json=data,
            headers=HEADERS
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            getattr(client, operation)(payload(operation))

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"


def test_readiness_503(settings):
    data = example("readiness")
    data["status"] = "not_ready"
    data["ready"] = False
    data["available_models"] = 2
    data["registry_status"] = "degraded"

    data["models"][0].update({
        "status": "unavailable",
        "available": False,
        "error_code": "MODEL_LOAD_FAILED"
    })

    def handler(request):
        return httpx.Response(
            503,
            json=data,
            headers=HEADERS
        )

    with make_client(settings, handler) as client:
        result = client.readiness()

    assert result.status_code == 503
    assert result.data["ready"] is False
    assert result.data["production_ready"] is False


def test_invalid_readiness_503(settings):
    def handler(request):
        return httpx.Response(
            503,
            json={"unexpected": True},
            headers=HEADERS
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.readiness()

    assert captured.value.code == "RESPONSE_CONTRACT_ERROR"


def test_redirect_not_followed(settings):
    calls = []

    def handler(request):
        calls.append(request)

        return httpx.Response(
            302,
            headers={"Location": "http://example.com"}
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError) as captured:
            client.health()

    assert captured.value.status_code == 302
    assert len(calls) == 1


def test_no_automatic_retry(settings):
    calls = []

    def handler(request):
        calls.append(request)

        raise httpx.ConnectError(
            "Unavailable",
            request=request
        )

    with make_client(settings, handler) as client:
        with pytest.raises(FrontendAPIError):
            client.health()

    assert len(calls) == 1


def test_context_manager_closes_client(settings):
    with make_client(settings, health_response) as client:
        assert client.closed is False

    assert client.closed is True


def test_explicit_close(settings):
    client = make_client(settings, health_response)

    client.close()
    client.close()

    assert client.closed is True


def test_closed_client_rejected(settings):
    client = make_client(settings, health_response)
    client.close()

    with pytest.raises(FrontendAPIError) as captured:
        client.health()

    assert captured.value.code == "CLIENT_CLOSED"


def test_client_reuse(settings):
    calls = []

    def handler(request):
        calls.append(request)
        return health_response(request)

    with make_client(settings, handler) as client:
        first = client.health()
        second = client.health()

    assert first.data == second.data
    assert len(calls) == 2


def test_timeout_configuration(settings):
    def handler(request):
        timeout = request.extensions["timeout"]

        assert timeout["connect"] == 5
        assert timeout["read"] == 30
        assert timeout["write"] == 30
        assert timeout["pool"] == 30

        return health_response(request)

    with make_client(settings, handler) as client:
        assert client.health().status_code == 200


def test_schema_unknown_keyword_rejected():
    contract = ResponseContract(SPEC)

    with pytest.raises(ContractViolation):
        contract.validate(
            "value",
            {"type": "string", "unsupported_keyword": True}
        )


def test_schema_boolean_not_integer():
    contract = ResponseContract(SPEC)

    with pytest.raises(ContractViolation):
        contract.validate(True, {"type": "integer"})


def test_schema_unresolved_reference():
    contract = ResponseContract(SPEC)

    with pytest.raises(ContractViolation):
        contract.validate(
            {},
            {"$ref": "#/components/schemas/UnknownSchema"}
        )
