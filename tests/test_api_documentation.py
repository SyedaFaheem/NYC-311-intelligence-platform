"""Regression tests for public API documentation."""

import json
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app

from src.api.schemas.forecast import ForecastRequest

from src.api.schemas.resolution import (
    ResolutionRequest,
    ResolutionBatchRequest,
)

from src.api.schemas.anomaly import (
    AnomalyRequest,
    AnomalyBatchRequest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PAYLOAD_DIR = PROJECT_ROOT / "examples/payloads"

OPERATIONS = [
    ("get", "/"),
    ("get", "/health"),
    ("get", "/ready"),
    ("get", "/api/v1/models"),
    ("get", "/api/v1/models/{model_name}"),
    ("post", "/api/v1/forecast/predict"),
    ("post", "/api/v1/resolution/predict"),
    ("post", "/api/v1/resolution/predict/batch"),
    ("post", "/api/v1/anomaly/predict"),
    ("post", "/api/v1/anomaly/predict/batch"),
]

PREDICTION_PATHS = [
    path
    for method, path in OPERATIONS
    if method == "post"
]

ERROR_CASES = []

for method, path in OPERATIONS:
    statuses = [400, 413, 500]

    if method == "post":
        statuses.extend([422, 503])

    if path == "/api/v1/models/{model_name}":
        statuses.extend([404, 422])

    if path == "/ready":
        statuses.append(503)

    for status in sorted(statuses):
        expected_schema = (
            "ReadinessResponse"
            if path == "/ready" and status == 503
            else "ErrorResponse"
        )

        ERROR_CASES.append(
            (method, path, status, expected_schema)
        )

PAYLOAD_CASES = [
    ("forecast.json", ForecastRequest),
    ("resolution.json", ResolutionRequest),
    ("resolution_batch.json", ResolutionBatchRequest),
    ("anomaly.json", AnomalyRequest),
    ("anomaly_batch.json", AnomalyBatchRequest),
]


@pytest.fixture(scope="module")
def application():
    return create_app()


@pytest.fixture(scope="module")
def specification(application):
    return application.openapi()


@pytest.fixture(scope="module")
def client(application):
    with TestClient(application) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "path,expected_content_type",
    [
        ("/docs", "text/html"),
        ("/redoc", "text/html"),
        ("/openapi.json", "application/json"),
    ],
)
def test_documentation_interface(
    client,
    path,
    expected_content_type,
):
    response = client.get(path)

    assert response.status_code == 200

    assert expected_content_type in (
        response.headers["content-type"]
    )

    assert response.headers.get("X-Request-ID")

    if path == "/openapi.json":
        assert response.json()["openapi"] == "3.1.0"
    else:
        assert "<html" in response.text.lower()


def test_application_operation_inventory(specification):
    actual = {
        (method, path)
        for path, path_item in specification["paths"].items()
        for method in path_item
        if method in {
            "get", "post", "put", "patch",
            "delete", "head", "options",
        }
    }

    assert actual == set(OPERATIONS)


@pytest.mark.parametrize("method,path", OPERATIONS)
def test_operation_metadata(
    specification,
    method,
    path,
):
    operation = specification["paths"][path][method]

    assert operation.get("operationId")
    assert operation.get("summary")
    assert operation.get("tags")
    assert operation.get("description")

    success = operation["responses"]["200"]

    assert success["content"]["application/json"]["schema"]


@pytest.mark.parametrize("path", PREDICTION_PATHS)
def test_prediction_request_example(
    specification,
    path,
):
    media = specification["paths"][path]["post"][
        "requestBody"
    ]["content"]["application/json"]

    assert media.get("example") or media.get("examples")


@pytest.mark.parametrize(
    "method,path,status,expected_schema",
    ERROR_CASES,
)
def test_documented_error_contract(
    specification,
    method,
    path,
    status,
    expected_schema,
):
    response = specification["paths"][path][method][
        "responses"
    ][str(status)]

    actual_reference = response[
        "content"
    ]["application/json"]["schema"]["$ref"]

    assert actual_reference == (
        f"#/components/schemas/{expected_schema}"
    )


def test_schema_reference_integrity(specification):
    references = []

    def collect_references(value):
        if isinstance(value, dict):
            if "$ref" in value:
                references.append(value["$ref"])

            for item in value.values():
                collect_references(item)

        elif isinstance(value, list):
            for item in value:
                collect_references(item)

    collect_references(specification)

    assert references

    for reference in references:
        assert reference.startswith("#/")

        target = specification

        for part in reference[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            target = target[part]

        assert target is not None


def test_unique_operation_identifiers(specification):
    identifiers = [
        specification["paths"][path][method]["operationId"]
        for method, path in OPERATIONS
    ]

    assert len(identifiers) == len(set(identifiers))


def test_openapi_caching(application):
    first = application.openapi()
    second = application.openapi()

    assert first is second


@pytest.mark.parametrize(
    "filename,request_schema",
    PAYLOAD_CASES,
)
def test_example_payload_schema(filename, request_schema):
    payload = json.loads(
        (PAYLOAD_DIR / filename).read_text(
            encoding="utf-8"
        )
    )

    validated = request_schema.model_validate(payload)

    assert isinstance(validated, request_schema)
