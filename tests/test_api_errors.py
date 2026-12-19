import asyncio
import json
import logging
import re

import pytest

from fastapi.testclient import TestClient

from src.api.config import get_settings
from src.api.main import create_app
from src.api.schemas.errors import ErrorResponse

from src.api.middleware import (
    RequestProtectionMiddleware,
)

from src.api.logging_config import (
    JSONLogFormatter,
    configure_api_logging,
)

from src.api.services.model_registry import (
    ModelRegistry,
    ModelUnavailableError,
)


PRIVATE_SENTINEL = "PRIVATE_ERROR_TEST_SENTINEL"


@pytest.fixture
def client():

    with TestClient(create_app()) as test_client:
        yield test_client


def assert_error(response, status, code):

    assert response.status_code == status

    parsed = ErrorResponse.model_validate(
        response.json()
    )

    assert parsed.error.code == code

    assert parsed.request_id == (
        response.headers["X-Request-ID"]
    )

    assert re.fullmatch(
        r"[a-f0-9]{32}",
        parsed.request_id
    )

    return parsed


@pytest.mark.parametrize(
    "method,path,status,code",
    [
        ("GET", "/unknown", 404, "NOT_FOUND"),
        (
            "GET",
            "/api/v1/models/unknown",
            404,
            "NOT_FOUND"
        ),
        (
            "POST",
            "/health",
            405,
            "METHOD_NOT_ALLOWED"
        ),
        (
            "POST",
            "/api/v1/forecast/predict",
            422,
            "VALIDATION_ERROR"
        ),
        (
            "POST",
            "/api/v1/resolution/predict",
            422,
            "VALIDATION_ERROR"
        ),
        (
            "POST",
            "/api/v1/anomaly/predict",
            422,
            "VALIDATION_ERROR"
        ),
    ]
)
def test_standard_error_envelope(
    client,
    method,
    path,
    status,
    code,
):

    response = client.request(
        method,
        path,
        json={} if method == "POST" else None
    )

    assert_error(response, status, code)


def test_method_not_allowed_header(client):

    response = client.post("/health")

    assert_error(
        response,
        405,
        "METHOD_NOT_ALLOWED"
    )

    assert "GET" in response.headers["allow"]


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/health",
        "/ready",
        "/api/v1/models",
        "/api/v1/models/forecasting",
        "/api/v1/models/resolution",
        "/api/v1/models/anomaly",
        "/openapi.json",
    ]
)
def test_success_request_id(client, path):

    response = client.get(path)

    assert response.status_code == 200

    assert re.fullmatch(
        r"[a-f0-9]{32}",
        response.headers["X-Request-ID"]
    )


def test_unique_request_ids(client):

    ids = [
        client.get("/health").headers[
            "X-Request-ID"
        ]
        for _ in range(10)
    ]

    assert len(set(ids)) == 10


def test_client_request_id_not_trusted(client):

    response = client.get(
        "/health",
        headers={
            "X-Request-ID": PRIVATE_SENTINEL
        }
    )

    assert (
        response.headers["X-Request-ID"]
        != PRIVATE_SENTINEL
    )


@pytest.mark.parametrize(
    "offset,expected_status",
    [
        (-1, 422),
        (0, 422),
        (1, 413),
        (1024, 413),
    ]
)
def test_body_size_boundary(
    client,
    offset,
    expected_status,
):

    limit = get_settings().max_request_body_bytes

    response = client.post(
        "/api/v1/forecast/predict",
        content=b" " * (limit + offset),
        headers={
            "Content-Type": "application/json"
        }
    )

    code = (
        "PAYLOAD_TOO_LARGE"
        if expected_status == 413
        else "VALIDATION_ERROR"
    )

    assert_error(
        response,
        expected_status,
        code
    )


def test_malformed_json(client):

    response = client.post(
        "/api/v1/forecast/predict",
        content=b"{",
        headers={
            "Content-Type": "application/json"
        }
    )

    assert_error(
        response,
        422,
        "VALIDATION_ERROR"
    )


def test_validation_input_sanitized(client):

    response = client.post(
        "/api/v1/resolution/predict",
        json={
            "created_date": PRIVATE_SENTINEL,
            "agency": [],
            "complaint_type": "NOISE",
            PRIVATE_SENTINEL: PRIVATE_SENTINEL,
        }
    )

    assert_error(
        response,
        422,
        "VALIDATION_ERROR"
    )

    assert PRIVATE_SENTINEL not in response.text


def test_unexpected_exception():

    app = create_app()

    @app.get("/_test/error")
    def fail():
        raise RuntimeError(PRIVATE_SENTINEL)

    with TestClient(
        app,
        raise_server_exceptions=False
    ) as client:

        response = client.get("/_test/error")

        assert_error(
            response,
            500,
            "INTERNAL_SERVER_ERROR"
        )

        assert PRIVATE_SENTINEL not in response.text


def test_dependency_model_unavailable():

    app = create_app()

    @app.get("/_test/unavailable")
    def fail():
        raise ModelUnavailableError(
            PRIVATE_SENTINEL
        )

    with TestClient(app) as client:

        response = client.get(
            "/_test/unavailable"
        )

        assert_error(
            response,
            503,
            "MODEL_UNAVAILABLE"
        )


def test_readiness_contract_preserved():

    def fail():
        raise RuntimeError(PRIVATE_SENTINEL)

    app = create_app()

    app.state.registry_factory = (
        lambda: ModelRegistry(
            loaders={
                "forecasting": fail,
                "resolution": fail,
                "anomaly": fail,
            }
        )
    )

    with TestClient(app) as client:

        response = client.get("/ready")

        assert response.status_code == 503
        assert response.json()["ready"] is False

        assert (
            response.json()["available_models"]
            == 0
        )

        assert "X-Request-ID" in response.headers

        assert client.get(
            "/health"
        ).status_code == 200


def test_json_log_formatter():

    record = logging.LogRecord(
        "nyc311.api.access",
        logging.INFO,
        "",
        0,
        "request_completed",
        (),
        None
    )

    record.request_id = "a" * 32
    record.status_code = 200
    record.private_payload = PRIVATE_SENTINEL

    payload = json.loads(
        JSONLogFormatter().format(record)
    )

    assert payload["event"] == "request_completed"
    assert payload["request_id"] == "a" * 32
    assert payload["status_code"] == 200

    assert PRIVATE_SENTINEL not in json.dumps(
        payload
    )


def test_logging_configuration_idempotent():

    configure_api_logging()
    logger = configure_api_logging()

    handlers = [
        handler
        for handler in logger.handlers
        if getattr(
            handler,
            "_nyc311_json_handler",
            False
        )
    ]

    assert len(handlers) == 1


def test_log_request_correlation(client):

    records = []

    class MemoryHandler(logging.Handler):

        def emit(self, record):
            records.append(self.format(record))

    handler = MemoryHandler()
    handler.setFormatter(JSONLogFormatter())

    logger = logging.getLogger(
        "nyc311.api.access"
    )

    logger.addHandler(handler)

    try:

        response = client.get(
            "/health?private=" + PRIVATE_SENTINEL
        )

    finally:

        logger.removeHandler(handler)

    payloads = [
        json.loads(record)
        for record in records
    ]

    assert any(
        item.get("request_id")
        == response.headers["X-Request-ID"]
        for item in payloads
    )

    assert PRIVATE_SENTINEL not in json.dumps(
        payloads
    )


@pytest.mark.parametrize(
    "headers,chunks,expected_status",
    [
        (
            [],
            [b"1234", b"5678"],
            200
        ),
        (
            [],
            [b"1234", b"56789"],
            413
        ),
        (
            [(b"content-length", b"100")],
            [],
            413
        ),
        (
            [(b"content-length", b"2")],
            [b"1234"],
            400
        ),
        (
            [(b"content-length", b"invalid")],
            [],
            400
        ),
    ]
)
def test_asgi_body_protection(
    headers,
    chunks,
    expected_status,
):

    async def run():

        messages = []
        received = []

        async def downstream(
            scope,
            receive,
            send
        ):

            message = await receive()
            received.append(message["body"])

            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            })

            await send({
                "type": "http.response.body",
                "body": b"ok",
            })

        middleware = RequestProtectionMiddleware(
            downstream,
            max_request_body_bytes=8
        )

        queue = [
            {
                "type": "http.request",
                "body": chunk,
                "more_body": (
                    index < len(chunks) - 1
                ),
            }
            for index, chunk in enumerate(chunks)
        ]

        async def receive():

            if queue:
                return queue.pop(0)

            return {"type": "http.disconnect"}

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/test",
            "headers": headers,
            "query_string": b"",
            "state": {},
        }

        await middleware(
            scope,
            receive,
            send
        )

        assert messages[0]["status"] == (
            expected_status
        )

        if expected_status == 200:

            assert received == [
                b"".join(chunks)
            ]

        else:

            assert not received

    asyncio.run(run())


def test_endpoint_inventory_preserved():

    paths = create_app().openapi()["paths"]

    assert len(paths) == 10

    assert "/health" in paths
    assert "/ready" in paths
    assert "/api/v1/models" in paths
