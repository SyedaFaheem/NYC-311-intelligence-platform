"""Automated tests for the frontend System Status Page."""

import copy

import httpx
import pytest

from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from src.frontend.config import get_frontend_settings

from src.frontend.services import (
    system_status_service as service,
)

from src.api.schemas.system import (
    HealthResponse,
    ReadinessResponse,
    ModelRuntimeStatus,
)

from src.api.schemas.metadata import (
    ModelInventoryResponse,
    ModelMetadataResponse,
    ModelSummary,
)

STATUS_SETTINGS = get_frontend_settings()
STATUS_MODEL_NAMES = service.MODEL_NAMES
STATUS_TEST_REQUEST_ID = "a" * 32

APP_SCRIPT = """
from src.frontend.pages.system_status import render
render()
"""

def status_make_fixtures(unavailable=()):
    runtime = []
    summaries = []
    metadata = {}

    for name in STATUS_MODEL_NAMES:
        available = name not in unavailable

        model_runtime = ModelRuntimeStatus(
            name=name,
            status="available" if available else "failed",
            available=available,
            load_seconds=0.02 if available else None,
            load_attempts=1,
            error_code=None if available else "MODEL_LOAD_FAILED",
            production_ready=False,
        ).model_dump(mode="json")

        summary = ModelSummary(
            name=name,
            display_name=name.title(),
            artifact_version="1.0.0",
            model_type="Research model",
            available=available,
            status=model_runtime["status"],
            endpoints=[],
            production_ready=False,
        ).model_dump(mode="json")

        model_metadata = ModelMetadataResponse(
            **summary,
            purpose="Controlled testing only",
            training_data_period="2025",
            required_inputs=[],
            supported_capabilities=["Controlled demonstration"],
            configuration={},
            evaluation_metrics={},
            limitations=["Synthetic test fixture"],
            warning="Research use only.",
            runtime=model_runtime,
        ).model_dump(mode="json")

        runtime.append(model_runtime)
        summaries.append(summary)
        metadata[name] = model_metadata

    available_count = sum(
        item["available"] for item in runtime
    )

    ready = available_count == 3

    health = HealthResponse(
        status="alive",
        alive=True,
        api_version="1.0.0",
        lifecycle_status="running",
        production_ready=False,
    ).model_dump(mode="json")

    readiness = ReadinessResponse(
        status="ready" if ready else "not_ready",
        ready=ready,
        registry_status="ready" if ready else "degraded",
        initialized=True,
        available_models=available_count,
        total_models=3,
        models=runtime,
        production_ready=False,
    ).model_dump(mode="json")

    inventory = ModelInventoryResponse(
        total_models=3,
        available_models=available_count,
        models=summaries,
        production_ready=False,
    ).model_dump(mode="json")

    overview = {
        "project_name": STATUS_SETTINGS.project_name,
        "api_title": "NYC 311 Intelligence API",
        "api_version": "1.0.0",
        "api_prefix": "/api/v1",
        "status": "running",
        "environment": "development",
        "production_ready": False,
        "models_initialized": ready,
        "public_deployment_enabled": False,
        "documentation_url": "/docs",
        "redoc_url": "/redoc",
        "openapi_url": "/openapi.json",
        "message": "Controlled testing only.",
    }

    return {
        "/": (200, overview),
        "/health": (200, health),
        "/ready": (200 if ready else 503, readiness),
        "/api/v1/models": (200, inventory),
        **{
            f"/api/v1/models/{name}": (
                200,
                metadata[name],
            )
            for name in STATUS_MODEL_NAMES
        },
    }


def status_mock_transport(fixtures, failures=None):
    calls = []
    failures = failures or {}

    def handler(request):
        path = request.url.path

        calls.append({
            "method": request.method,
            "path": path,
        })

        failure = failures.get(path)

        if failure == "connection":
            raise httpx.ConnectError(
                "Controlled connection failure",
                request=request,
            )

        if failure == "timeout":
            raise httpx.ReadTimeout(
                "Controlled timeout",
                request=request,
            )

        if failure == "invalid":
            return httpx.Response(
                200,
                json={},
                headers={
                    "X-Request-ID": STATUS_TEST_REQUEST_ID
                },
            )

        if isinstance(failure, int):
            return httpx.Response(
                failure,
                json={
                    "error": {
                        "code": (
                            "MODEL_UNAVAILABLE"
                            if failure == 503
                            else "INTERNAL_SERVER_ERROR"
                        ),
                        "message": "Controlled failure.",
                        "details": [],
                    },
                    "request_id": STATUS_TEST_REQUEST_ID,
                },
                headers={
                    "X-Request-ID": STATUS_TEST_REQUEST_ID
                },
            )

        code, data = fixtures[path]

        return httpx.Response(
            code,
            json=data,
            headers={
                "X-Request-ID": STATUS_TEST_REQUEST_ID
            },
        )

    return httpx.MockTransport(handler), calls


@pytest.fixture
def fixtures():
    return status_make_fixtures()


@pytest.fixture
def ready_snapshot(fixtures):
    transport, _ = status_mock_transport(fixtures)

    return service.collect_system_status(
        transport=transport
    )


def test_utc_timestamp():
    from datetime import datetime

    value = datetime.fromisoformat(
        service.utc_timestamp()
    )

    assert value.utcoffset().total_seconds() == 0


@pytest.mark.parametrize("name", STATUS_MODEL_NAMES)
def test_valid_model_name(name):
    assert service.validate_model_name(name) == name


@pytest.mark.parametrize("name", [
    "",
    "FORECASTING",
    "unknown",
    "../forecasting",
    None,
    1,
    [],
])
def test_invalid_model_name(name):
    with pytest.raises(ValueError):
        service.validate_model_name(name)


@pytest.mark.parametrize("unavailable", [
    (),
    ("forecasting",),
    ("resolution",),
    ("anomaly",),
    ("forecasting", "resolution"),
    ("forecasting", "resolution", "anomaly"),
])
def test_valid_model_inventory(unavailable):
    fixtures = status_make_fixtures(unavailable)

    assert service.validate_model_inventory(
        fixtures["/api/v1/models"][1]
    )


@pytest.mark.parametrize("field,value", [
    ("total_models", 2),
    ("available_models", 4),
    ("available_models", True),
    ("available_models", "3"),
    ("production_ready", True),
    ("models", []),
    ("models", None),
])
def test_invalid_inventory(fixtures, field, value):
    data = copy.deepcopy(
        fixtures["/api/v1/models"][1]
    )

    data[field] = value

    assert not service.validate_model_inventory(data)


def test_duplicate_inventory_identity(fixtures):
    data = copy.deepcopy(
        fixtures["/api/v1/models"][1]
    )

    data["models"][1]["name"] = "forecasting"

    assert not service.validate_model_inventory(data)


def test_invalid_model_availability(fixtures):
    data = copy.deepcopy(
        fixtures["/api/v1/models"][1]
    )

    data["models"][0]["available"] = "true"

    assert not service.validate_model_inventory(data)


def test_valid_ready_response(fixtures):
    assert service.validate_readiness(
        fixtures["/ready"][1],
        200,
    )


def test_valid_degraded_response():
    fixtures = status_make_fixtures(
        ("anomaly",)
    )

    assert service.validate_readiness(
        fixtures["/ready"][1],
        503,
    )


@pytest.mark.parametrize("code", [
    201, 400, 404, 500, 503,
])
def test_invalid_ready_status(fixtures, code):
    assert not service.validate_readiness(
        fixtures["/ready"][1],
        code,
    )


@pytest.mark.parametrize("field,value", [
    ("ready", False),
    ("ready", "true"),
    ("initialized", False),
    ("status", "not_ready"),
    ("available_models", 1),
    ("production_ready", True),
])
def test_invalid_readiness_body(fixtures, field, value):
    data = copy.deepcopy(fixtures["/ready"][1])

    data[field] = value

    assert not service.validate_readiness(data, 200)


def test_ready_snapshot(ready_snapshot):
    summary = ready_snapshot["summary"]

    assert summary["state"] == "ready"
    assert summary["technical_ready"] is True
    assert summary["alive"] is True
    assert summary["available_models"] == 3
    assert summary["production_ready"] is False


@pytest.mark.parametrize("name", STATUS_MODEL_NAMES)
def test_degraded_snapshot(name):
    fixtures = status_make_fixtures((name,))

    transport, _ = status_mock_transport(fixtures)

    snapshot = service.collect_system_status(
        transport=transport
    )

    assert snapshot["summary"]["state"] == "degraded"
    assert snapshot["summary"]["technical_ready"] is False
    assert snapshot["summary"]["available_models"] == 2
    assert snapshot["observations"]["readiness"]["success"]
    assert snapshot["observations"]["readiness"]["status_code"] == 503


@pytest.mark.parametrize("endpoint", [
    "/health",
    "/ready",
    "/api/v1/models",
    "/",
])
@pytest.mark.parametrize("failure", [
    "timeout",
    "connection",
    "invalid",
    500,
])
def test_partial_endpoint_failure(
    fixtures,
    endpoint,
    failure,
):
    transport, calls = status_mock_transport(
        fixtures,
        {endpoint: failure},
    )

    snapshot = service.collect_system_status(
        transport=transport
    )

    assert snapshot["summary"]["state"] == "partial"
    assert snapshot["summary"]["connectivity"] == "connected"
    assert len(calls) == 4

    assert sum(
        item["success"]
        for item in snapshot["observations"].values()
    ) == 3


@pytest.mark.parametrize("failure,expected", [
    ("connection", "unavailable"),
    ("timeout", "unknown"),
])
def test_total_transport_failure(
    fixtures,
    failure,
    expected,
):
    transport, _ = status_mock_transport(
        fixtures,
        {
            path: failure
            for path in (
                "/health",
                "/ready",
                "/",
                "/api/v1/models",
            )
        },
    )

    snapshot = service.collect_system_status(
        transport=transport
    )

    assert snapshot["summary"]["state"] == expected
    assert snapshot["summary"]["technical_ready"] is None
    assert snapshot["summary"]["available_models"] is None


def test_availability_mismatch(fixtures):
    degraded = status_make_fixtures(("anomaly",))

    fixtures["/api/v1/models"] = degraded[
        "/api/v1/models"
    ]

    transport, _ = status_mock_transport(fixtures)

    snapshot = service.collect_system_status(
        transport=transport
    )

    assert not snapshot["summary"]["consistent"]
    assert snapshot["summary"]["technical_ready"] is None

    assert "MODEL_AVAILABILITY_MISMATCH" in (
        snapshot["summary"]["issues"]
    )


def test_api_version_mismatch(fixtures):
    fixtures["/"][1]["api_version"] = "2.0.0"

    transport, _ = status_mock_transport(fixtures)

    snapshot = service.collect_system_status(
        transport=transport
    )

    assert "API_VERSION_MISMATCH" in (
        snapshot["summary"]["issues"]
    )

    assert snapshot["summary"]["technical_ready"] is None


def test_read_only_operations(fixtures):
    transport, calls = status_mock_transport(fixtures)

    service.collect_system_status(transport=transport)

    assert len(calls) == 4

    assert all(
        call["method"] == "GET"
        for call in calls
    )

    assert {call["path"] for call in calls} == {
        "/",
        "/health",
        "/ready",
        "/api/v1/models",
    }


def test_request_identifiers(ready_snapshot):
    assert all(
        item["request_id"] == STATUS_TEST_REQUEST_ID
        for item in ready_snapshot["observations"].values()
    )


def test_status_timestamps(ready_snapshot):
    from datetime import datetime

    start = datetime.fromisoformat(
        ready_snapshot["started_at"]
    )

    end = datetime.fromisoformat(
        ready_snapshot["completed_at"]
    )

    assert end >= start


@pytest.mark.parametrize("name", STATUS_MODEL_NAMES)
def test_model_metadata(fixtures, name):
    transport, calls = status_mock_transport(fixtures)

    observation = service.request_model_metadata(
        name,
        transport=transport,
    )

    assert observation["success"]
    assert observation["data"]["name"] == name
    assert observation["data"]["production_ready"] is False
    assert len(calls) == 1


def test_unavailable_model_metadata():
    fixtures = status_make_fixtures(("anomaly",))

    transport, _ = status_mock_transport(fixtures)

    observation = service.request_model_metadata(
        "anomaly",
        transport=transport,
    )

    assert observation["success"]
    assert observation["data"]["available"] is False


def test_metadata_identity_mismatch(fixtures):
    fixtures["/api/v1/models/forecasting"] = (
        fixtures["/api/v1/models/resolution"]
    )

    transport, _ = status_mock_transport(fixtures)

    observation = service.request_model_metadata(
        "forecasting",
        transport=transport,
    )

    assert not observation["success"]
    assert observation["data"] is None
    assert observation["error_code"] == "RESPONSE_CONTRACT_ERROR"


@pytest.mark.parametrize("failure,code", [
    ("connection", "CONNECTION_ERROR"),
    ("timeout", "TIMEOUT"),
    ("invalid", "RESPONSE_CONTRACT_ERROR"),
    (500, "INTERNAL_SERVER_ERROR"),
    (503, "MODEL_UNAVAILABLE"),
])
def test_metadata_errors(fixtures, failure, code):
    transport, _ = status_mock_transport(
        fixtures,
        {"/api/v1/models/forecasting": failure},
    )

    observation = service.request_model_metadata(
        "forecasting",
        transport=transport,
    )

    assert not observation["success"]
    assert observation["error_code"] == code
    assert observation["data"] is None


def make_app():
    return AppTest.from_string(
        APP_SCRIPT,
        default_timeout=120,
    ).run(timeout=120)


def test_initial_render():
    with patch(
        "src.frontend.pages.system_status.collect_system_status"
    ) as collect, patch(
        "src.frontend.pages.system_status.request_model_metadata"
    ) as metadata:

        at = make_app()

        assert len(at.exception) == 0
        assert len(at.error) == 0
        assert len(at.metric) == 0

        assert collect.call_count == 0
        assert metadata.call_count == 0

        assert at.button(key="status_refresh")
        assert at.button(key="status_metadata_submit")


@pytest.mark.parametrize("unavailable", [
    (),
    ("anomaly",),
])
def test_status_submission(unavailable):
    fixtures = status_make_fixtures(unavailable)

    transport, _ = status_mock_transport(fixtures)

    snapshot = service.collect_system_status(
        transport=transport
    )

    with patch(
        "src.frontend.pages.system_status.collect_system_status",
        return_value=snapshot,
    ) as collect:

        at = make_app()

        at.button(
            key="status_refresh"
        ).click().run(timeout=120)

        metrics = {
            item.label: item.value
            for item in at.metric
        }

        assert collect.call_count == 1
        assert len(at.exception) == 0

        assert metrics["Backend connectivity"] == "Connected"

        assert metrics["Technical readiness"] == (
            "No" if unavailable else "Yes"
        )


def test_metadata_submission(fixtures):
    transport, _ = status_mock_transport(fixtures)

    observation = service.request_model_metadata(
        "resolution",
        transport=transport,
    )

    with patch(
        "src.frontend.pages.system_status.request_model_metadata",
        return_value=observation,
    ) as metadata:

        at = make_app()

        at.selectbox(
            key="status_model_name"
        ).select("resolution").run(timeout=120)

        assert metadata.call_count == 0

        at.button(
            key="status_metadata_submit"
        ).click().run(timeout=120)

        assert metadata.call_count == 1
        assert metadata.call_args.args[0] == "resolution"
        assert len(at.exception) == 0

        assert any(
            item.label == "Artifact version"
            for item in at.metric
        )


def test_stale_status_removed(ready_snapshot):
    with patch(
        "src.frontend.pages.system_status.collect_system_status",
        return_value=ready_snapshot,
    ) as collect:

        at = make_app()

        at.button(
            key="status_refresh"
        ).click().run(timeout=120)

        assert len(at.metric) == 3

        at.selectbox(
            key="status_model_name"
        ).select("anomaly").run(timeout=120)

        assert len(at.metric) == 0
        assert collect.call_count == 1


def test_safe_status_failure():
    with patch(
        "src.frontend.pages.system_status.collect_system_status",
        side_effect=RuntimeError("Private test detail"),
    ):
        at = make_app()

        at.button(
            key="status_refresh"
        ).click().run(timeout=120)

        assert len(at.error) > 0
        assert len(at.exception) == 0
        assert len(at.metric) == 0

        assert all(
            "Private test detail" not in item.value
            for item in at.error
        )


def test_safe_metadata_failure():
    with patch(
        "src.frontend.pages.system_status.request_model_metadata",
        side_effect=RuntimeError("Private test detail"),
    ):
        at = make_app()

        at.button(
            key="status_metadata_submit"
        ).click().run(timeout=120)

        assert len(at.error) > 0
        assert len(at.exception) == 0

        assert all(
            "Private test detail" not in item.value
            for item in at.error
        )
