"""Tests for operational and public model metadata endpoints."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.config import APISettings

from src.api.schemas.system import (
    HealthResponse,
    ReadinessResponse
)

from src.api.schemas.metadata import (
    ModelInventoryResponse,
    ModelMetadataResponse
)

from src.api.services.model_registry import (
    MODEL_NAMES,
    ModelRegistry,
    UnknownModelError
)

from src.api.services.metadata_service import (
    build_readiness,
    build_model_inventory,
    build_model_metadata
)


def successful_loader():
    return object()


def failed_loader():
    raise RuntimeError("PRIVATE_TEST_FAILURE_MARKER")


def make_application(failed_models=(), settings=None):

    loaders = {
        name: (
            failed_loader
            if name in failed_models
            else successful_loader
        )
        for name in MODEL_NAMES
    }

    application = create_app(settings)

    application.state.registry_factory = (
        lambda: ModelRegistry(loaders)
    )

    return application


@pytest.fixture
def client():

    with TestClient(make_application()) as test_client:
        yield test_client


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    payload = HealthResponse.model_validate(
        response.json()
    )

    assert payload.alive is True
    assert payload.status == "alive"


def test_readiness(client):

    response = client.get("/ready")

    assert response.status_code == 200

    payload = ReadinessResponse.model_validate(
        response.json()
    )

    assert payload.ready is True
    assert payload.initialized is True
    assert payload.available_models == 3
    assert len(payload.models) == 3


def test_inventory(client):

    response = client.get("/api/v1/models")

    assert response.status_code == 200

    payload = ModelInventoryResponse.model_validate(
        response.json()
    )

    assert payload.total_models == 3
    assert payload.available_models == 3

    assert [model.name for model in payload.models] == list(
        MODEL_NAMES
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_metadata(client, name):

    response = client.get(
        f"/api/v1/models/{name}"
    )

    assert response.status_code == 200

    payload = ModelMetadataResponse.model_validate(
        response.json()
    )

    assert payload.name == name
    assert payload.artifact_version == "1.0.0"
    assert payload.available
    assert payload.runtime.available
    assert payload.warning
    assert payload.limitations
    assert payload.required_inputs
    assert payload.evaluation_metrics


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "/ready",
        "/api/v1/models",
        "/api/v1/models/forecasting",
        "/api/v1/models/resolution",
        "/api/v1/models/anomaly"
    ]
)
def test_production_readiness_false(client, path):

    response = client.get(path)

    assert response.status_code == 200
    assert response.json()["production_ready"] is False


@pytest.mark.parametrize(
    "failed_models",
    [
        ("forecasting",),
        ("resolution",),
        ("anomaly",),
        ("forecasting", "anomaly"),
        tuple(MODEL_NAMES)
    ]
)
def test_degraded_readiness(failed_models):

    with TestClient(
        make_application(failed_models)
    ) as client:

        health = client.get("/health")
        readiness = client.get("/ready")
        inventory = client.get("/api/v1/models")

        assert health.status_code == 200
        assert readiness.status_code == 503
        assert inventory.status_code == 200

        payload = readiness.json()

        assert payload["ready"] is False

        assert payload["available_models"] == (
            3 - len(failed_models)
        )

        assert inventory.json()["available_models"] == (
            payload["available_models"]
        )

        unavailable = {
            model["name"]
            for model in payload["models"]
            if not model["available"]
        }

        assert unavailable == set(failed_models)

        assert "PRIVATE_TEST_FAILURE_MARKER" not in (
            readiness.text
        )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_unavailable_model_metadata(name):

    with TestClient(
        make_application((name,))
    ) as client:

        response = client.get(
            f"/api/v1/models/{name}"
        )

        assert response.status_code == 200

        payload = response.json()

        assert payload["available"] is False
        assert payload["runtime"]["available"] is False

        assert payload["runtime"]["error_code"] == (
            "MODEL_LOAD_FAILED"
        )

        assert "PRIVATE_TEST_FAILURE_MARKER" not in (
            response.text
        )


@pytest.mark.parametrize(
    "name",
    ["unknown", "FORECASTING", "not-a-model"]
)
def test_unknown_model(client, name):

    response = client.get(
        f"/api/v1/models/{name}"
    )

    assert response.status_code == 404

    payload = response.json()

    assert set(payload) == {"error", "request_id"}

    assert payload["error"]["code"] == "NOT_FOUND"

    assert (
        payload["error"]["message"]
        == "The requested resource was not found."
    )

    assert payload["error"]["details"] == []

    assert isinstance(payload["request_id"], str)
    assert payload["request_id"]

    assert (
        response.headers["X-Request-ID"]
        == payload["request_id"]
    )


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "/ready",
        "/api/v1/models",
        "/api/v1/models/anomaly"
    ]
)
def test_wrong_method(client, path):

    assert client.post(path).status_code == 405


def test_uninitialized_application():

    client = TestClient(create_app())

    try:

        assert client.get("/health").status_code == 200

        response = client.get("/ready")

        assert response.status_code == 503
        assert response.json()["initialized"] is False
        assert response.json()["available_models"] == 0

        assert client.get(
            "/api/v1/models"
        ).status_code == 200

        assert client.get(
            "/api/v1/models/anomaly"
        ).json()["available"] is False

    finally:
        client.close()


def test_shutdown_registry():

    application = make_application()

    with TestClient(application):
        registry = application.state.model_registry

    result = build_readiness(registry)

    assert result.ready is False
    assert result.initialized is False
    assert result.available_models == 0


def test_inventory_without_registry():

    result = build_model_inventory(
        None,
        "/api/v1"
    )

    assert result.available_models == 0
    assert len(result.models) == 3

    assert not any(
        model.available
        for model in result.models
    )


def test_unknown_model_service():

    with pytest.raises(UnknownModelError):

        build_model_metadata(
            None,
            "unknown",
            "/api/v1"
        )


def test_forecast_configuration(client):

    configuration = client.get(
        "/api/v1/models/forecasting"
    ).json()["configuration"]

    assert configuration["forecast_horizon_days"] == 1
    assert configuration["minimum_history_days"] == 28
    assert configuration["feature_count"] == 35


def test_resolution_configuration(client):

    configuration = client.get(
        "/api/v1/models/resolution"
    ).json()["configuration"]

    assert configuration["default_estimator"] == (
        "complaint_median"
    )

    assert configuration["feature_count"] == 23


def test_anomaly_configuration(client):

    configuration = client.get(
        "/api/v1/models/anomaly"
    ).json()["configuration"]

    assert configuration["history_days"] == 28
    assert configuration["feature_count"] == 7

    assert configuration["anomaly_threshold"] == (
        0.5355093104846681
    )

    assert configuration["medium_threshold"] == (
        0.5742872428964421
    )

    assert configuration["high_threshold"] == (
        0.5816079030106531
    )

    assert configuration["benchmark_threshold"] == 2.0
    assert configuration["severity_provisional"] is True


@pytest.mark.parametrize(
    "name",
    ["resolution", "anomaly"]
)
def test_runtime_batch_limit_metadata(name):

    settings = APISettings(
        max_batch_size=10
    )

    with TestClient(
        make_application(settings=settings)
    ) as client:

        response = client.get(
            f"/api/v1/models/{name}"
        )

        assert response.status_code == 200

        assert response.json()["configuration"][
            "maximum_batch_size"
        ] == 10


def test_custom_api_prefix():
    """Verify that unsupported API prefixes are rejected."""

    from pydantic import ValidationError

    with pytest.raises(ValidationError) as exc_info:
        APISettings(
            api_prefix="/api/test"
        )

    errors = exc_info.value.errors()

    assert any(
        error["loc"] == ("api_prefix",)
        and error["type"] == "literal_error"
        for error in errors
    )

    settings = APISettings(
        api_prefix="/api/v1"
    )

    assert settings.api_prefix == "/api/v1"


def test_metadata_catalog_isolation():

    first = build_model_metadata(
        None,
        "anomaly",
        "/api/v1"
    )

    first.configuration["history_days"] = 999

    second = build_model_metadata(
        None,
        "anomaly",
        "/api/v1"
    )

    assert second.configuration["history_days"] == 28


def test_no_inference_engine_access(client):

    registry = client.app.state.model_registry

    snapshot = deepcopy(registry.snapshot())

    with patch.object(
        registry,
        "get",
        side_effect=AssertionError("Unexpected engine access")
    ):

        for path in [
            "/health",
            "/ready",
            "/api/v1/models",
            "/api/v1/models/anomaly"
        ]:

            assert client.get(path).status_code == 200

    assert registry.snapshot() == snapshot


def test_runtime_consistency(client):

    readiness = client.get("/ready").json()

    inventory = client.get(
        "/api/v1/models"
    ).json()

    assert readiness["available_models"] == (
        inventory["available_models"]
    )

    for model in inventory["models"]:

        detail = client.get(
            f"/api/v1/models/{model['name']}"
        ).json()

        assert all(
            detail[key] == value
            for key, value in model.items()
        )


def test_openapi_contract(client):

    document = client.get(
        "/openapi.json"
    ).json()

    paths = document["paths"]

    assert len(paths) == 10

    assert "get" in paths["/health"]
    assert "get" in paths["/ready"]
    assert "get" in paths["/api/v1/models"]

    assert "get" in paths[
        "/api/v1/models/{model_name}"
    ]

    assert "503" in paths[
        "/ready"
    ]["get"]["responses"]

    assert "404" in paths[
        "/api/v1/models/{model_name}"
    ]["get"]["responses"]


def test_actual_model_registry():

    with TestClient(create_app()) as client:

        readiness = client.get("/ready")

        assert readiness.status_code == 200
        assert readiness.json()["available_models"] == 3

        for name in MODEL_NAMES:

            response = client.get(
                f"/api/v1/models/{name}"
            )

            assert response.status_code == 200

            payload = response.json()

            assert payload["available"] is True
            assert payload["runtime"]["load_attempts"] == 1
            assert payload["production_ready"] is False
