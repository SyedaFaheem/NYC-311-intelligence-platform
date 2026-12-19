"""Automated tests for the FastAPI application foundation."""

import pytest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.config import APISettings, get_settings
from src.api.main import create_app, ApplicationOverview


@pytest.fixture
def application():
    return create_app(APISettings(environment="testing"))


@pytest.fixture
def client(application):
    with TestClient(application) as test_client:
        yield test_client


def test_default_settings():
    settings = get_settings()

    assert settings.api_version == "1.0.0"
    assert settings.api_prefix == "/api/v1"
    assert settings.max_batch_size == 100
    assert settings.max_request_body_bytes == 1048576
    assert settings.forecast_horizon_days == 1
    assert settings.anomaly_history_days == 28
    assert settings.resolution_default_estimator == "complaint_median"


def test_settings_cache():
    assert get_settings() is get_settings()


def test_settings_immutable():
    settings = APISettings()

    with pytest.raises(ValidationError):
        settings.max_batch_size = 50


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_batch_size": 0},
        {"max_batch_size": 101},
        {"max_batch_size": "100"},
        {"max_request_body_bytes": 0},
        {"max_request_body_bytes": 1048577},
        {"unknown_setting": True},
        {"api_prefix": "/api/v2"},
        {"forecast_horizon_days": 7},
        {"anomaly_history_days": 14},
        {"resolution_default_estimator": "xgboost"},
        {"model_refitting_allowed": True},
        {"production_ready": True},
        {"public_deployment_enabled": True},
        {"authentication_required_for_public_deployment": False},
        {"environment": "production"}
    ]
)
def test_invalid_settings(overrides):
    with pytest.raises(ValidationError):
        APISettings(**overrides)


def test_factory_returns_independent_instances():
    first = create_app()
    second = create_app()

    assert first is not second
    assert first.state is not second.state


def test_factory_custom_settings():
    settings = APISettings(environment="testing")
    application = create_app(settings)

    assert application.state.settings is settings


def test_application_lifespan(application):
    assert application.state.lifecycle_status == "created"

    with TestClient(application):
        assert application.state.lifecycle_status == "running"
        assert application.state.models_initialized is True

    assert application.state.lifecycle_status == "stopped"
    assert application.state.models_initialized is False


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_root_response_schema(client):
    payload = client.get("/").json()

    result = ApplicationOverview.model_validate(payload)

    assert result.api_version == "1.0.0"


def test_root_environment(client):
    assert client.get("/").json()["environment"] == "testing"


def test_root_research_boundaries(client):
    payload = client.get("/").json()

    assert payload["production_ready"] is False
    assert payload["models_initialized"] is True
    assert payload["public_deployment_enabled"] is False


def test_root_does_not_expose_project_root(client):
    payload = client.get("/").json()

    assert "project_root" not in payload
    assert "models_dir" not in payload


@pytest.mark.parametrize(
    "endpoint",
    ["/docs", "/redoc", "/openapi.json"]
)
def test_documentation_endpoints(client, endpoint):
    assert client.get(endpoint).status_code == 200


def test_openapi_metadata(client):
    specification = client.get("/openapi.json").json()

    assert specification["info"]["title"] == "NYC 311 Intelligence API"
    assert specification["info"]["version"] == "1.0.0"


def test_openapi_root_contract(client):
    specification = client.get("/openapi.json").json()

    assert "get" in specification["paths"]["/"]
    assert "200" in specification["paths"]["/"]["get"]["responses"]

    assert (
        "ApplicationOverview"
        in specification["components"]["schemas"]
    )


def test_unknown_endpoint(client):
    assert client.get("/unknown-endpoint").status_code == 404


def test_unsupported_method(client):
    assert client.post("/").status_code == 405
