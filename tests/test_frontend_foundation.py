"""Automated tests for the Streamlit frontend foundation."""

import ast

import pytest

from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from src.frontend.config import (
    FrontendSettings,
    get_frontend_settings,
)


def test_default_configuration():
    settings = FrontendSettings()

    assert settings.application_pages == 6
    assert settings.supported_api_operations == 10
    assert settings.api_base_url == "http://127.0.0.1:8000"
    assert settings.api_prefix == "/api/v1"
    assert settings.api_timeout_seconds == 30
    assert settings.api_connect_timeout_seconds == 5
    assert settings.maximum_batch_size == 100
    assert settings.maximum_request_body_bytes == 1048576
    assert settings.forecast_horizon_days == 1
    assert settings.forecast_minimum_history_days == 28
    assert settings.anomaly_history_days == 28
    assert settings.anomaly_threshold == 0.5355093104846681
    assert settings.resolution_default_estimator == "complaint_median"
    assert len(settings.resolution_supported_estimators) == 5
    assert settings.historical_data_year == 2025
    assert settings.historical_total_requests == 3655041
    assert settings.historical_report_cache_ttl_seconds == 300


def test_configuration_is_immutable():
    settings = FrontendSettings()

    with pytest.raises(ValidationError):
        settings.maximum_batch_size = 50


def test_configuration_instance_reuse():
    assert get_frontend_settings() is get_frontend_settings()


def test_configuration_roundtrip():
    settings = FrontendSettings()

    restored = FrontendSettings.model_validate(
        settings.model_dump()
    )

    assert restored == settings


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8000/",
        "http://127.0.0.1:9000",
        "http://127.0.0.1:1024",
        "http://127.0.0.1:65535",
    ],
)
def test_approved_local_api_destinations(url):
    settings = FrontendSettings(api_base_url=url)

    assert settings.api_base_url == url.rstrip("/")


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000",
        "http://0.0.0.0:8000",
        "https://127.0.0.1:8000",
        "http://example.com:8000",
        "http://127.0.0.1.example.com:8000",
        "http://127.0.0.1:8000/path",
        "http://127.0.0.1:8000?query=1",
        "http://127.0.0.1:8000#fragment",
        "http://user@127.0.0.1:8000",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:80",
        "http://127.0.0.1",
        "file:///example",
        "",
        "http://127.0.0.1:8000\n",
    ],
)
def test_unapproved_api_destinations_rejected(url):
    with pytest.raises(ValidationError):
        FrontendSettings(api_base_url=url)


@pytest.mark.parametrize(
    "field",
    [
        "public_deployment_enabled",
        "production_ready",
        "direct_model_loading_allowed",
        "model_refitting_allowed",
        "backend_contract_changes_allowed",
        "prediction_result_caching_allowed",
        "user_data_persistence_allowed",
    ],
)
def test_disabled_capabilities_cannot_be_enabled(field):
    with pytest.raises(ValidationError):
        FrontendSettings(**{field: True})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("forecast_horizon_days", 7),
        ("forecast_minimum_history_days", 14),
        ("anomaly_history_days", 27),
        ("anomaly_threshold", 0.9),
        ("maximum_batch_size", 101),
        ("maximum_batch_size", 0),
        ("maximum_batch_size", "100"),
        ("maximum_batch_size", True),
        ("maximum_request_body_bytes", 1048577),
        ("maximum_request_body_bytes", 0),
        ("maximum_upload_bytes", 1048577),
        ("api_timeout_seconds", 0),
        ("api_timeout_seconds", float("inf")),
        ("api_timeout_seconds", float("nan")),
        ("api_connect_timeout_seconds", 31),
        ("frontend_host", "0.0.0.0"),
        ("frontend_port", 65536),
        ("frontend_port", 0),
        ("environment", "production"),
        ("api_prefix", "/api/v2"),
        ("resolution_default_estimator", "xgboost"),
        ("resolution_supported_estimators", ("xgboost",)),
        ("historical_report_cache_ttl_seconds", 0),
        ("unexpected_setting", "unexpected"),
    ],
)
def test_invalid_configuration_rejected(field, value):
    with pytest.raises(ValidationError):
        FrontendSettings(**{field: value})


def test_inconsistent_timeouts_rejected():
    with pytest.raises(ValidationError):
        FrontendSettings(
            api_timeout_seconds=5.0,
            api_connect_timeout_seconds=10.0,
        )


def test_project_resource_locations():
    settings = FrontendSettings()

    assert settings.reports_dir.is_dir()
    assert settings.payloads_dir.is_dir()
    assert (settings.project_root / "requirements.txt").is_file()


def test_documentation_url():
    settings = FrontendSettings()

    assert settings.api_documentation_url == (
        "http://127.0.0.1:8000/docs"
    )


def test_reduced_batch_limit_allowed():
    settings = FrontendSettings(maximum_batch_size=50)

    assert settings.maximum_batch_size == 50


@pytest.mark.parametrize(
    "filename",
    ["__init__.py", "config.py", "app.py"],
)
def test_no_direct_inference_imports(filename):
    settings = FrontendSettings()

    path = settings.project_root / "src" / "frontend" / filename

    tree = ast.parse(path.read_text(encoding="utf-8"))

    imported_modules = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(
                alias.name for alias in node.names
            )

        elif isinstance(node, ast.ImportFrom):
            imported_modules.append(node.module or "")

    forbidden = (
        "src.models",
        "src.api",
        "joblib",
        "pickle",
        "xgboost",
        "sklearn",
    )

    assert not any(
        module == prefix or module.startswith(prefix + ".")
        for module in imported_modules
        for prefix in forbidden
    )


@pytest.fixture(scope="module")
def rendered_application():
    settings = FrontendSettings()

    application = AppTest.from_file(
        str(
            settings.project_root
            / "src"
            / "frontend"
            / "app.py"
        ),
        default_timeout=30,
    )

    application.run()

    return application


def test_application_renders(rendered_application):
    assert len(rendered_application.exception) == 0
    assert len(rendered_application.error) == 0


def test_application_title(rendered_application):
    assert any(
        "NYC 311 Intelligence Platform" in element.value
        for element in rendered_application.sidebar.markdown
    )


def test_application_research_warning(rendered_application):
    assert any(
        "Historical dataset | Not live data" in element.value
        for element in rendered_application.caption
    )

    assert any(
        "Research use only" in element.value
        and "Production ready: No" in element.value
        for element in rendered_application.caption
    )


def test_application_configuration_metrics(rendered_application):
    from src.frontend.config import get_frontend_settings

    settings = get_frontend_settings()

    assert settings.application_pages == 6
    assert settings.supported_api_operations == 10

    metrics = {
        element.label: element.value
        for element in rendered_application.metric
    }

    assert metrics["Total requests"] == "3,655,041"


def test_application_sidebar(rendered_application):
    captions = [
        element.value
        for element in rendered_application.sidebar.caption
    ]

    assert "Production ready: No" in captions
    assert "Public deployment: Disabled" in captions

    assert any(
        "Historical data: 2025" in value
        for value in captions
    )


def test_application_does_not_claim_backend_readiness(
    rendered_application,
):
    captions = [
        element.value
        for element in rendered_application.sidebar.caption
    ]

    assert any(
        "Use System Status to check" in value
        for value in captions
    )

    assert "Production ready: No" in captions
