import json

import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app

from src.api.services.model_registry import (
    MODEL_NAMES,
    ModelRegistry,
    ModelUnavailableError,
    UnknownModelError
)

from src.api.dependencies import (
    get_forecast_engine,
    get_resolution_engine,
    get_anomaly_engine
)


def successful_loader():
    return object()


def failing_loader():
    raise RuntimeError(
        "Private synthetic failure details"
    )


def make_loaders(failed=()):
    return {
        name: (
            failing_loader
            if name in failed
            else successful_loader
        )
        for name in MODEL_NAMES
    }


def make_registry(failed=()):
    return ModelRegistry(
        loaders=make_loaders(failed)
    )


def make_application(failed=()):
    app = create_app()

    app.state.registry_factory = (
        lambda: make_registry(failed)
    )

    return app


def test_initial_registry_state():
    registry = make_registry()

    assert registry.initialized is False
    assert registry.ready is False
    assert registry.available_count == 0
    assert registry.status == "not_initialized"


def test_all_models_initialize():
    registry = make_registry()

    snapshot = registry.initialize()

    assert snapshot["initialized"] is True
    assert snapshot["ready"] is True
    assert snapshot["available_models"] == 3
    assert snapshot["status"] == "ready"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_access_before_startup(name):
    registry = make_registry()

    with pytest.raises(ModelUnavailableError):
        registry.get(name)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_instance_reused(name):
    registry = make_registry()
    registry.initialize()

    assert registry.get(name) is registry.get(name)


def test_initialization_is_idempotent():
    registry = make_registry()

    first = registry.initialize()
    second = registry.initialize()

    assert first == second

    assert all(
        model["load_attempts"] == 1
        for model in second["models"]
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_single_model_failure(name):
    registry = make_registry((name,))
    registry.initialize()

    assert registry.status == "degraded"
    assert registry.ready is False
    assert registry.available_count == 2

    with pytest.raises(ModelUnavailableError):
        registry.get(name)

    for other in MODEL_NAMES:
        if other != name:
            assert registry.get(other) is not None


def test_all_models_fail():
    registry = make_registry(MODEL_NAMES)
    registry.initialize()

    assert registry.status == "unavailable"
    assert registry.available_count == 0
    assert registry.ready is False


def test_two_models_fail():
    registry = make_registry(
        ("forecasting", "resolution")
    )

    registry.initialize()

    assert registry.status == "degraded"
    assert registry.available_count == 1


def test_unknown_model():
    registry = make_registry()

    with pytest.raises(UnknownModelError):
        registry.get("unknown")


def test_unknown_model_status():
    registry = make_registry()

    with pytest.raises(UnknownModelError):
        registry.model_status("unknown")


def test_missing_loader_rejected():
    with pytest.raises(ValueError):
        ModelRegistry(
            loaders={"forecasting": object}
        )


def test_invalid_loader_rejected():
    loaders = make_loaders()
    loaders["forecasting"] = None

    with pytest.raises(TypeError):
        ModelRegistry(loaders=loaders)


def test_none_engine_rejected():
    loaders = make_loaders()
    loaders["forecasting"] = lambda: None

    registry = ModelRegistry(loaders=loaders)
    registry.initialize()

    assert registry.status == "degraded"


def test_failure_information_sanitized():
    registry = make_registry(("forecasting",))
    registry.initialize()

    snapshot = registry.snapshot()

    assert (
        "Private synthetic failure details"
        not in json.dumps(snapshot)
    )

    assert (
        registry.model_status("forecasting")[
            "error_code"
        ] == "MODEL_LOAD_FAILED"
    )


def test_snapshot_json_serializable():
    registry = make_registry()
    registry.initialize()

    snapshot = registry.snapshot()

    assert json.loads(
        json.dumps(snapshot, allow_nan=False)
    ) == snapshot


def test_production_readiness_remains_false():
    registry = make_registry()
    registry.initialize()

    snapshot = registry.snapshot()

    assert snapshot["ready"] is True
    assert snapshot["production_ready"] is False

    assert all(
        model["production_ready"] is False
        for model in snapshot["models"]
    )


def test_shutdown():
    registry = make_registry()
    registry.initialize()
    registry.shutdown()

    assert registry.status == "stopped"
    assert registry.available_count == 0
    assert registry.ready is False
    assert registry.initialized is False


def test_shutdown_is_idempotent():
    registry = make_registry()
    registry.initialize()

    registry.shutdown()
    registry.shutdown()

    assert registry.status == "stopped"


def test_stopped_registry_cannot_restart():
    registry = make_registry()
    registry.initialize()
    registry.shutdown()

    with pytest.raises(RuntimeError):
        registry.initialize()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_access_after_shutdown(name):
    registry = make_registry()
    registry.initialize()
    registry.shutdown()

    with pytest.raises(ModelUnavailableError):
        registry.get(name)


@pytest.mark.parametrize(
    "dependency,name",
    [
        (get_forecast_engine, "forecasting"),
        (get_resolution_engine, "resolution"),
        (get_anomaly_engine, "anomaly")
    ]
)
def test_shared_engine_dependency(dependency, name):
    registry = make_registry()
    registry.initialize()

    assert dependency(registry) is registry.get(name)


def test_application_lifecycle():
    app = make_application()

    with TestClient(app) as client:

        registry = app.state.model_registry

        assert registry.ready
        assert app.state.models_initialized is True
        assert client.get("/").status_code == 200

    assert registry.status == "stopped"
    assert app.state.models_initialized is False


def test_degraded_application():
    app = make_application(("anomaly",))

    with TestClient(app) as client:

        assert client.get("/").status_code == 200

        assert (
            app.state.model_registry.status
            == "degraded"
        )

        assert app.state.models_initialized is False


def test_unavailable_application():
    app = make_application(MODEL_NAMES)

    with TestClient(app) as client:

        assert client.get("/").status_code == 200

        assert (
            app.state.model_registry.status
            == "unavailable"
        )


def test_application_registry_isolation():
    first = make_application()
    second = make_application()

    with TestClient(first):

        with TestClient(second):

            assert (
                first.state.model_registry
                is not second.state.model_registry
            )

        assert first.state.model_registry.ready


def test_registry_created_per_lifespan():
    app = make_application()

    with TestClient(app):
        first = app.state.model_registry

    with TestClient(app):
        second = app.state.model_registry

    assert first is not second


def test_root_research_boundaries():
    app = make_application()

    with TestClient(app) as client:

        response = client.get("/").json()

        assert response["production_ready"] is False
        assert response["public_deployment_enabled"] is False
        assert response["models_initialized"] is True
