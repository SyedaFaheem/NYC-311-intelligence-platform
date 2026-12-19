"""Application lifecycle and model initialization."""

from contextlib import asynccontextmanager

from starlette.concurrency import run_in_threadpool

from src.api.services.model_registry import ModelRegistry


@asynccontextmanager
async def managed_model_lifespan(app):
    """Load inference engines and release them on shutdown."""

    registry_factory = getattr(
        app.state,
        "registry_factory",
        ModelRegistry
    )

    registry = registry_factory()

    app.state.model_registry = registry
    app.state.lifecycle_status = "starting"
    app.state.models_initialized = False

    try:
        await run_in_threadpool(registry.initialize)

        app.state.models_initialized = registry.ready
        app.state.lifecycle_status = "running"

        yield

    finally:
        registry.shutdown()

        app.state.models_initialized = False
        app.state.lifecycle_status = "stopped"
