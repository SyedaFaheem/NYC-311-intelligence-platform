"""Shared FastAPI dependencies for model access."""

from fastapi import Depends, Request

from src.api.services.model_registry import (
    ModelRegistry,
    ModelUnavailableError
)


def get_model_registry(request: Request) -> ModelRegistry:
    """Retrieve the registry belonging to this application."""

    registry = getattr(
        request.app.state,
        "model_registry",
        None
    )

    if not isinstance(registry, ModelRegistry):
        raise ModelUnavailableError(
            "Model registry is unavailable."
        )

    return registry


def get_forecast_engine(
    registry: ModelRegistry = Depends(get_model_registry)
):
    return registry.get("forecasting")


def get_resolution_engine(
    registry: ModelRegistry = Depends(get_model_registry)
):
    return registry.get("resolution")


def get_anomaly_engine(
    registry: ModelRegistry = Depends(get_model_registry)
):
    return registry.get("anomaly")
