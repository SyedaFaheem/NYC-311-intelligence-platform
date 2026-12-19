"""Application health and readiness response contracts."""

from typing import Literal

from pydantic import Field

from src.api.schemas.common import (
    APIResponse,
    NonnegativeNumber,
    NonemptyText
)


ModelName = Literal[
    "forecasting",
    "resolution",
    "anomaly"
]


class ModelRuntimeStatus(APIResponse):
    """Sanitized runtime state of one registered model."""

    name: ModelName
    status: NonemptyText
    available: bool
    load_seconds: NonnegativeNumber | None = None
    load_attempts: int = Field(ge=0)
    error_code: NonemptyText | None = None
    production_ready: Literal[False] = False


class HealthResponse(APIResponse):
    """Application liveness, independent of model availability."""

    status: Literal["alive"] = "alive"
    alive: Literal[True] = True
    api_version: NonemptyText
    lifecycle_status: NonemptyText
    production_ready: Literal[False] = False


class ReadinessResponse(APIResponse):
    """Operational readiness of registered model services."""

    status: Literal["ready", "not_ready"]
    ready: bool
    registry_status: NonemptyText
    initialized: bool
    available_models: int = Field(ge=0, le=3)
    total_models: Literal[3] = 3
    models: list[ModelRuntimeStatus]
    production_ready: Literal[False] = False
