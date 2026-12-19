"""Public model inventory and metadata response contracts."""

from typing import Literal

from pydantic import Field

from src.api.schemas.common import (
    APIResponse,
    NonemptyText
)

from src.api.schemas.system import (
    ModelName,
    ModelRuntimeStatus
)


class ModelSummary(APIResponse):
    """Public identity and runtime availability of a model."""

    name: ModelName
    display_name: NonemptyText
    artifact_version: NonemptyText
    model_type: NonemptyText
    available: bool
    status: NonemptyText
    endpoints: list[str]
    production_ready: Literal[False] = False


class ModelInventoryResponse(APIResponse):
    """Inventory of all supported model services."""

    total_models: Literal[3] = 3
    available_models: int = Field(ge=0, le=3)
    models: list[ModelSummary]
    production_ready: Literal[False] = False


class ModelMetadataResponse(ModelSummary):
    """Explicitly selected public model documentation."""

    purpose: NonemptyText
    training_data_period: NonemptyText
    required_inputs: list[str]
    supported_capabilities: list[str]
    configuration: dict[str, str | int | float | bool]
    evaluation_metrics: dict[str, float]
    limitations: list[str]
    warning: NonemptyText
    runtime: ModelRuntimeStatus
