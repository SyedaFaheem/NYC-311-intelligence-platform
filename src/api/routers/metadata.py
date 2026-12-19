"""Public model inventory and metadata endpoints."""

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas.metadata import (
    ModelInventoryResponse,
    ModelMetadataResponse
)

from src.api.services.metadata_service import (
    build_model_inventory,
    build_model_metadata
)

from src.api.services.model_registry import (
    ModelRegistry,
    UnknownModelError
)


router = APIRouter(
    prefix="/models",
    tags=["Model Metadata"]
)


def _optional_registry(
    request: Request
) -> ModelRegistry | None:

    registry = getattr(
        request.app.state,
        "model_registry",
        None
    )

    return (
        registry
        if isinstance(registry, ModelRegistry)
        else None
    )


@router.get(
    "",
    response_model=ModelInventoryResponse,
    summary="List supported models",
    description=(
        "Return all supported model services and "
        "their current runtime availability."
    )
)
def model_inventory(
    request: Request
) -> ModelInventoryResponse:

    return build_model_inventory(
        _optional_registry(request),
        request.app.state.settings.api_prefix
    )


@router.get(
    "/{model_name}",
    response_model=ModelMetadataResponse,
    summary="Retrieve individual model metadata",
    description=(
        "Return public configuration, evaluation metrics, "
        "limitations and runtime availability."
    ),
    responses={
        404: {
            "description": "Unknown model name."
        }
    }
)
def model_metadata(
    model_name: str,
    request: Request
) -> ModelMetadataResponse:

    settings = request.app.state.settings

    try:
        return build_model_metadata(
            _optional_registry(request),
            model_name,
            settings.api_prefix,
            settings.max_batch_size
        )

    except UnknownModelError:
        raise HTTPException(
            status_code=404,
            detail="Unknown model name."
        ) from None
