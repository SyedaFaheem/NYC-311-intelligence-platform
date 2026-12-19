"""Application liveness and model readiness endpoints."""

from fastapi import APIRouter, Request, Response

from src.api.schemas.system import (
    HealthResponse,
    ReadinessResponse
)

from src.api.services.metadata_service import (
    build_readiness
)

from src.api.services.model_registry import ModelRegistry


router = APIRouter(
    tags=["System"]
)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application liveness",
    description=(
        "Check whether the API is responding. "
        "Model availability is not required."
    )
)
def health(request: Request) -> HealthResponse:

    return HealthResponse(
        api_version=request.app.state.settings.api_version,
        lifecycle_status=request.app.state.lifecycle_status
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Model service readiness",
    description=(
        "Return HTTP 200 when all models are available "
        "and HTTP 503 otherwise. Operational readiness "
        "does not establish production suitability."
    ),
    responses={
        503: {
            "model": ReadinessResponse,
            "description": "Model services are not fully ready."
        }
    }
)
def readiness(
    request: Request,
    response: Response
) -> ReadinessResponse:

    registry = getattr(
        request.app.state,
        "model_registry",
        None
    )

    if not isinstance(registry, ModelRegistry):
        registry = None

    result = build_readiness(registry)

    if not result.ready:
        response.status_code = 503

    return result
