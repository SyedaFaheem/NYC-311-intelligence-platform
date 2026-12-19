"""Resolution prediction HTTP routes."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.dependencies import get_model_registry

from src.api.schemas.resolution import (
    ResolutionRequest,
    ResolutionResponse,
    ResolutionBatchRequest,
    ResolutionBatchResponse,
)

from src.api.services.model_registry import (
    ModelRegistry,
    ModelUnavailableError,
)

from src.api.services.resolution_service import (
    predict_resolution,
    predict_resolution_batch,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/resolution",
    tags=["Resolution"],
)

ERROR_RESPONSES = {
    422: {"description": "Invalid resolution request"},
    503: {"description": "Resolution model unavailable"},
    500: {"description": "Resolution inference failed"},
}


def get_available_resolution_engine(registry):
    """Retrieve the shared resolution inference engine."""

    try:
        return registry.get("resolution")

    except ModelUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="Resolution model is unavailable.",
        ) from None


@router.post(
    "/predict",
    response_model=ResolutionResponse,
    responses=ERROR_RESPONSES,
    summary="Predict complaint closure duration",
)
def resolution_predict(
    payload: ResolutionRequest,
    registry: ModelRegistry = Depends(get_model_registry),
):
    engine = get_available_resolution_engine(registry)

    try:
        return predict_resolution(payload, engine)

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid resolution inference input.",
        ) from None

    except Exception:
        logger.error("Resolution inference failed.")

        raise HTTPException(
            status_code=500,
            detail="Resolution inference failed.",
        ) from None


@router.post(
    "/predict/batch",
    response_model=ResolutionBatchResponse,
    responses=ERROR_RESPONSES,
    summary="Predict closure durations for a batch",
)
def resolution_predict_batch(
    payload: ResolutionBatchRequest,
    request: Request,
    registry: ModelRegistry = Depends(get_model_registry),
):
    maximum_batch_size = (
        request.app.state.settings.max_batch_size
    )

    if len(payload.records) > maximum_batch_size:
        raise HTTPException(
            status_code=422,
            detail="Resolution batch size limit exceeded.",
        )

    engine = get_available_resolution_engine(registry)

    try:
        return predict_resolution_batch(payload, engine)

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid resolution batch input.",
        ) from None

    except Exception:
        logger.error("Resolution batch inference failed.")

        raise HTTPException(
            status_code=500,
            detail="Resolution batch inference failed.",
        ) from None
