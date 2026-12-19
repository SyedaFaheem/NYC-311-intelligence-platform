"""HTTP endpoints for anomaly detection."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.dependencies import get_model_registry

from src.api.schemas.anomaly import (
    AnomalyRequest,
    AnomalyResponse,
    AnomalyBatchRequest,
    AnomalyBatchResponse,
)

from src.api.services.model_registry import (
    ModelRegistry,
    ModelUnavailableError,
)

from src.api.services.anomaly_service import (
    predict_anomaly,
    predict_anomaly_batch,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/anomaly",
    tags=["Anomaly Detection"]
)


@router.post(
    "/predict",
    response_model=AnomalyResponse,
    summary="Detect an unusual daily complaint volume",
    description=(
        "Evaluate one daily observation using exactly "
        "28 preceding days and the frozen research detector."
    ),
    responses={
        503: {"description": "Anomaly model unavailable"},
        500: {"description": "Anomaly inference failure"},
    }
)
def anomaly_predict(
    request: AnomalyRequest,
    registry: ModelRegistry = Depends(get_model_registry)
) -> AnomalyResponse:

    try:
        engine = registry.get("anomaly")

    except ModelUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="Anomaly model is unavailable."
        ) from None

    try:
        return predict_anomaly(request, engine)

    except (ValueError, TypeError):
        raise HTTPException(
            status_code=422,
            detail="Anomaly input could not be processed."
        ) from None

    except Exception:
        logger.error("Anomaly inference failed.")

        raise HTTPException(
            status_code=500,
            detail="Anomaly inference failed."
        ) from None


@router.post(
    "/predict/batch",
    response_model=AnomalyBatchResponse,
    summary="Detect anomalies for multiple daily observations",
    description=(
        "Evaluate an ordered batch of independent daily observations. "
        "Each observation requires its own 28-day historical context."
    ),
    responses={
        503: {"description": "Anomaly model unavailable"},
        500: {"description": "Anomaly batch inference failure"},
    }
)
def anomaly_predict_batch(
    request: AnomalyBatchRequest,
    http_request: Request,
    registry: ModelRegistry = Depends(get_model_registry)
) -> AnomalyBatchResponse:

    maximum = http_request.app.state.settings.max_batch_size

    if len(request.records) > maximum:
        raise HTTPException(
            status_code=422,
            detail="Anomaly batch exceeds the configured maximum."
        )

    try:
        engine = registry.get("anomaly")

    except ModelUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="Anomaly model is unavailable."
        ) from None

    try:
        return predict_anomaly_batch(request, engine)

    except (ValueError, TypeError):
        raise HTTPException(
            status_code=422,
            detail="Anomaly batch input could not be processed."
        ) from None

    except Exception:
        logger.error("Anomaly batch inference failed.")

        raise HTTPException(
            status_code=500,
            detail="Anomaly batch inference failed."
        ) from None
