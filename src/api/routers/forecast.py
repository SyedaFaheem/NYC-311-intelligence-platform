"""Demand forecasting HTTP endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_model_registry
from src.api.schemas.forecast import (
    ForecastRequest,
    ForecastResponse,
)
from src.api.services.forecast_service import (
    predict_forecast,
)
from src.api.services.model_registry import (
    ModelRegistry,
    ModelUnavailableError,
)


router = APIRouter(
    prefix="/forecast",
    tags=["Forecasting"],
)


@router.post(
    "/predict",
    response_model=ForecastResponse,
    summary="Predict next-day NYC 311 demand",
    description=(
        "Generate a one-day-ahead demand forecast using "
        "at least 28 consecutive historical daily observations. "
        "The model is experimental and is not production ready."
    ),
    responses={
        503: {
            "description": "Forecasting model unavailable."
        },
        500: {
            "description": "Forecasting inference failed."
        },
    },
)
def forecast_predict(
    request: ForecastRequest,
    registry: ModelRegistry = Depends(get_model_registry),
) -> ForecastResponse:
    """Generate a next-day demand forecast."""

    try:
        engine = registry.get("forecasting")

    except ModelUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="Forecasting model is unavailable.",
        ) from None

    try:
        return predict_forecast(request, engine)

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Forecasting input could not be processed.",
        ) from None

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Forecasting inference failed.",
        ) from None
