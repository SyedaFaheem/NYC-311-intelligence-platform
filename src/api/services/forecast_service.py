"""Demand forecasting API service."""

import math
from datetime import date, timedelta
from threading import RLock

import pandas as pd

from src.api.schemas.forecast import (
    ForecastRequest,
    ForecastResponse,
)
from src.models.forecast_inference import ForecastInference


FORECAST_WARNING = (
    "Experimental one-day-ahead demand forecast. "
    "Not a guaranteed future request count."
)

_FORECAST_INFERENCE_LOCK = RLock()


def validate_forecast_history(
    request: ForecastRequest,
) -> None:
    """Validate chronological history and forecast date."""

    payload = request.model_dump(mode="json")

    historical_dates = [
        date.fromisoformat(record["request_date"])
        for record in payload["historical_daily_counts"]
    ]

    if len(historical_dates) < 28:
        raise ValueError(
            "At least 28 historical observations are required."
        )

    if len(set(historical_dates)) != len(historical_dates):
        raise ValueError(
            "Duplicate historical dates are not allowed."
        )

    if historical_dates != sorted(historical_dates):
        raise ValueError(
            "Historical dates must be in ascending order."
        )

    for previous_date, current_date in zip(
        historical_dates,
        historical_dates[1:]
    ):
        if current_date - previous_date != timedelta(days=1):
            raise ValueError(
                "Historical dates must be consecutive."
            )

    requested_forecast_date = date.fromisoformat(
        payload["forecast_date"]
    )

    if (
        requested_forecast_date - historical_dates[-1]
        != timedelta(days=1)
    ):
        raise ValueError(
            "Forecast date must immediately follow "
            "the final historical date."
        )


def predict_forecast(
    request: ForecastRequest,
    engine: ForecastInference,
) -> ForecastResponse:
    """Generate a validated one-day-ahead demand forecast."""

    # Validate client input before performing inference.
    validate_forecast_history(request)

    payload = request.model_dump(mode="json")

    history = pd.DataFrame(
        payload["historical_daily_counts"]
    )

    with _FORECAST_INFERENCE_LOCK:
        result = engine.predict_next_day(history)

    # Validate internal model output after inference.
    if result["forecast_date"] != payload["forecast_date"]:
        raise RuntimeError(
            "Forecast date consistency check failed."
        )

    if result["forecast_horizon_days"] != 1:
        raise RuntimeError(
            "Unexpected forecast horizon."
        )

    prediction = float(result["predicted_demand"])

    if not math.isfinite(prediction) or prediction < 0:
        raise RuntimeError(
            "Invalid forecasting output."
        )

    return ForecastResponse(
        artifact_version=result["model_version"],
        production_ready=False,
        warning=FORECAST_WARNING,
        forecast_date=result["forecast_date"],
        predicted_daily_requests=prediction,
        forecast_horizon=result["forecast_horizon_days"],
    )
