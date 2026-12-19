"""Request and response contracts for daily demand forecasting."""

from typing import Annotated, Literal

from pydantic import Field

from src.api.schemas.common import (
    APIRequest,
    ResearchModelResponse,
    DailyObservation,
    CalendarDate,
    NonnegativeNumber
)


class ForecastRequest(APIRequest):
    """Historical observations for one-day-ahead forecasting."""

    forecast_date: CalendarDate

    historical_daily_counts: Annotated[
        list[DailyObservation],
        Field(
            min_length=28,
            description=(
                "Actual completed daily observations in "
                "chronological order. The inference engine "
                "validates the complete history requirement."
            )
        )
    ]


class ForecastResponse(ResearchModelResponse):
    """One-day-ahead citywide complaint demand prediction."""

    forecast_date: CalendarDate
    predicted_daily_requests: NonnegativeNumber
    forecast_horizon: Literal[1] = 1
