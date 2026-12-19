"""Request and response contracts for daily anomaly detection."""

from typing import Annotated, Literal

from pydantic import Field

from src.api.config import get_settings

from src.api.schemas.common import (
    APIRequest,
    APIResponse,
    ResearchModelResponse,
    DailyObservation,
    CalendarDate,
    ComplaintCount,
    FiniteNumber,
    NonnegativeNumber
)


Severity = Literal["normal", "low", "medium", "high"]

SeverityRank = Literal[0, 1, 2, 3]


class AnomalyRequest(DailyObservation):
    """Completed daily observation with preceding history."""

    history: Annotated[
        list[DailyObservation],
        Field(min_length=28, max_length=28)
    ]


class AnomalyBatchRequest(APIRequest):
    """Independent completed-day anomaly observations."""

    records: Annotated[
        list[AnomalyRequest],
        Field(
            min_length=1,
            max_length=get_settings().max_batch_size
        )
    ]


class AnomalyResponse(ResearchModelResponse):
    """Frozen detector output and statistical benchmark."""

    request_date: CalendarDate
    total_requests: ComplaintCount
    history_days: Literal[28]

    rolling_mean_7: NonnegativeNumber
    rolling_mean_14: NonnegativeNumber
    rolling_mean_28: NonnegativeNumber
    rolling_std_28: NonnegativeNumber
    deviation_28: FiniteNumber

    direction: Literal[
        "above_reference",
        "below_reference",
        "at_reference"
    ]

    benchmark_score: NonnegativeNumber
    anomaly_score: FiniteNumber
    threshold: FiniteNumber
    threshold_margin: FiniteNumber

    is_anomaly: bool
    severity: Severity
    severity_rank: SeverityRank

    benchmark_detector: Literal["rolling_deviation_14"]
    benchmark_threshold: NonnegativeNumber
    benchmark_is_anomaly: bool

    detector: Literal["isolation_forest"]
    severity_provisional: Literal[True] = True


class AnomalyBatchResponse(APIResponse):
    """Ordered anomaly detection results."""

    predictions: list[AnomalyResponse]
