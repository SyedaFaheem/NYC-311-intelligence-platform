"""Request and response contracts for closure-time prediction."""

from typing import Annotated, Literal

from pydantic import Field

from src.api.config import get_settings

from src.api.schemas.common import (
    APIRequest,
    APIResponse,
    ResearchModelResponse,
    NonemptyText,
    FiniteNumber,
    NonnegativeNumber
)


ResolutionEstimator = Literal[
    "complaint_median",
    "agency_median",
    "global_median",
    "global_mean",
    "xgboost"
]


class ResolutionRecord(APIRequest):
    """Raw complaint attributes available at request creation."""

    created_date: NonemptyText
    agency: NonemptyText
    complaint_type: NonemptyText

    descriptor: str | None = None
    location_type: str | None = None
    incident_zip: str | None = None
    borough: str | None = None
    city: str | None = None
    open_data_channel_type: str | None = None

    latitude: FiniteNumber | None = None
    longitude: FiniteNumber | None = None


class ResolutionRequest(ResolutionRecord):
    """Single closure-time prediction request."""

    estimator: ResolutionEstimator = "complaint_median"


class ResolutionBatchRequest(APIRequest):
    """Ordered collection of closure-time prediction records."""

    records: Annotated[
        list[ResolutionRecord],
        Field(
            min_length=1,
            max_length=get_settings().max_batch_size
        )
    ]

    estimator: ResolutionEstimator = "complaint_median"


class ResolutionResponse(ResearchModelResponse):
    """Estimated administrative closure duration."""

    predicted_resolution_hours: NonnegativeNumber
    predicted_resolution_days: NonnegativeNumber
    estimator: ResolutionEstimator
    fallback_used: bool


class ResolutionBatchResponse(APIResponse):
    """Ordered closure-time prediction results."""

    predictions: list[ResolutionResponse]
