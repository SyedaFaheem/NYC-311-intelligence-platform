"""Shared API request and response schema foundations."""

from datetime import date
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    AfterValidator
)


def validate_calendar_date(value: str) -> str:
    parsed = date.fromisoformat(value)

    if parsed.isoformat() != value:
        raise ValueError("Use YYYY-MM-DD date format.")

    return value


CalendarDate = Annotated[
    str,
    StringConstraints(
        strict=True,
        pattern=r"^\d{4}-\d{2}-\d{2}$"
    ),
    AfterValidator(validate_calendar_date)
]

ComplaintCount = Annotated[
    StrictInt,
    Field(ge=0)
]

FiniteNumber = Annotated[
    float,
    Field(strict=True, allow_inf_nan=False)
]

NonnegativeNumber = Annotated[
    float,
    Field(strict=True, ge=0, allow_inf_nan=False)
]

NonemptyText = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1
    )
]


class APIRequest(BaseModel):
    """Base class for validated API requests."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )


class APIResponse(BaseModel):
    """Base class for validated API responses."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )


class DailyObservation(APIRequest):
    """One completed daily complaint-count observation."""

    request_date: CalendarDate
    total_requests: ComplaintCount


class ResearchModelResponse(APIResponse):
    """Shared research-model response metadata."""

    artifact_version: NonemptyText
    production_ready: Literal[False] = False
    warning: NonemptyText
