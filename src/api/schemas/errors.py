from typing import Literal

from pydantic import Field

from src.api.schemas.common import APIResponse


ErrorCode = Literal[
    "BAD_REQUEST",
    "NOT_FOUND",
    "METHOD_NOT_ALLOWED",
    "PAYLOAD_TOO_LARGE",
    "VALIDATION_ERROR",
    "INTERNAL_SERVER_ERROR",
    "MODEL_UNAVAILABLE",
    "HTTP_ERROR",
]


class ErrorDetail(APIResponse):
    """Sanitized information about an invalid field."""

    field: str
    message: str


class ErrorInformation(APIResponse):
    """Standard API error information."""

    code: ErrorCode
    message: str
    details: list[ErrorDetail] = Field(
        default_factory=list
    )


class ErrorResponse(APIResponse):
    """Standard error response envelope."""

    error: ErrorInformation
    request_id: str = Field(
        pattern=r"^[a-f0-9]{32}$"
    )
