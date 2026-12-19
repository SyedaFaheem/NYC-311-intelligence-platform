import logging
from uuid import uuid4

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from starlette.exceptions import HTTPException

from src.api.schemas.errors import (
    ErrorDetail,
    ErrorInformation,
    ErrorResponse,
)

from src.api.services.model_registry import (
    ModelUnavailableError,
    UnknownModelError,
)


logger = logging.getLogger("nyc311.api.errors")


ERROR_STATUS_MAP = {
    400: (
        "BAD_REQUEST",
        "The request could not be processed."
    ),
    404: (
        "NOT_FOUND",
        "The requested resource was not found."
    ),
    405: (
        "METHOD_NOT_ALLOWED",
        "The HTTP method is not supported."
    ),
    413: (
        "PAYLOAD_TOO_LARGE",
        "Request body exceeds the permitted size."
    ),
    422: (
        "VALIDATION_ERROR",
        "Request validation failed."
    ),
    500: (
        "INTERNAL_SERVER_ERROR",
        "An internal server error occurred."
    ),
    503: (
        "MODEL_UNAVAILABLE",
        "The required model is unavailable."
    ),
}


def get_request_id(request: Request) -> str:
    request_id = getattr(
        request.state,
        "request_id",
        None
    )

    if request_id is None:
        request_id = uuid4().hex
        request.state.request_id = request_id

    return request_id


def build_error_response(
    request: Request,
    status_code: int,
    details=None,
    headers=None,
):
    code, message = ERROR_STATUS_MAP.get(
        status_code,
        (
            "HTTP_ERROR",
            "The request could not be completed."
        )
    )

    request_id = get_request_id(request)

    payload = ErrorResponse(
        error=ErrorInformation(
            code=code,
            message=message,
            details=details or [],
        ),
        request_id=request_id,
    )

    response_headers = {
        key: value
        for key, value in (headers or {}).items()
        if key.lower() in {
            "allow",
            "retry-after",
            "www-authenticate",
        }
    }

    response_headers["X-Request-ID"] = request_id

    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=response_headers,
    )


def sanitize_validation_details(exc):
    details = []

    for item in exc.errors()[:50]:

        location = item.get("loc", ())
        error_type = item.get("type", "")

        if error_type == "extra_forbidden":
            field = "body"
        else:
            field = ".".join(
                str(part)
                for part in location
                if isinstance(part, (str, int))
            )[:200] or "request"

        messages = {
            "missing": "Required field is missing.",
            "extra_forbidden": "Unexpected field.",
            "int_type": "An integer is required.",
            "float_type": "A number is required.",
            "string_type": "A string is required.",
            "literal_error": "Unsupported value.",
            "json_invalid": "Malformed JSON.",
            "finite_number": "A finite number is required.",
        }

        details.append(
            ErrorDetail(
                field=field,
                message=messages.get(
                    error_type,
                    "Invalid field value."
                ),
            )
        )

    return details


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    return build_error_response(
        request,
        422,
        details=sanitize_validation_details(exc),
    )


async def http_exception_handler(
    request: Request,
    exc: HTTPException,
):
    return build_error_response(
        request,
        exc.status_code,
        headers=exc.headers,
    )


async def model_unavailable_handler(
    request: Request,
    exc: ModelUnavailableError,
):
    return build_error_response(request, 503)


async def unknown_model_handler(
    request: Request,
    exc: UnknownModelError,
):
    return build_error_response(request, 404)


async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    logger.error(
        "unexpected_application_error",
        extra={
            "request_id": get_request_id(request),
            "status_code": 500,
        },
    )

    return build_error_response(request, 500)


def register_exception_handlers(application):
    application.add_exception_handler(
        RequestValidationError,
        validation_exception_handler
    )

    application.add_exception_handler(
        HTTPException,
        http_exception_handler
    )

    application.add_exception_handler(
        ModelUnavailableError,
        model_unavailable_handler
    )

    application.add_exception_handler(
        UnknownModelError,
        unknown_model_handler
    )

    application.add_exception_handler(
        Exception,
        unexpected_exception_handler
    )
