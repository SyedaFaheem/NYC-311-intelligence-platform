"""Sanitized frontend status and error feedback."""

import re

import streamlit as st


ERROR_FEEDBACK = {
    "BAD_REQUEST": (
        "Review the submitted request."
    ),
    "NOT_FOUND": (
        "The selected resource was not found."
    ),
    "METHOD_NOT_ALLOWED": (
        "The requested operation is not supported."
    ),
    "PAYLOAD_TOO_LARGE": (
        "Reduce the submitted data size."
    ),
    "VALIDATION_ERROR": (
        "Correct the submitted input fields."
    ),
    "REQUEST_VALIDATION_ERROR": (
        "Correct the local input values."
    ),
    "INTERNAL_SERVER_ERROR": (
        "The backend could not process the request."
    ),
    "MODEL_UNAVAILABLE": (
        "The selected model is currently unavailable."
    ),
    "CONNECTION_ERROR": (
        "Verify that the local API service is running."
    ),
    "TIMEOUT": (
        "The request timed out. Retry manually."
    ),
    "RESPONSE_CONTRACT_ERROR": (
        "The backend returned an invalid response. "
        "The result has been suppressed."
    ),
    "CLIENT_CLOSED": (
        "The API connection is closed. Create a new client."
    ),
    "HTTP_ERROR": (
        "The API request could not be completed."
    )
}

GENERIC_ERROR_MESSAGE = (
    "The request could not be completed. "
    "Review the application status and try again."
)


def get_error_feedback(
    code,
    request_id=None
) -> dict:
    known_code = (
        code
        if isinstance(code, str) and code in ERROR_FEEDBACK
        else "UNKNOWN_ERROR"
    )

    safe_request_id = None

    if (
        isinstance(request_id, str)
        and re.fullmatch(r"[0-9a-f]{32}", request_id)
    ):
        safe_request_id = request_id

    return {
        "code": known_code,
        "message": ERROR_FEEDBACK.get(
            known_code,
            GENERIC_ERROR_MESSAGE
        ),
        "request_id": safe_request_id
    }


def render_api_error(error) -> None:
    feedback = get_error_feedback(
        getattr(error, "code", None),
        getattr(error, "request_id", None)
    )

    st.error(feedback["message"])

    if feedback["request_id"]:
        st.caption(
            f"Request ID: {feedback['request_id']}"
        )


def render_feedback(
    message: str,
    level: str = "info"
) -> None:
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Feedback message is required.")

    renderers = {
        "success": st.success,
        "info": st.info,
        "warning": st.warning,
        "error": st.error
    }

    if level not in renderers:
        raise ValueError("Unsupported feedback level.")

    renderers[level](message)


def render_empty_state(
    message: str = "No results are available yet."
) -> None:
    render_feedback(message, "info")
