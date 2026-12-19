"""Public OpenAPI documentation for the NYC 311 API."""

import json

from copy import deepcopy
from pathlib import Path

from fastapi import FastAPI

from src.api.schemas.errors import ErrorResponse
from src.api.schemas.system import ReadinessResponse


STATUS_DESCRIPTIONS = {
    400: "Malformed request.",
    404: "Requested resource not found.",
    405: "HTTP method not allowed.",
    413: "Request body exceeds the configured limit.",
    422: "Request validation failed.",
    500: "Unexpected internal application error.",
    503: "Required model or application readiness unavailable.",
}

REQUEST_ID_HEADER = {
    "description": "Server-generated request correlation identifier.",
    "schema": {
        "type": "string",
        "pattern": "^[0-9a-f]{32}$",
    },
}


def register_component_schema(components, model):
    """Register a Pydantic model and its nested definitions."""

    schema = model.model_json_schema(
        ref_template="#/components/schemas/{model}"
    )

    definitions = schema.pop("$defs", {})

    for name, definition in definitions.items():
        components.setdefault(name, definition)

    components.setdefault(model.__name__, schema)


def install_openapi_documentation(application: FastAPI):
    """Enhance documentation without changing request handling."""

    original_openapi = application.openapi

    data_path = Path(__file__).with_name(
        "documentation_examples.json"
    )

    data = json.loads(
        data_path.read_text(encoding="utf-8")
    )

    def custom_openapi():

        if application.openapi_schema is not None:
            return application.openapi_schema

        schema = deepcopy(original_openapi())

        schema["info"]["description"] = (
            "Research API for the NYC 311 Intelligence Platform. "
            "Provides one-day-ahead demand forecasting, "
            "administrative closure-duration estimates and "
            "provisional demand anomaly detection. "
            "Models are not production-ready. "
            "Public deployment is disabled."
        )

        schema["tags"] = deepcopy(data["tags"])

        components = (
            schema
            .setdefault("components", {})
            .setdefault("schemas", {})
        )

        register_component_schema(
            components, ErrorResponse
        )

        register_component_schema(
            components, ReadinessResponse
        )

        for config in data["operations"]:

            path = config["path"]
            method = config["method"].lower()

            operation = schema["paths"][path][method]

            operation["summary"] = config["summary"]
            operation["description"] = config["description"]
            operation["tags"] = [config["tag"]]

            responses = operation.setdefault("responses", {})

            success = responses["200"]

            success.setdefault("headers", {})[
                "X-Request-ID"
            ] = deepcopy(REQUEST_ID_HEADER)

            success_media = (
                success
                .setdefault("content", {})
                .setdefault("application/json", {})
            )

            success_media.pop("examples", None)

            success_media["example"] = deepcopy(
                data["success_examples"][path]
            )

            if path in data["request_examples"]:

                media = (
                    operation["requestBody"]["content"]
                    ["application/json"]
                )

                media.pop("examples", None)

                media["example"] = deepcopy(
                    data["request_examples"][path]
                )

            for status in config["errors"]:

                readiness_error = (
                    path == "/ready" and status == 503
                )

                model_name = (
                    "ReadinessResponse"
                    if readiness_error
                    else "ErrorResponse"
                )

                error_response = {
                    "description": (
                        STATUS_DESCRIPTIONS[status]
                    ),
                    "headers": {
                        "X-Request-ID": deepcopy(
                            REQUEST_ID_HEADER
                        ),
                    },
                    "content": {
                        "application/json": {
                            "schema": {
                                "$ref": (
                                    "#/components/schemas/"
                                    + model_name
                                ),
                            },
                        },
                    },
                }

                if (
                    not readiness_error
                    and str(status) in data["error_examples"]
                ):
                    error_response["content"][
                        "application/json"
                    ]["example"] = deepcopy(
                        data["error_examples"][str(status)]
                    )

                responses[str(status)] = error_response

        application.openapi_schema = schema

        return schema

    application.openapi_schema = None
    application.openapi = custom_openapi
