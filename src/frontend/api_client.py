"""HTTP communication layer for the Streamlit frontend."""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import json
import math
import re

import httpx


OPERATIONS = {
    "overview": ("GET", "/"),
    "health": ("GET", "/health"),
    "readiness": ("GET", "/ready"),
    "models": ("GET", "/api/v1/models"),
    "model_metadata": ("GET", "/api/v1/models/{model_name}"),
    "forecast": ("POST", "/api/v1/forecast/predict"),
    "resolution": ("POST", "/api/v1/resolution/predict"),
    "resolution_batch": ("POST", "/api/v1/resolution/predict/batch"),
    "anomaly": ("POST", "/api/v1/anomaly/predict"),
    "anomaly_batch": ("POST", "/api/v1/anomaly/predict/batch"),
}

MODEL_NAMES = {"forecasting", "resolution", "anomaly"}

HTTP_ERRORS = {
    400: ("BAD_REQUEST", "Request could not be processed."),
    404: ("NOT_FOUND", "Requested resource is unavailable."),
    405: ("METHOD_NOT_ALLOWED", "Unsupported request operation."),
    413: ("PAYLOAD_TOO_LARGE", "Submitted data exceeds the allowed size."),
    422: ("VALIDATION_ERROR", "One or more input fields are invalid."),
    500: ("INTERNAL_SERVER_ERROR", "Backend processing failed."),
    503: ("MODEL_UNAVAILABLE", "Requested model is unavailable."),
}

SAFE_FIELD_PATTERN = re.compile(
    r"^[A-Za-z0-9_.\[\]-]{1,200}$"
)

REQUEST_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class APIResult:
    data: dict
    status_code: int
    request_id: str | None


class FrontendAPIError(RuntimeError):
    """Sanitized error suitable for presentation to the user."""

    def __init__(
        self,
        code,
        message,
        status_code=None,
        request_id=None,
        details=None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.request_id = request_id
        self.details = tuple(details or ())

    def to_dict(self):
        return {
            "code": self.code,
            "message": self.message,
            "status_code": self.status_code,
            "request_id": self.request_id,
            "details": list(self.details),
        }


class ContractViolation(ValueError):
    """Internal response validation failure."""


class ResponseContract:
    """Validate the supported subset of the exported OpenAPI schema."""

    ANNOTATIONS = {
        "title", "description", "default", "examples",
        "example", "deprecated", "readOnly", "writeOnly",
        "$comment"
    }

    SUPPORTED = ANNOTATIONS | {
        "$ref", "type", "properties", "required",
        "additionalProperties", "items", "anyOf",
        "oneOf", "allOf", "enum", "const",
        "minimum", "maximum", "exclusiveMinimum",
        "exclusiveMaximum", "minLength", "maxLength",
        "minItems", "maxItems", "pattern", "format"
    }

    def __init__(self, specification):
        self.specification = specification

    @classmethod
    def from_file(cls, path):
        specification = json.loads(
            Path(path).read_text(encoding="utf-8")
        )
        return cls(specification)

    def resolve(self, reference):
        if not reference.startswith("#/"):
            raise ContractViolation("Unsupported schema reference.")

        value = self.specification

        try:
            for part in reference[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                value = value[part]
        except (KeyError, TypeError):
            raise ContractViolation("Unresolved schema reference.") from None

        return value

    @staticmethod
    def matches_type(value, expected):
        if expected == "object":
            return isinstance(value, dict)
        if expected == "array":
            return isinstance(value, list)
        if expected == "string":
            return isinstance(value, str)
        if expected == "boolean":
            return type(value) is bool
        if expected == "integer":
            return type(value) is int
        if expected == "number":
            return (
                type(value) in (int, float)
                and (
                    type(value) is int
                    or math.isfinite(value)
                )
            )
        if expected == "null":
            return value is None

        raise ContractViolation("Unsupported schema type.")

    @staticmethod
    def equal_json(left, right):
        if type(left) is bool or type(right) is bool:
            return type(left) is type(right) and left == right
        return left == right

    def validate(self, value, schema, depth=0):
        if depth > 100:
            raise ContractViolation("Schema nesting limit exceeded.")

        if schema is True:
            return
        if schema is False:
            raise ContractViolation("Value prohibited by schema.")

        if not isinstance(schema, dict):
            raise ContractViolation("Invalid schema definition.")

        unsupported = set(schema) - self.SUPPORTED

        if unsupported:
            raise ContractViolation("Unsupported schema keyword.")

        if "$ref" in schema:
            self.validate(
                value,
                self.resolve(schema["$ref"]),
                depth + 1
            )

        if "type" in schema:
            expected = schema["type"]

            if isinstance(expected, str):
                expected = [expected]

            if not any(
                self.matches_type(value, item)
                for item in expected
            ):
                raise ContractViolation("Response type mismatch.")

        if "const" in schema:
            if not self.equal_json(value, schema["const"]):
                raise ContractViolation("Constant mismatch.")

        if "enum" in schema:
            if not any(
                self.equal_json(value, item)
                for item in schema["enum"]
            ):
                raise ContractViolation("Enumeration mismatch.")

        for keyword in ("anyOf", "oneOf", "allOf"):
            if keyword not in schema:
                continue

            matches = 0

            for candidate in schema[keyword]:
                try:
                    self.validate(value, candidate, depth + 1)
                    matches += 1
                except ContractViolation:
                    pass

            total = len(schema[keyword])

            valid = (
                (keyword == "anyOf" and matches >= 1)
                or (keyword == "oneOf" and matches == 1)
                or (keyword == "allOf" and matches == total)
            )

            if not valid:
                raise ContractViolation("Composite schema mismatch.")

        if isinstance(value, dict):
            required = set(schema.get("required", []))

            if not required.issubset(value):
                raise ContractViolation("Required response field missing.")

            properties = schema.get("properties", {})
            additional = schema.get("additionalProperties", True)

            for key, item in value.items():
                if key in properties:
                    self.validate(item, properties[key], depth + 1)
                elif additional is False:
                    raise ContractViolation("Unexpected response field.")
                elif isinstance(additional, dict):
                    self.validate(item, additional, depth + 1)

        if isinstance(value, list):
            if len(value) < schema.get("minItems", 0):
                raise ContractViolation("Response array too short.")

            if len(value) > schema.get("maxItems", math.inf):
                raise ContractViolation("Response array too long.")

            if "items" in schema:
                for item in value:
                    self.validate(item, schema["items"], depth + 1)

        if isinstance(value, str):
            if len(value) < schema.get("minLength", 0):
                raise ContractViolation("Response string too short.")

            if len(value) > schema.get("maxLength", math.inf):
                raise ContractViolation("Response string too long.")

            if "pattern" in schema:
                if re.search(schema["pattern"], value) is None:
                    raise ContractViolation("Response pattern mismatch.")

            # JSON Schema format is treated as an annotation here.
            # Calendar-date semantics are checked separately below.

        if type(value) in (int, float):
            if type(value) is float and not math.isfinite(value):
                raise ContractViolation("Non-finite response number.")

            checks = [
                ("minimum", lambda a, b: a >= b),
                ("maximum", lambda a, b: a <= b),
                ("exclusiveMinimum", lambda a, b: a > b),
                ("exclusiveMaximum", lambda a, b: a < b),
            ]

            for keyword, compare in checks:
                if keyword in schema:
                    if not compare(value, schema[keyword]):
                        raise ContractViolation("Numeric constraint mismatch.")

    def validate_response(self, operation_name, status, data):
        method, path = OPERATIONS[operation_name]

        try:
            schema = (
                self.specification["paths"][path]
                [method.lower()]["responses"][str(status)]
                ["content"]["application/json"]["schema"]
            )
        except KeyError:
            raise ContractViolation("Response contract unavailable.") from None

        self.validate(data, schema)

        if not isinstance(data, dict):
            raise ContractViolation("Expected response object.")


def reject_json_constant(value):
    raise ValueError("Non-finite JSON constant.")


def reject_duplicate_keys(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key.")
        result[key] = value

    return result


def validate_json_tree(value, depth=0):
    if depth > 100:
        raise ValueError("JSON nesting limit exceeded.")

    if value is None or type(value) in (bool, int, str):
        return

    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number.")
        return

    if isinstance(value, list):
        for item in value:
            validate_json_tree(item, depth + 1)
        return

    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings.")
            validate_json_tree(item, depth + 1)
        return

    raise ValueError("Unsupported JSON value.")


class FrontendAPIClient:
    """Local HTTP client; does not import backend or inference modules."""

    def __init__(
        self,
        settings,
        *,
        openapi_path=None,
        transport=None,
    ):
        self.settings = settings

        base_url = settings.api_base_url

        try:
            parsed = urlsplit(base_url)

            valid = (
                parsed.scheme == "http"
                and parsed.hostname == "127.0.0.1"
                and parsed.username is None
                and parsed.password is None
                and parsed.port is not None
                and 1024 <= parsed.port <= 65535
                and parsed.path in ("", "/")
                and not parsed.query
                and not parsed.fragment
                and re.fullmatch(
                    r"http://127\.0\.0\.1:[0-9]+/?",
                    base_url
                ) is not None
            )
        except (ValueError, TypeError, AttributeError):
            valid = False

        if not valid:
            raise ValueError("Unapproved API destination.")

        if not (
            type(settings.maximum_batch_size) is int
            and 1 <= settings.maximum_batch_size <= 100
            and type(settings.maximum_request_body_bytes) is int
            and 1 <= settings.maximum_request_body_bytes <= 1048576
        ):
            raise ValueError("Invalid API resource limits.")

        if openapi_path is None:
            openapi_path = (
                Path(__file__).resolve().parents[2]
                / "docs/openapi.json"
            )

        self.contract = ResponseContract.from_file(openapi_path)

        timeout = httpx.Timeout(
            settings.api_timeout_seconds,
            connect=settings.api_connect_timeout_seconds,
        )

        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
            headers={"Accept": "application/json"},
        )

    @property
    def closed(self):
        return self._client.is_closed

    def close(self):
        self._client.close()

    def __enter__(self):
        if self.closed:
            raise FrontendAPIError(
                "CLIENT_CLOSED",
                "The API client is closed."
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _serialize(self, operation_name, payload):
        if not isinstance(payload, dict):
            raise FrontendAPIError(
                "REQUEST_VALIDATION_ERROR",
                "The request must be a JSON object."
            )

        if operation_name.endswith("_batch"):
            records = payload.get("records")

            if (
                not isinstance(records, list)
                or not 1 <= len(records) <= self.settings.maximum_batch_size
                or not all(isinstance(record, dict) for record in records)
            ):
                raise FrontendAPIError(
                    "REQUEST_VALIDATION_ERROR",
                    "The batch contains an invalid number or type of records."
                )

        try:
            validate_json_tree(payload)

            body = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")

        except (TypeError, ValueError, OverflowError, RecursionError):
            raise FrontendAPIError(
                "REQUEST_VALIDATION_ERROR",
                "The request contains unsupported JSON values."
            ) from None

        if len(body) > self.settings.maximum_request_body_bytes:
            raise FrontendAPIError(
                "PAYLOAD_TOO_LARGE",
                "Submitted data exceeds the allowed size."
            )

        return body

    @staticmethod
    def _request_id(response):
        value = response.headers.get("X-Request-ID")

        if value and REQUEST_ID_PATTERN.fullmatch(value):
            return value

        return None

    @staticmethod
    def _decode(response):
        content_type = (
            response.headers.get("content-type", "")
            .split(";")[0]
            .strip()
            .lower()
        )

        if content_type != "application/json":
            raise ValueError("Unexpected response media type.")

        data = json.loads(
            response.content,
            parse_constant=reject_json_constant,
            object_pairs_hook=reject_duplicate_keys,
        )

        validate_json_tree(data)

        return data

    def _http_error(self, response, request_id):
        status = response.status_code

        code, message = HTTP_ERRORS.get(
            status,
            ("HTTP_ERROR", "Unexpected backend HTTP response.")
        )

        details = []

        try:
            data = self._decode(response)

            self.contract.validate(
                data,
                self.contract.resolve(
                    "#/components/schemas/ErrorResponse"
                )
            )

            error = data["error"]

            if (
                request_id is not None
                and data.get("request_id") == request_id
                and error.get("code") == code
            ):
                # Do not expose backend-provided free-form messages
                # or arbitrary field names to the user.
                if status == 422 and error.get("details"):
                    details.append({
                        "field": "request",
                        "message": "Review the submitted input fields."
                    })

        except (ValueError, KeyError, TypeError, RecursionError):
            pass

        return FrontendAPIError(
            code,
            message,
            status_code=status,
            request_id=request_id,
            details=details,
        )

    @staticmethod
    def _validate_semantics(operation_name, data, payload):
        from datetime import date

        if data.get("production_ready") is not False:
            raise ContractViolation("Research readiness mismatch.")

        if operation_name == "forecast":
            if data["forecast_date"] != payload.get("forecast_date"):
                raise ContractViolation("Forecast date mismatch.")

            date.fromisoformat(data["forecast_date"])

            if data["forecast_horizon"] != 1:
                raise ContractViolation("Forecast horizon mismatch.")

        if operation_name in ("resolution", "resolution_batch"):
            predictions = (
                data["predictions"]
                if operation_name.endswith("_batch")
                else [data]
            )

            expected_estimator = payload.get(
                "estimator", "complaint_median"
            )

            if operation_name.endswith("_batch"):
                if len(predictions) != len(payload["records"]):
                    raise ContractViolation("Batch response length mismatch.")

            for prediction in predictions:
                if prediction["estimator"] != expected_estimator:
                    raise ContractViolation("Resolution estimator mismatch.")

                if prediction["production_ready"] is not False:
                    raise ContractViolation("Research readiness mismatch.")

                if not math.isclose(
                    prediction["predicted_resolution_days"],
                    prediction["predicted_resolution_hours"] / 24,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                ):
                    raise ContractViolation("Resolution unit mismatch.")

        if operation_name in ("anomaly", "anomaly_batch"):
            predictions = (
                data["predictions"]
                if operation_name.endswith("_batch")
                else [data]
            )

            records = (
                payload["records"]
                if operation_name.endswith("_batch")
                else [payload]
            )

            if len(predictions) != len(records):
                raise ContractViolation("Batch response length mismatch.")

            for prediction, record in zip(predictions, records):
                if prediction["request_date"] != record.get("request_date"):
                    raise ContractViolation("Observation date mismatch.")

                date.fromisoformat(prediction["request_date"])

                if prediction["total_requests"] != record.get("total_requests"):
                    raise ContractViolation("Observation count mismatch.")

                if prediction["production_ready"] is not False:
                    raise ContractViolation("Research readiness mismatch.")

                if prediction["history_days"] != 28:
                    raise ContractViolation("Anomaly history mismatch.")

                if prediction["severity_provisional"] is not True:
                    raise ContractViolation("Severity status mismatch.")

                if prediction["is_anomaly"] != (
                    prediction["anomaly_score"] >= prediction["threshold"]
                ):
                    raise ContractViolation("Anomaly classification mismatch.")

    def _request(self, operation_name, payload=None, model_name=None):
        if self.closed:
            raise FrontendAPIError(
                "CLIENT_CLOSED",
                "The API client is closed."
            )

        method, path = OPERATIONS[operation_name]

        if operation_name == "model_metadata":
            if not isinstance(model_name, str) or model_name not in MODEL_NAMES:
                raise FrontendAPIError(
                    "REQUEST_VALIDATION_ERROR",
                    "Unknown model selection."
                )

            path = path.replace("{model_name}", model_name)

        kwargs = {}

        if method == "POST":
            kwargs["content"] = self._serialize(
                operation_name,
                payload
            )

            kwargs["headers"] = {
                "Content-Type": "application/json"
            }

        try:
            response = self._client.request(
                method,
                path,
                **kwargs
            )

        except httpx.TimeoutException:
            raise FrontendAPIError(
                "TIMEOUT",
                "Backend did not respond within the timeout."
            ) from None

        except httpx.RequestError:
            raise FrontendAPIError(
                "CONNECTION_ERROR",
                "Unable to communicate with the backend."
            ) from None

        request_id = self._request_id(response)
        status = response.status_code

        typed_readiness = (
            operation_name == "readiness" and status == 503
        )

        if status != 200 and not typed_readiness:
            raise self._http_error(response, request_id)

        try:
            if request_id is None:
                raise ContractViolation("Missing or invalid request ID.")

            data = self._decode(response)

            self.contract.validate_response(
                operation_name,
                status,
                data
            )

            # Batch wrappers may not have a top-level research flag.
            if operation_name not in (
                "resolution_batch",
                "anomaly_batch"
            ):
                if data.get("production_ready") is not False:
                    raise ContractViolation("Research readiness mismatch.")

            if method == "POST":
                semantic_data = data

                if operation_name.endswith("_batch"):
                    semantic_data = {
                        **data,
                        "production_ready": False
                    }

                self._validate_semantics(
                    operation_name,
                    semantic_data,
                    payload
                )

            if operation_name in ("anomaly", "anomaly_batch"):
                predictions = (
                    data["predictions"]
                    if operation_name.endswith("_batch")
                    else [data]
                )

                if any(
                    item["threshold"] != self.settings.anomaly_threshold
                    for item in predictions
                ):
                    raise ContractViolation("Frozen threshold mismatch.")

            if operation_name == "readiness":
                if data["ready"] != (status == 200):
                    raise ContractViolation("Readiness status mismatch.")

            if operation_name == "model_metadata":
                if data["name"] != model_name:
                    raise ContractViolation("Model identity mismatch.")

        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            raise FrontendAPIError(
                "RESPONSE_CONTRACT_ERROR",
                "Unexpected backend response. Result was suppressed.",
                status_code=status,
                request_id=request_id,
            ) from None

        return APIResult(
            data=data,
            status_code=status,
            request_id=request_id,
        )

    def overview(self):
        return self._request("overview")

    def health(self):
        return self._request("health")

    def readiness(self):
        return self._request("readiness")

    def models(self):
        return self._request("models")

    def model_metadata(self, name):
        return self._request("model_metadata", model_name=name)

    def forecast(self, payload):
        return self._request("forecast", payload=payload)

    def resolution(self, payload):
        return self._request("resolution", payload=payload)

    def resolution_batch(self, payload):
        return self._request("resolution_batch", payload=payload)

    def anomaly(self, payload):
        return self._request("anomaly", payload=payload)

    def anomaly_batch(self, payload):
        return self._request("anomaly_batch", payload=payload)
