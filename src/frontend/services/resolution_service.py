"""Frontend preparation and communication for resolution prediction."""

import csv
import io
import json
import math
import re

from datetime import datetime

from src.frontend.config import get_frontend_settings
from src.frontend.api_client import FrontendAPIClient
from src.frontend.components.forms import (
    validate_required_text,
    validate_finite_number,
)


REQUIRED_FIELDS = (
    "created_date",
    "agency",
    "complaint_type",
)

OPTIONAL_TEXT_FIELDS = (
    "descriptor",
    "location_type",
    "incident_zip",
    "borough",
    "city",
    "open_data_channel_type",
)

COORDINATE_FIELDS = ("latitude", "longitude")

RECORD_FIELDS = (
    REQUIRED_FIELDS
    + OPTIONAL_TEXT_FIELDS
    + COORDINATE_FIELDS
)

TIMESTAMP_PATTERN = (
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"[T ][0-9]{2}:[0-9]{2}"
    r"(?::[0-9]{2}(?:\.[0-9]{1,6})?)?"
    r"(?:Z|[+-][0-9]{2}:[0-9]{2})?"
)

DEMONSTRATION_FILES = {
    "single": "resolution.json",
    "batch": "resolution_batch.json",
}


def validate_created_date(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(TIMESTAMP_PATTERN, value)
    ):
        raise ValueError("Use a valid ISO creation date and time.")

    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("Creation date or time is invalid.") from None

    return value.replace(" ", "T", 1)


def validate_estimator(estimator=None, settings=None):
    settings = settings or get_frontend_settings()

    if estimator is None:
        estimator = settings.resolution_default_estimator

    if (
        not isinstance(estimator, str)
        or estimator not in settings.resolution_supported_estimators
    ):
        raise ValueError("Unsupported resolution estimator.")

    return estimator


def normalize_resolution_record(record):
    if not isinstance(record, dict):
        raise ValueError("Each complaint record must be an object.")

    if not set(REQUIRED_FIELDS).issubset(record):
        raise ValueError("Required complaint fields are missing.")

    if set(record) - set(RECORD_FIELDS):
        raise ValueError("Complaint record contains unknown fields.")

    normalized = {
        "created_date": validate_created_date(record["created_date"]),
        "agency": validate_required_text(record["agency"]),
        "complaint_type": validate_required_text(
            record["complaint_type"]
        ),
    }

    for field in OPTIONAL_TEXT_FIELDS:
        value = record.get(field)

        if value is None:
            normalized[field] = None
        elif isinstance(value, str):
            normalized[field] = value.strip() or None
        else:
            raise ValueError("Optional categorical fields must be text.")

    for field in COORDINATE_FIELDS:
        value = record.get(field)

        if value is None:
            normalized[field] = None
        else:
            try:
                normalized[field] = validate_finite_number(value)
            except (ValueError, OverflowError):
                raise ValueError(
                    "Coordinates must be finite numbers."
                ) from None

    return normalized


def validate_payload_size(payload, settings):
    try:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Request cannot be serialized safely.") from None

    if len(body) > settings.maximum_request_body_bytes:
        raise ValueError("Request exceeds the allowed body size.")

    return payload


def build_resolution_payload(record, estimator=None, settings=None):
    settings = settings or get_frontend_settings()

    payload = normalize_resolution_record(record)
    payload["estimator"] = validate_estimator(estimator, settings)

    return validate_payload_size(payload, settings)


def build_resolution_batch_payload(
    records,
    estimator=None,
    settings=None,
):
    settings = settings or get_frontend_settings()

    if (
        not isinstance(records, list)
        or not 1 <= len(records) <= settings.maximum_batch_size
    ):
        raise ValueError(
            f"Provide between 1 and "
            f"{settings.maximum_batch_size} complaint records."
        )

    normalized = []

    for index, record in enumerate(records, start=1):
        try:
            normalized.append(normalize_resolution_record(record))
        except ValueError as error:
            raise ValueError(
                f"Record {index}: {error}"
            ) from None

    payload = {
        "records": normalized,
        "estimator": validate_estimator(estimator, settings),
    }

    return validate_payload_size(payload, settings)


def parse_resolution_csv(content, estimator=None, settings=None):
    settings = settings or get_frontend_settings()

    if not isinstance(content, bytes) or not content:
        raise ValueError("Provide a nonempty CSV file.")

    if len(content) > settings.maximum_upload_bytes:
        raise ValueError("CSV file exceeds the allowed upload size.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("CSV must use UTF-8 encoding.") from None

    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(reader, None)

        if (
            not header
            or len(header) != len(set(header))
            or not set(REQUIRED_FIELDS).issubset(header)
            or set(header) - set(RECORD_FIELDS)
        ):
            raise ValueError("CSV contains invalid complaint columns.")

        records = []

        for index, row in enumerate(reader, start=1):
            if len(records) >= settings.maximum_batch_size:
                raise ValueError("CSV exceeds the allowed batch size.")

            if len(row) != len(header):
                raise ValueError(f"Record {index}: invalid CSV row.")

            record = dict(zip(header, row))

            for field in COORDINATE_FIELDS:
                if field not in record:
                    continue

                raw = record[field].strip()

                if not raw:
                    record[field] = None
                    continue

                try:
                    record[field] = float(raw)
                except ValueError:
                    raise ValueError(
                        f"Record {index}: invalid coordinate."
                    ) from None

            records.append(record)

    except csv.Error:
        raise ValueError("CSV formatting is invalid.") from None

    return build_resolution_batch_payload(
        records,
        estimator,
        settings,
    )


def load_resolution_demonstration(name, settings=None):
    settings = settings or get_frontend_settings()

    if name not in DEMONSTRATION_FILES:
        raise ValueError("Unknown resolution demonstration.")

    path = settings.payloads_dir / DEMONSTRATION_FILES[name]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(
            "Resolution demonstration is unavailable."
        ) from None

    if not isinstance(payload, dict):
        raise ValueError("Invalid demonstration payload.")

    if name == "single":
        record = {
            key: value
            for key, value in payload.items()
            if key != "estimator"
        }

        return build_resolution_payload(
            record,
            payload.get("estimator"),
            settings,
        )

    if set(payload) != {"records", "estimator"}:
        raise ValueError("Invalid batch demonstration payload.")

    return build_resolution_batch_payload(
        payload["records"],
        payload["estimator"],
        settings,
    )


def validate_prediction_consistency(prediction, estimator):
    if not isinstance(prediction, dict):
        raise ValueError("Invalid resolution response.")

    if prediction.get("estimator") != estimator:
        raise ValueError("Response estimator does not match the request.")

    if prediction.get("production_ready") is not False:
        raise ValueError("Invalid research readiness status.")

    hours = prediction.get("predicted_resolution_hours")
    days = prediction.get("predicted_resolution_days")

    for value in (hours, days):
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Invalid predicted duration.")

    if not math.isclose(
        hours / 24,
        days,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError("Inconsistent predicted hours and days.")

    return prediction


def request_resolution(payload, settings=None, *, transport=None):
    settings = settings or get_frontend_settings()

    if not isinstance(payload, dict):
        raise ValueError("Invalid resolution payload.")

    record = {
        key: value
        for key, value in payload.items()
        if key != "estimator"
    }

    validated = build_resolution_payload(
        record,
        payload.get("estimator"),
        settings,
    )

    with FrontendAPIClient(settings, transport=transport) as client:
        result = client.resolution(validated)

    validate_prediction_consistency(
        result.data,
        validated["estimator"],
    )

    return result


def request_resolution_batch(payload, settings=None, *, transport=None):
    settings = settings or get_frontend_settings()

    if (
        not isinstance(payload, dict)
        or set(payload) != {"records", "estimator"}
    ):
        raise ValueError("Invalid batch resolution payload.")

    validated = build_resolution_batch_payload(
        payload["records"],
        payload["estimator"],
        settings,
    )

    with FrontendAPIClient(settings, transport=transport) as client:
        result = client.resolution_batch(validated)

    predictions = result.data.get("predictions")

    if (
        not isinstance(predictions, list)
        or len(predictions) != len(validated["records"])
    ):
        raise ValueError("Batch response length does not match the request.")

    for prediction in predictions:
        validate_prediction_consistency(
            prediction,
            validated["estimator"],
        )

    return result
