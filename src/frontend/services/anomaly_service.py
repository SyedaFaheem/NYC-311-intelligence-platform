"""Frontend validation and communication for anomaly detection."""

import csv
import io
import json
import math
import re

from datetime import date, timedelta

from src.frontend.config import get_frontend_settings
from src.frontend.api_client import FrontendAPIClient

from src.frontend.components.forms import (
    validate_calendar_date,
    validate_complaint_count,
    validate_daily_history,
)


OBSERVATION_FIELDS = {"request_date", "total_requests"}

REQUEST_FIELDS = OBSERVATION_FIELDS | {"history"}

DEMONSTRATION_FILES = {
    "historical": "anomaly_historical.json",
    "synthetic": "anomaly.json",
}

MEDIUM_THRESHOLD = 0.5742872428964421
HIGH_THRESHOLD = 0.5816079030106531


def normalize_observation(record):
    if not isinstance(record, dict):
        raise ValueError("Each observation must be an object.")

    if set(record) != OBSERVATION_FIELDS:
        raise ValueError("Invalid observation fields.")

    return {
        "request_date": validate_calendar_date(
            record["request_date"]
        ),
        "total_requests": int(
            validate_complaint_count(record["total_requests"])
        ),
    }


def validate_payload_size(payload, settings):
    try:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Invalid request serialization.") from None

    if len(body) > settings.maximum_request_body_bytes:
        raise ValueError("Request exceeds the allowed body size.")

    return payload


def build_anomaly_payload(
    request_date,
    total_requests,
    history,
    settings=None,
):
    settings = settings or get_frontend_settings()

    observation = normalize_observation({
        "request_date": request_date,
        "total_requests": total_requests,
    })

    normalized_history = validate_daily_history(
        history,
        observation["request_date"],
        exact_days=settings.anomaly_history_days,
    )

    payload = {
        **observation,
        "history": normalized_history,
    }

    return validate_payload_size(payload, settings)


def build_anomaly_batch_payload(records, settings=None):
    settings = settings or get_frontend_settings()

    if (
        not isinstance(records, list)
        or not 1 <= len(records) <= settings.maximum_batch_size
    ):
        raise ValueError(
            f"Provide between 1 and "
            f"{settings.maximum_batch_size} anomaly records."
        )

    normalized = []

    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict) or set(record) != REQUEST_FIELDS:
            raise ValueError(f"Record {index}: invalid request fields.")

        try:
            normalized.append(
                build_anomaly_payload(
                    record["request_date"],
                    record["total_requests"],
                    record["history"],
                    settings,
                )
            )
        except ValueError as error:
            raise ValueError(
                f"Record {index}: {error}"
            ) from None

    return validate_payload_size(
        {"records": normalized},
        settings,
    )


def parse_observation_csv(content, settings=None):
    settings = settings or get_frontend_settings()

    if not isinstance(content, bytes) or not content:
        raise ValueError("Provide a nonempty CSV file.")

    if len(content) > settings.maximum_upload_bytes:
        raise ValueError("CSV exceeds the allowed upload size.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("CSV must use UTF-8 encoding.") from None

    maximum_rows = (
        settings.anomaly_history_days
        + settings.maximum_batch_size
    )

    records = []

    try:
        reader = csv.reader(
            io.StringIO(text, newline=""),
            strict=True,
        )

        header = next(reader, None)

        if (
            not header
            or len(header) != 2
            or set(header) != OBSERVATION_FIELDS
        ):
            raise ValueError(
                "CSV requires request_date and total_requests."
            )

        for index, row in enumerate(reader, start=1):
            if len(records) >= maximum_rows:
                raise ValueError("CSV exceeds the allowed row count.")

            if len(row) != len(header):
                raise ValueError(f"Row {index}: invalid CSV row.")

            record = dict(zip(header, row))
            raw_count = record["total_requests"]

            if not re.fullmatch(r"[0-9]+", raw_count):
                raise ValueError(
                    f"Row {index}: count must be a nonnegative integer."
                )

            try:
                record["total_requests"] = int(raw_count)
                records.append(normalize_observation(record))
            except (ValueError, OverflowError):
                raise ValueError(
                    f"Row {index}: invalid observation."
                ) from None

    except csv.Error:
        raise ValueError("CSV formatting is invalid.") from None

    if not records:
        raise ValueError("CSV contains no observations.")

    dates = [
        date.fromisoformat(record["request_date"])
        for record in records
    ]

    if any(
        current - previous != timedelta(days=1)
        for previous, current in zip(dates, dates[1:])
    ):
        raise ValueError(
            "CSV dates must be unique, ascending and contiguous."
        )

    return records


def build_single_from_series(records, settings=None):
    settings = settings or get_frontend_settings()

    expected = settings.anomaly_history_days + 1

    if not isinstance(records, list) or len(records) != expected:
        raise ValueError(
            f"Single prediction requires exactly {expected} rows."
        )

    normalized = [
        normalize_observation(record)
        for record in records
    ]

    target = normalized[-1]

    return build_anomaly_payload(
        target["request_date"],
        target["total_requests"],
        normalized[:-1],
        settings,
    )


def build_batch_from_series(records, settings=None):
    settings = settings or get_frontend_settings()

    history_days = settings.anomaly_history_days

    if (
        not isinstance(records, list)
        or not history_days + 1 <= len(records)
        <= history_days + settings.maximum_batch_size
    ):
        raise ValueError("Invalid batch observation series length.")

    normalized = [
        normalize_observation(record)
        for record in records
    ]

    requests = []

    for index in range(history_days, len(normalized)):
        target = normalized[index]

        requests.append({
            **target,
            "history": normalized[index-history_days:index],
        })

    return build_anomaly_batch_payload(requests, settings)


def load_anomaly_demonstration(name, settings=None):
    settings = settings or get_frontend_settings()

    if name not in DEMONSTRATION_FILES:
        raise ValueError("Unknown anomaly demonstration.")

    path = settings.payloads_dir / DEMONSTRATION_FILES[name]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(
            "Anomaly demonstration is unavailable."
        ) from None

    if not isinstance(payload, dict) or set(payload) != REQUEST_FIELDS:
        raise ValueError("Invalid demonstration payload.")

    return build_anomaly_payload(
        payload["request_date"],
        payload["total_requests"],
        payload["history"],
        settings,
    )


def validate_anomaly_response(prediction, payload, settings=None):
    settings = settings or get_frontend_settings()

    if not isinstance(prediction, dict):
        raise ValueError("Invalid anomaly response.")

    if prediction.get("request_date") != payload["request_date"]:
        raise ValueError("Response date does not match the request.")

    if prediction.get("total_requests") != payload["total_requests"]:
        raise ValueError("Response count does not match the request.")

    if prediction.get("history_days") != settings.anomaly_history_days:
        raise ValueError("Invalid response history length.")

    if prediction.get("production_ready") is not False:
        raise ValueError("Invalid research readiness status.")

    if prediction.get("severity_provisional") is not True:
        raise ValueError("Severity must remain provisional.")

    if prediction.get("detector") != settings.anomaly_detector:
        raise ValueError("Unexpected anomaly detector.")

    if prediction.get("benchmark_detector") != "rolling_deviation_14":
        raise ValueError("Unexpected statistical benchmark.")

    numeric_fields = (
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_mean_28",
        "rolling_std_28",
        "deviation_28",
        "benchmark_score",
        "anomaly_score",
        "threshold",
        "threshold_margin",
        "benchmark_threshold",
    )

    for field in numeric_fields:
        value = prediction.get(field)

        try:
            valid = (
                type(value) in (int, float)
                and math.isfinite(value)
            )
        except OverflowError:
            valid = False

        if not valid:
            raise ValueError("Invalid numeric anomaly response.")

    score = prediction["anomaly_score"]
    threshold = prediction["threshold"]

    if threshold != settings.anomaly_threshold:
        raise ValueError("Frozen anomaly threshold mismatch.")

    if prediction["benchmark_threshold"] != 2.0:
        raise ValueError("Frozen benchmark threshold mismatch.")

    if not 0 <= score <= 1:
        raise ValueError("Invalid Isolation Forest score.")

    if not math.isclose(
        prediction["threshold_margin"],
        score - threshold,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError("Invalid threshold margin.")

    expected_anomaly = score >= threshold

    if prediction.get("is_anomaly") is not expected_anomaly:
        raise ValueError("Inconsistent anomaly classification.")

    if score < threshold:
        severity, rank = "normal", 0
    elif score < MEDIUM_THRESHOLD:
        severity, rank = "low", 1
    elif score < HIGH_THRESHOLD:
        severity, rank = "medium", 2
    else:
        severity, rank = "high", 3

    if (
        prediction.get("severity") != severity
        or prediction.get("severity_rank") != rank
    ):
        raise ValueError("Inconsistent severity classification.")

    deviation = prediction["deviation_28"]

    if not math.isclose(
        deviation,
        payload["total_requests"] - prediction["rolling_mean_28"],
        rel_tol=1e-9,
        abs_tol=1e-8,
    ):
        raise ValueError("Inconsistent historical deviation.")

    expected_direction = (
        "above_reference" if deviation > 0
        else "below_reference" if deviation < 0
        else "at_reference"
    )

    if prediction.get("direction") != expected_direction:
        raise ValueError("Inconsistent deviation direction.")

    if prediction["benchmark_score"] < 0:
        raise ValueError("Invalid benchmark score.")

    if prediction.get("benchmark_is_anomaly") is not (
        prediction["benchmark_score"]
        >= prediction["benchmark_threshold"]
    ):
        raise ValueError("Inconsistent benchmark classification.")

    if any(
        prediction[field] < 0
        for field in (
            "rolling_mean_7",
            "rolling_mean_14",
            "rolling_mean_28",
            "rolling_std_28",
        )
    ):
        raise ValueError("Invalid historical reference statistics.")

    return prediction


def request_anomaly(payload, settings=None, *, transport=None):
    settings = settings or get_frontend_settings()

    if not isinstance(payload, dict) or set(payload) != REQUEST_FIELDS:
        raise ValueError("Invalid anomaly payload.")

    validated = build_anomaly_payload(
        payload["request_date"],
        payload["total_requests"],
        payload["history"],
        settings,
    )

    with FrontendAPIClient(settings, transport=transport) as client:
        result = client.anomaly(validated)

    validate_anomaly_response(
        result.data,
        validated,
        settings,
    )

    return result


def request_anomaly_batch(payload, settings=None, *, transport=None):
    settings = settings or get_frontend_settings()

    if not isinstance(payload, dict) or set(payload) != {"records"}:
        raise ValueError("Invalid anomaly batch payload.")

    validated = build_anomaly_batch_payload(
        payload["records"],
        settings,
    )

    with FrontendAPIClient(settings, transport=transport) as client:
        result = client.anomaly_batch(validated)

    predictions = result.data.get("predictions")

    if (
        not isinstance(predictions, list)
        or len(predictions) != len(validated["records"])
    ):
        raise ValueError("Batch response length mismatch.")

    for prediction, record in zip(
        predictions,
        validated["records"],
    ):
        validate_anomaly_response(
            prediction,
            record,
            settings,
        )

    return result
