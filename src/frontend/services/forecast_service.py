"""Frontend preparation and communication for demand forecasting."""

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
    validate_daily_history,
    validate_complaint_count,
)


HISTORY_COLUMNS = ("request_date", "total_requests")

DEMONSTRATION_FILES = {
    "historical": "forecast_historical.json",
    "synthetic": "forecast.json",
}


def build_forecast_payload(records, forecast_date=None, settings=None):
    settings = settings or get_frontend_settings()

    if not isinstance(records, list) or not records:
        raise ValueError("Provide daily historical observations.")

    if not isinstance(records[-1], dict):
        raise ValueError("Invalid final daily observation.")

    last_date = date.fromisoformat(
        validate_calendar_date(records[-1].get("request_date"))
    )

    try:
        expected_date = (
            last_date + timedelta(days=settings.forecast_horizon_days)
        ).isoformat()
    except OverflowError:
        raise ValueError("Forecast date is outside the supported range.") from None

    if forecast_date is not None:
        if validate_calendar_date(forecast_date) != expected_date:
            raise ValueError(
                "Forecast date must immediately follow the history."
            )

    normalized = validate_daily_history(
        records,
        target_date=expected_date,
        minimum_days=settings.forecast_minimum_history_days,
    )

    payload = {
        "forecast_date": expected_date,
        "historical_daily_counts": normalized,
    }

    try:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (ValueError, OverflowError):
        raise ValueError("History cannot be serialized safely.") from None

    if len(body) > settings.maximum_request_body_bytes:
        raise ValueError("Forecast payload exceeds the allowed size.")

    return payload


def parse_history_csv(content, settings=None):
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
            header is None
            or len(header) != 2
            or set(header) != set(HISTORY_COLUMNS)
        ):
            raise ValueError(
                "CSV must contain request_date and total_requests only."
            )

        records = []

        for row in reader:
            if len(row) != 2:
                raise ValueError("CSV contains an invalid row.")

            record = dict(zip(header, row))
            raw_count = record["total_requests"]

            if not re.fullmatch(r"[0-9]+", raw_count):
                raise ValueError(
                    "Request counts must be nonnegative integers."
                )

            try:
                count = int(raw_count)
            except ValueError:
                raise ValueError("Request count is invalid.") from None

            records.append({
                "request_date": validate_calendar_date(
                    record["request_date"]
                ),
                "total_requests": validate_complaint_count(count),
            })

    except csv.Error:
        raise ValueError("CSV formatting is invalid.") from None

    return build_forecast_payload(records, settings=settings)


def load_demonstration(name, settings=None):
    settings = settings or get_frontend_settings()

    if name not in DEMONSTRATION_FILES:
        raise ValueError("Unknown forecast demonstration.")

    path = settings.payloads_dir / DEMONSTRATION_FILES[name]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("Forecast demonstration is unavailable.") from None

    if not isinstance(payload, dict) or set(payload) != {
        "forecast_date", "historical_daily_counts"
    }:
        raise ValueError("Invalid demonstration payload.")

    return build_forecast_payload(
        payload["historical_daily_counts"],
        payload["forecast_date"],
        settings=settings,
    )


def request_forecast(payload, settings=None, *, transport=None):
    settings = settings or get_frontend_settings()

    if not isinstance(payload, dict) or set(payload) != {
        "forecast_date", "historical_daily_counts"
    }:
        raise ValueError("Invalid forecast payload.")

    validated = build_forecast_payload(
        payload["historical_daily_counts"],
        payload["forecast_date"],
        settings=settings,
    )

    with FrontendAPIClient(settings, transport=transport) as client:
        return client.forecast(validated)


def summarize_history(payload):
    records = payload["historical_daily_counts"]
    counts = [record["total_requests"] for record in records]

    return {
        "history_days": len(records),
        "history_start": records[0]["request_date"],
        "history_end": records[-1]["request_date"],
        "last_observed_requests": counts[-1],
        "mean_last_7_days": sum(counts[-7:]) / 7,
        "mean_last_28_days": sum(counts[-28:]) / 28,
    }


def forecast_comparison(prediction, reference):
    if reference == 0:
        return None

    return (prediction - reference) / reference * 100
