"""Reusable frontend input validation helpers."""

from datetime import date, timedelta
from numbers import Integral, Real
import math
import re

from src.frontend.config import get_frontend_settings


def validate_calendar_date(value) -> str:
    if type(value) is date:
        return value.isoformat()

    if not isinstance(value, str):
        raise ValueError("Enter a valid calendar date.")

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Use YYYY-MM-DD date format.")

    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ValueError("Enter a valid calendar date.") from None


def validate_complaint_count(value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Complaint count must be a whole number.")

    if value < 0:
        raise ValueError("Complaint count cannot be negative.")

    return int(value)


def validate_required_text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A nonempty text value is required.")

    return value.strip()


def validate_finite_number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("A numerical value is required.")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError("Numerical values must be finite.")

    return result


def validate_batch_records(
    records,
    maximum: int | None = None
) -> list:
    configured_maximum = (
        get_frontend_settings().maximum_batch_size
    )

    if maximum is None:
        maximum = configured_maximum

    if (
        type(maximum) is not int
        or not 1 <= maximum <= configured_maximum
    ):
        raise ValueError("Invalid batch limit.")

    if not isinstance(records, list):
        raise ValueError("Batch records must be a list.")

    if not 1 <= len(records) <= maximum:
        raise ValueError(
            f"Provide between 1 and {maximum} records."
        )

    if not all(
        isinstance(record, dict)
        for record in records
    ):
        raise ValueError("Each batch record must be an object.")

    return [record.copy() for record in records]


def validate_daily_history(
    records,
    target_date,
    exact_days: int | None = None,
    minimum_days: int = 28
) -> list:
    target = date.fromisoformat(
        validate_calendar_date(target_date)
    )

    if type(minimum_days) is not int or minimum_days < 1:
        raise ValueError("Invalid minimum history length.")

    if exact_days is not None and (
        type(exact_days) is not int or exact_days < 1
    ):
        raise ValueError("Invalid exact history length.")

    if not isinstance(records, list):
        raise ValueError("Daily history must be a list.")

    if exact_days is not None:
        if len(records) != exact_days:
            raise ValueError(
                f"Provide exactly {exact_days} history days."
            )
    elif len(records) < minimum_days:
        raise ValueError(
            f"Provide at least {minimum_days} history days."
        )

    normalized = []

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid daily observation.")

        if set(record) != {
            "request_date",
            "total_requests"
        }:
            raise ValueError("Invalid daily observation fields.")

        normalized.append({
            "request_date": validate_calendar_date(
                record["request_date"]
            ),
            "total_requests": validate_complaint_count(
                record["total_requests"]
            )
        })

    dates = [
        date.fromisoformat(record["request_date"])
        for record in normalized
    ]

    if len(set(dates)) != len(dates):
        raise ValueError("History contains duplicate dates.")

    for previous, current in zip(dates, dates[1:]):
        if current - previous != timedelta(days=1):
            raise ValueError(
                "History must be contiguous and ascending."
            )

    if dates[-1] != target - timedelta(days=1):
        raise ValueError(
            "History must end one day before the target date."
        )

    return normalized
