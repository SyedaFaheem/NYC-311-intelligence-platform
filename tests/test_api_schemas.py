"""Automated tests for API request and response schemas."""

from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    DailyObservation,
    ForecastRequest,
    ForecastResponse,
    ResolutionRequest,
    ResolutionResponse,
    ResolutionBatchRequest,
    AnomalyRequest,
    AnomalyBatchRequest
)


@pytest.fixture
def history():
    start = date(2025, 12, 4)

    return [
        {
            "request_date": (start + timedelta(days=i)).isoformat(),
            "total_requests": 9000 + i * 25
        }
        for i in range(28)
    ]


@pytest.fixture
def resolution_record():
    return {
        "created_date": "2026-01-01T12:00:00",
        "agency": "NYPD",
        "complaint_type": "NOISE - RESIDENTIAL"
    }


@pytest.fixture
def anomaly_record(history):
    return {
        "request_date": "2026-01-01",
        "total_requests": 12000,
        "history": history
    }


@pytest.mark.parametrize("count", [0, 1, 10000])
def test_valid_daily_count(count):
    record = DailyObservation(
        request_date="2025-12-31",
        total_requests=count
    )

    assert record.total_requests == count


@pytest.mark.parametrize(
    "count",
    [-1, "100", 100.0, True, False, None,
     float("nan"), float("inf")]
)
def test_invalid_daily_count(count):
    with pytest.raises(ValidationError):
        DailyObservation(
            request_date="2025-12-31",
            total_requests=count
        )


@pytest.mark.parametrize(
    "value",
    ["2025-02-30", "12/31/2025", "2025-12-31T00:00:00"]
)
def test_invalid_calendar_date(value):
    with pytest.raises(ValidationError):
        DailyObservation(
            request_date=value,
            total_requests=100
        )


def test_unknown_daily_field():
    with pytest.raises(ValidationError):
        DailyObservation(
            request_date="2025-12-31",
            total_requests=100,
            unknown=True
        )


def test_forecast_request(history):
    request = ForecastRequest(
        forecast_date="2026-01-01",
        historical_daily_counts=history
    )

    assert len(request.historical_daily_counts) == 28


def test_forecast_short_history(history):
    with pytest.raises(ValidationError):
        ForecastRequest(
            forecast_date="2026-01-01",
            historical_daily_counts=history[:27]
        )


def test_forecast_response():
    response = ForecastResponse(
        forecast_date="2026-01-01",
        predicted_daily_requests=9500.0,
        artifact_version="1.0.0",
        warning="Research example."
    )

    assert response.forecast_horizon == 1
    assert response.production_ready is False


@pytest.mark.parametrize("horizon", [0, 2, 7])
def test_invalid_forecast_horizon(horizon):
    with pytest.raises(ValidationError):
        ForecastResponse(
            forecast_date="2026-01-01",
            predicted_daily_requests=9500.0,
            forecast_horizon=horizon,
            artifact_version="1.0.0",
            warning="Research example."
        )


def test_resolution_default(resolution_record):
    request = ResolutionRequest(**resolution_record)

    assert request.estimator == "complaint_median"


@pytest.mark.parametrize(
    "estimator",
    [
        "complaint_median",
        "agency_median",
        "global_median",
        "global_mean",
        "xgboost"
    ]
)
def test_resolution_estimators(resolution_record, estimator):
    request = ResolutionRequest(
        **resolution_record,
        estimator=estimator
    )

    assert request.estimator == estimator


def test_resolution_invalid_estimator(resolution_record):
    with pytest.raises(ValidationError):
        ResolutionRequest(
            **resolution_record,
            estimator="unknown"
        )


@pytest.mark.parametrize(
    "field",
    ["created_date", "agency", "complaint_type"]
)
def test_resolution_missing_required(resolution_record, field):
    resolution_record.pop(field)

    with pytest.raises(ValidationError):
        ResolutionRequest(**resolution_record)


def test_resolution_zip_preservation(resolution_record):
    request = ResolutionRequest(
        **resolution_record,
        incident_zip="01234"
    )

    assert request.incident_zip == "01234"


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")]
)
def test_resolution_nonfinite_coordinate(resolution_record, value):
    with pytest.raises(ValidationError):
        ResolutionRequest(
            **resolution_record,
            latitude=value
        )


@pytest.mark.parametrize("size", [1, 100])
def test_resolution_valid_batch(resolution_record, size):
    request = ResolutionBatchRequest(
        records=[resolution_record] * size
    )

    assert len(request.records) == size


@pytest.mark.parametrize("size", [0, 101])
def test_resolution_invalid_batch(resolution_record, size):
    with pytest.raises(ValidationError):
        ResolutionBatchRequest(
            records=[resolution_record] * size
        )


def test_resolution_invalid_batch_item(resolution_record):
    with pytest.raises(ValidationError):
        ResolutionBatchRequest(
            records=[resolution_record, {}]
        )


def test_resolution_response():
    response = ResolutionResponse(
        predicted_resolution_hours=24.0,
        predicted_resolution_days=1.0,
        estimator="complaint_median",
        fallback_used=False,
        artifact_version="1.0.0",
        warning="Research example."
    )

    assert response.production_ready is False


def test_production_readiness_rejected():
    with pytest.raises(ValidationError):
        ForecastResponse(
            forecast_date="2026-01-01",
            predicted_daily_requests=9500.0,
            artifact_version="1.0.0",
            warning="Research example.",
            production_ready=True
        )


def test_anomaly_request(anomaly_record):
    request = AnomalyRequest(**anomaly_record)

    assert len(request.history) == 28


@pytest.mark.parametrize("size", [0, 27, 29])
def test_anomaly_invalid_history(anomaly_record, size):
    original = anomaly_record["history"]
    anomaly_record["history"] = (original * 2)[:size]

    with pytest.raises(ValidationError):
        AnomalyRequest(**anomaly_record)


@pytest.mark.parametrize("size", [1, 100])
def test_anomaly_valid_batch(anomaly_record, size):
    request = AnomalyBatchRequest(
        records=[anomaly_record] * size
    )

    assert len(request.records) == size


@pytest.mark.parametrize("size", [0, 101])
def test_anomaly_invalid_batch(anomaly_record, size):
    with pytest.raises(ValidationError):
        AnomalyBatchRequest(
            records=[anomaly_record] * size
        )


def test_anomaly_invalid_batch_item(anomaly_record):
    invalid = {**anomaly_record, "total_requests": -1}

    with pytest.raises(ValidationError):
        AnomalyBatchRequest(
            records=[anomaly_record, invalid]
        )


def test_anomaly_json_roundtrip(anomaly_record):
    request = AnomalyRequest(**anomaly_record)

    restored = AnomalyRequest.model_validate_json(
        request.model_dump_json()
    )

    assert restored == request
