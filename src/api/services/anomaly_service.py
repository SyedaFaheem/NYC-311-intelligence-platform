"""Service layer for anomaly detection."""

import math

from datetime import date
from threading import RLock

import pandas as pd

from pydantic import ValidationError

from src.api.schemas.anomaly import (
    AnomalyRequest,
    AnomalyResponse,
    AnomalyBatchRequest,
    AnomalyBatchResponse,
)

from src.models.anomaly_inference import AnomalyDetector


_ANOMALY_INFERENCE_LOCK = RLock()

ANOMALY_THRESHOLD = 0.5355093104846681
MEDIUM_THRESHOLD = 0.5742872428964421
HIGH_THRESHOLD = 0.5816079030106531


def validate_history(payload: dict) -> None:
    """Validate the chronological relationship of observations."""

    history = payload["history"]

    if len(history) != 28:
        raise ValueError("Exactly 28 historical days are required.")

    dates = [
        date.fromisoformat(record["request_date"])
        for record in history
    ]

    for previous, current in zip(dates, dates[1:]):
        if (current - previous).days != 1:
            raise ValueError(
                "Historical dates must be consecutive and ascending."
            )

    current_date = date.fromisoformat(
        payload["request_date"]
    )

    if (current_date - dates[-1]).days != 1:
        raise ValueError(
            "Observation must immediately follow its history."
        )


def validate_prediction(
    result: dict,
    payload: dict
) -> AnomalyResponse:
    """Validate inference output independently of client input."""

    try:
        response = AnomalyResponse.model_validate(result)

    except ValidationError as exc:
        raise RuntimeError(
            "Invalid anomaly inference output."
        ) from exc

    if response.request_date != payload["request_date"]:
        raise RuntimeError("Anomaly response date mismatch.")

    if response.total_requests != payload["total_requests"]:
        raise RuntimeError("Anomaly response count mismatch.")

    if response.artifact_version != "1.0.0":
        raise RuntimeError("Unexpected anomaly artifact version.")

    if not math.isclose(
        response.threshold,
        ANOMALY_THRESHOLD,
        rel_tol=0,
        abs_tol=1e-12
    ):
        raise RuntimeError("Anomaly threshold mismatch.")

    score = response.anomaly_score

    expected_anomaly = score >= ANOMALY_THRESHOLD

    if response.is_anomaly != expected_anomaly:
        raise RuntimeError("Anomaly classification mismatch.")

    if score >= HIGH_THRESHOLD:
        expected_severity, expected_rank = "high", 3
    elif score >= MEDIUM_THRESHOLD:
        expected_severity, expected_rank = "medium", 2
    elif score >= ANOMALY_THRESHOLD:
        expected_severity, expected_rank = "low", 1
    else:
        expected_severity, expected_rank = "normal", 0

    if (
        response.severity != expected_severity
        or response.severity_rank != expected_rank
    ):
        raise RuntimeError("Anomaly severity mismatch.")

    if not math.isclose(
        response.threshold_margin,
        score - ANOMALY_THRESHOLD,
        rel_tol=0,
        abs_tol=1e-8
    ):
        raise RuntimeError("Anomaly threshold margin mismatch.")

    if not math.isclose(
        response.benchmark_threshold,
        2.0,
        rel_tol=0,
        abs_tol=1e-12
    ):
        raise RuntimeError("Benchmark threshold mismatch.")

    if response.benchmark_is_anomaly != (
        response.benchmark_score >= response.benchmark_threshold
    ):
        raise RuntimeError("Benchmark classification mismatch.")

    return response


def predict_anomaly(
    request: AnomalyRequest,
    engine: AnomalyDetector
) -> AnomalyResponse:
    """Detect an anomaly for one daily observation."""

    payload = request.model_dump(mode="json")

    validate_history(payload)

    with _ANOMALY_INFERENCE_LOCK:
        result = engine.predict_one(payload)

    return validate_prediction(result, payload)


def predict_anomaly_batch(
    request: AnomalyBatchRequest,
    engine: AnomalyDetector
) -> AnomalyBatchResponse:
    """Detect anomalies for an ordered collection of observations."""

    payloads = [
        record.model_dump(mode="json")
        for record in request.records
    ]

    # Validate all historical relationships before inference.
    for payload in payloads:
        validate_history(payload)

    with _ANOMALY_INFERENCE_LOCK:
        results = engine.predict_batch(payloads)

    if isinstance(results, pd.DataFrame):
        results = results.to_dict("records")

    if not isinstance(results, (list, tuple)):
        raise RuntimeError("Unexpected anomaly batch output type.")

    if len(results) != len(payloads):
        raise RuntimeError("Anomaly batch output length mismatch.")

    predictions = [
        validate_prediction(result, payload)
        for result, payload in zip(results, payloads)
    ]

    return AnomalyBatchResponse(predictions=predictions)
