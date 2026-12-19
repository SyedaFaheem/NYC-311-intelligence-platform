"""Automated tests for anomaly prediction endpoints."""

from copy import deepcopy
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.api.config import APISettings
from src.api.main import create_app
from src.api.dependencies import get_model_registry

from src.api.schemas.anomaly import (
    AnomalyRequest,
    AnomalyResponse,
    AnomalyBatchRequest,
    AnomalyBatchResponse,
)

from src.api.services.anomaly_service import (
    predict_anomaly,
    predict_anomaly_batch,
    validate_prediction,
)

from src.api.services.model_registry import (
    ModelUnavailableError,
)


SINGLE = "/api/v1/anomaly/predict"
BATCH = "/api/v1/anomaly/predict/batch"

THRESHOLD = 0.5355093104846681
MEDIUM = 0.5742872428964421
HIGH = 0.5816079030106531


@pytest.fixture
def payload():
    current = date(2026, 1, 1)

    return {
        "request_date": current.isoformat(),
        "total_requests": 12000,
        "history": [
            {
                "request_date": (
                    current - timedelta(days=28 - index)
                ).isoformat(),
                "total_requests": 9000 + 25 * index,
            }
            for index in range(28)
        ],
    }


def make_prediction(record, score=0.55):
    count = record["total_requests"]

    if score >= HIGH:
        severity, rank = "high", 3
    elif score >= MEDIUM:
        severity, rank = "medium", 2
    elif score >= THRESHOLD:
        severity, rank = "low", 1
    else:
        severity, rank = "normal", 0

    counts = [
        item["total_requests"]
        for item in record["history"]
    ]

    mean28 = float(np.mean(counts))
    mean14 = float(np.mean(counts[-14:]))
    std28 = float(np.std(counts, ddof=1))
    std14 = float(np.std(counts[-14:], ddof=1))

    benchmark = abs(count - mean14) / std14

    return {
        "request_date": record["request_date"],
        "total_requests": count,
        "history_days": 28,
        "rolling_mean_7": float(np.mean(counts[-7:])),
        "rolling_mean_14": mean14,
        "rolling_mean_28": mean28,
        "rolling_std_28": std28,
        "deviation_28": count - mean28,
        "direction": (
            "above_reference"
            if count > mean28
            else "below_reference"
            if count < mean28
            else "at_reference"
        ),
        "benchmark_score": benchmark,
        "anomaly_score": score,
        "threshold": THRESHOLD,
        "threshold_margin": score - THRESHOLD,
        "is_anomaly": rank > 0,
        "severity": severity,
        "severity_rank": rank,
        "benchmark_detector": "rolling_deviation_14",
        "benchmark_threshold": 2.0,
        "benchmark_is_anomaly": benchmark >= 2.0,
        "detector": "isolation_forest",
        "artifact_version": "1.0.0",
        "severity_provisional": True,
        "production_ready": False,
        "warning": "Research model only. Provisional anomaly alert.",
    }


class FakeEngine:

    def __init__(self):
        self.calls = 0

    def predict_one(self, record):
        self.calls += 1
        return make_prediction(record)

    def predict_batch(self, records):
        self.calls += 1

        return pd.DataFrame([
            make_prediction(record)
            for record in records
        ])


class FakeRegistry:

    def __init__(self, engine):
        self.engine = engine

    def get(self, name):
        assert name == "anomaly"

        if self.engine is None:
            raise ModelUnavailableError(
                "PRIVATE_TEST_SENTINEL"
            )

        return self.engine


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine):
    application = create_app()

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(engine)

    test_client = TestClient(application)

    try:
        yield test_client
    finally:
        test_client.close()


def test_single_service(payload, engine):
    result = predict_anomaly(
        AnomalyRequest.model_validate(payload),
        engine
    )

    assert result.total_requests == 12000
    assert result.anomaly_score == 0.55
    assert result.severity == "low"
    assert engine.calls == 1


def test_batch_service(payload, engine):
    request = AnomalyBatchRequest(
        records=[
            AnomalyRequest.model_validate(payload)
        ]
    )

    result = predict_anomaly_batch(request, engine)

    assert len(result.predictions) == 1
    assert engine.calls == 1


def test_single_endpoint(client, payload):
    response = client.post(SINGLE, json=payload)

    assert response.status_code == 200

    AnomalyResponse.model_validate(response.json())


def test_batch_endpoint(client, payload):
    response = client.post(
        BATCH,
        json={"records": [payload, payload]}
    )

    assert response.status_code == 200

    result = AnomalyBatchResponse.model_validate(
        response.json()
    )

    assert len(result.predictions) == 2


def test_research_flags(client, payload):
    result = client.post(SINGLE, json=payload).json()

    assert result["production_ready"] is False
    assert result["severity_provisional"] is True
    assert result["artifact_version"] == "1.0.0"
    assert result["warning"]


@pytest.mark.parametrize(
    "score,severity,rank",
    [
        (np.nextafter(THRESHOLD, -np.inf), "normal", 0),
        (THRESHOLD, "low", 1),
        (np.nextafter(MEDIUM, -np.inf), "low", 1),
        (MEDIUM, "medium", 2),
        (np.nextafter(HIGH, -np.inf), "medium", 2),
        (HIGH, "high", 3),
    ]
)
def test_threshold_boundaries(payload, score, severity, rank):
    result = validate_prediction(
        make_prediction(payload, float(score)),
        payload
    )

    assert result.severity == severity
    assert result.severity_rank == rank
    assert result.is_anomaly == (rank > 0)


@pytest.mark.parametrize("size", [1, 10, 25, 50, 100])
def test_supported_batch_sizes(client, payload, size):
    response = client.post(
        BATCH,
        json={"records": [payload] * size}
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == size


@pytest.mark.parametrize("size", [0, 101])
def test_invalid_batch_sizes(client, payload, size):
    response = client.post(
        BATCH,
        json={"records": [payload] * size}
    )

    assert response.status_code == 422


def test_batch_order(client, payload):
    records = [
        {**deepcopy(payload), "total_requests": count}
        for count in [9500, 12000, 6000]
    ]

    response = client.post(
        BATCH,
        json={"records": records}
    )

    assert response.status_code == 200

    assert [
        item["total_requests"]
        for item in response.json()["predictions"]
    ] == [9500, 12000, 6000]


@pytest.mark.parametrize(
    "field",
    ["request_date", "total_requests", "history"]
)
def test_missing_required_fields(client, payload, field):
    payload.pop(field)

    assert client.post(
        SINGLE, json=payload
    ).status_code == 422


@pytest.mark.parametrize(
    "count",
    [-1, True, 1.5, "12000", None]
)
def test_invalid_current_counts(client, payload, count):
    payload["total_requests"] = count

    assert client.post(
        SINGLE, json=payload
    ).status_code == 422


@pytest.mark.parametrize(
    "value",
    ["01/01/2026", "2026-02-30", "2026-01-01T00:00:00"]
)
def test_invalid_dates(client, payload, value):
    payload["request_date"] = value

    assert client.post(
        SINGLE, json=payload
    ).status_code == 422


@pytest.mark.parametrize("length", [0, 27, 29])
def test_invalid_history_length(client, payload, length):
    payload["history"] = (
        payload["history"] + payload["history"]
    )[:length]

    assert client.post(
        SINGLE, json=payload
    ).status_code == 422


@pytest.mark.parametrize(
    "scenario",
    ["duplicate", "descending", "gap", "misaligned"]
)
def test_invalid_history_relationship(
    client, payload, engine, scenario
):
    if scenario == "duplicate":
        payload["history"][0]["request_date"] = (
            payload["history"][1]["request_date"]
        )

    elif scenario == "descending":
        payload["history"].reverse()

    elif scenario == "gap":
        payload["history"][0]["request_date"] = "2025-12-01"

    else:
        payload["request_date"] = "2026-01-02"

    assert client.post(
        SINGLE, json=payload
    ).status_code == 422

    assert engine.calls == 0


@pytest.mark.parametrize("count", [-1, False, "9000", 1.5])
def test_invalid_historical_counts(client, payload, count):
    payload["history"][0]["total_requests"] = count

    assert client.post(
        SINGLE, json=payload
    ).status_code == 422


@pytest.mark.parametrize("location", ["request", "history"])
def test_unknown_fields(client, payload, location):
    if location == "request":
        payload["threshold"] = 0.9
    else:
        payload["history"][0]["unexpected"] = 1

    assert client.post(
        SINGLE, json=payload
    ).status_code == 422


def test_atomic_schema_rejection(client, payload, engine):
    invalid = deepcopy(payload)
    invalid["total_requests"] = -1

    response = client.post(
        BATCH,
        json={"records": [payload, invalid]}
    )

    assert response.status_code == 422
    assert "predictions" not in response.json()
    assert engine.calls == 0


def test_atomic_temporal_rejection(client, payload, engine):
    invalid = deepcopy(payload)
    invalid["request_date"] = "2026-01-02"

    response = client.post(
        BATCH,
        json={"records": [payload, invalid]}
    )

    assert response.status_code == 422
    assert "predictions" not in response.json()
    assert engine.calls == 0


def test_runtime_batch_limit(payload, engine):
    application = create_app(
        APISettings(max_batch_size=2)
    )

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(engine)

    client = TestClient(application)

    try:
        response = client.post(
            BATCH,
            json={"records": [payload] * 3}
        )

        assert response.status_code == 422
        assert engine.calls == 0

    finally:
        client.close()


@pytest.mark.parametrize("endpoint", [SINGLE, BATCH])
def test_wrong_method(client, endpoint):
    assert client.get(endpoint).status_code == 405


@pytest.mark.parametrize("endpoint", [SINGLE, BATCH])
def test_missing_body(client, endpoint):
    assert client.post(endpoint).status_code == 422


@pytest.mark.parametrize("endpoint", [SINGLE, BATCH])
def test_malformed_json(client, endpoint):
    response = client.post(
        endpoint,
        content="{invalid",
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


@pytest.mark.parametrize("endpoint", [SINGLE, BATCH])
def test_unavailable_model(payload, endpoint):
    application = create_app()

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(None)

    body = (
        payload if endpoint == SINGLE
        else {"records": [payload]}
    )

    client = TestClient(application)

    try:
        response = client.post(endpoint, json=body)

        assert response.status_code == 503
        assert "PRIVATE_TEST_SENTINEL" not in response.text

    finally:
        client.close()


@pytest.mark.parametrize("endpoint", [SINGLE, BATCH])
@pytest.mark.parametrize(
    "exception,status",
    [(ValueError, 422), (RuntimeError, 500)]
)
def test_inference_failures(
    payload, endpoint, exception, status
):
    class FailingEngine:

        def predict_one(self, record):
            raise exception("PRIVATE_TEST_SENTINEL")

        def predict_batch(self, records):
            raise exception("PRIVATE_TEST_SENTINEL")

    application = create_app()

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(FailingEngine())

    body = (
        payload if endpoint == SINGLE
        else {"records": [payload]}
    )

    client = TestClient(application)

    try:
        response = client.post(endpoint, json=body)

        assert response.status_code == status
        assert "PRIVATE_TEST_SENTINEL" not in response.text

    finally:
        client.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("request_date", "2026-01-02"),
        ("total_requests", 100),
        ("threshold", 0.9),
        ("anomaly_score", float("nan")),
        ("anomaly_score", float("inf")),
        ("is_anomaly", False),
        ("severity", "high"),
        ("severity_rank", 3),
        ("threshold_margin", 0.9),
        ("production_ready", True),
        ("severity_provisional", False),
        ("artifact_version", "2.0.0"),
        ("benchmark_threshold", 3.0),
    ]
)
def test_invalid_model_outputs(payload, field, value):
    result = make_prediction(payload)
    result[field] = value

    with pytest.raises(RuntimeError):
        validate_prediction(result, payload)


def test_invalid_model_output_http(payload):
    class InvalidEngine:

        def predict_one(self, record):
            result = make_prediction(record)
            result["threshold"] = 0.9
            return result

    application = create_app()

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(InvalidEngine())

    client = TestClient(application)

    try:
        assert client.post(
            SINGLE, json=payload
        ).status_code == 500

    finally:
        client.close()


def test_batch_length_mismatch(payload):
    class InvalidBatchEngine:

        def predict_batch(self, records):
            return []

    request = AnomalyBatchRequest.model_validate(
        {"records": [payload]}
    )

    with pytest.raises(RuntimeError):
        predict_anomaly_batch(
            request,
            InvalidBatchEngine()
        )


def test_engine_reuse(client, payload, engine):
    first = client.post(SINGLE, json=payload)
    second = client.post(SINGLE, json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert engine.calls == 2


def test_openapi_contract():
    document = create_app().openapi()

    for endpoint in [SINGLE, BATCH]:
        operation = document["paths"][endpoint]["post"]

        assert "requestBody" in operation

        assert {
            "200", "422", "500", "503"
        }.issubset(operation["responses"])


@pytest.fixture(scope="module")
def actual_client():
    with TestClient(create_app()) as client:
        yield client


@pytest.mark.parametrize("count", [0, 6000, 9500, 12000, 100000])
def test_actual_single_parity(actual_client, payload, count):
    payload["total_requests"] = count

    engine = actual_client.app.state.model_registry.get(
        "anomaly"
    )

    reference = AnomalyResponse.model_validate(
        engine.predict_one(payload)
    ).model_dump(mode="json")

    response = actual_client.post(
        SINGLE,
        json=payload
    )

    assert response.status_code == 200

    actual = response.json()

    assert set(actual) == set(reference)

    for field, value in reference.items():
        if isinstance(value, float):
            assert actual[field] == pytest.approx(
                value, rel=0, abs=1e-8
            )
        else:
            assert actual[field] == value


def test_actual_batch_parity(actual_client, payload):
    records = [
        {**deepcopy(payload), "total_requests": count}
        for count in [9500, 12000, 6000]
    ]

    response = actual_client.post(
        BATCH,
        json={"records": records}
    )

    assert response.status_code == 200

    predictions = response.json()["predictions"]

    assert len(predictions) == 3

    for record, prediction in zip(records, predictions):
        single = actual_client.post(
            SINGLE, json=record
        )

        assert single.status_code == 200

        for field, value in single.json().items():
            if isinstance(value, float):
                assert prediction[field] == pytest.approx(
                    value, rel=0, abs=1e-8
                )
            else:
                assert prediction[field] == value


@pytest.mark.parametrize("scenario", ["constant", "zero_lag"])
def test_actual_undefined_features(
    actual_client, payload, scenario
):
    if scenario == "constant":
        for record in payload["history"]:
            record["total_requests"] = 9000
    else:
        payload["history"][-7]["total_requests"] = 0

    response = actual_client.post(
        SINGLE, json=payload
    )

    assert response.status_code == 422


def test_actual_atomic_batch_rejection(actual_client, payload):
    invalid = deepcopy(payload)

    for record in invalid["history"]:
        record["total_requests"] = 9000

    response = actual_client.post(
        BATCH,
        json={"records": [payload, invalid]}
    )

    assert response.status_code == 422
    assert "predictions" not in response.json()
