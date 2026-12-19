"""Automated tests for the demand forecasting API."""

from copy import deepcopy
from datetime import date, timedelta

import numpy as np
import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.dependencies import get_model_registry
from src.api.schemas.forecast import (
    ForecastRequest,
    ForecastResponse,
)
from src.api.services.forecast_service import (
    predict_forecast,
)
from src.api.services.model_registry import (
    ModelUnavailableError,
)


ENDPOINT = "/api/v1/forecast/predict"
EXPECTED_PREDICTION = 9231.5947265625


class FakeForecastEngine:

    def __init__(self):

        self.calls = 0

    def predict_next_day(self, history):

        self.calls += 1

        forecast_date = (
            date.fromisoformat(
                str(history.iloc[-1]["request_date"])
            )
            + timedelta(days=1)
        )

        return {
            "forecast_date": forecast_date.isoformat(),
            "model_version": "1.0.0",
            "forecast_horizon_days": 1,
            "predicted_demand": EXPECTED_PREDICTION,
        }


class FakeRegistry:

    def __init__(self, engine):

        self.engine = engine

    def get(self, name):

        assert name == "forecasting"

        if self.engine is None:

            raise ModelUnavailableError(
                "Private initialization details"
            )

        return self.engine


@pytest.fixture
def payload():

    forecast_date = date(2026, 1, 1)

    return {
        "forecast_date": forecast_date.isoformat(),
        "historical_daily_counts": [
            {
                "request_date": (
                    forecast_date
                    - timedelta(days=28 - index)
                ).isoformat(),
                "total_requests": 9000 + index * 25,
            }
            for index in range(28)
        ],
    }


@pytest.fixture
def engine():

    return FakeForecastEngine()


@pytest.fixture
def client(engine):

    application = create_app()

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(engine)

    # The dependency is overridden, so these isolated
    # HTTP tests do not require the actual lifespan.
    test_client = TestClient(application)
    try:
        yield test_client
    finally:
        test_client.close()

    application.dependency_overrides.clear()


def test_forecast_service(payload, engine):

    request = ForecastRequest.model_validate(payload)

    response = predict_forecast(request, engine)

    assert isinstance(response, ForecastResponse)

    assert response.predicted_daily_requests == (
        EXPECTED_PREDICTION
    )

    assert response.forecast_horizon == 1

    assert engine.calls == 1


def test_forecast_endpoint(client, payload):

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    body = response.json()

    assert body["predicted_daily_requests"] == (
        EXPECTED_PREDICTION
    )

    assert body["forecast_date"] == "2026-01-01"


def test_response_schema(client, payload):

    response = client.post(ENDPOINT, json=payload)

    ForecastResponse.model_validate(response.json())


def test_research_boundaries(client, payload):

    body = client.post(
        ENDPOINT,
        json=payload
    ).json()

    assert body["production_ready"] is False
    assert body["artifact_version"] == "1.0.0"
    assert body["forecast_horizon"] == 1
    assert body["warning"]


@pytest.mark.parametrize("history_days", [28, 35, 60, 90])
def test_supported_history_lengths(
    client,
    payload,
    history_days,
):

    forecast_date = date.fromisoformat(
        payload["forecast_date"]
    )

    payload["historical_daily_counts"] = [
        {
            "request_date": (
                forecast_date
                - timedelta(days=history_days - index)
            ).isoformat(),
            "total_requests": 9000 + index * 25,
        }
        for index in range(history_days)
    ]

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 200


@pytest.mark.parametrize(
    "invalid_count",
    [-1, True, 9000.5, "9000", None],
)
def test_invalid_counts(
    client,
    payload,
    engine,
    invalid_count,
):

    payload["historical_daily_counts"][0][
        "total_requests"
    ] = invalid_count

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422

    assert engine.calls == 0


@pytest.mark.parametrize(
    "field",
    ["forecast_date", "historical_daily_counts"],
)
def test_missing_fields(client, payload, field):

    payload.pop(field)

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


@pytest.mark.parametrize("length", [0, 1, 27])
def test_insufficient_history(client, payload, length):

    payload["historical_daily_counts"] = (
        payload["historical_daily_counts"][:length]
    )

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_duplicate_dates(client, payload):

    history = payload["historical_daily_counts"]

    history[1]["request_date"] = (
        history[0]["request_date"]
    )

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_descending_history(client, payload):

    payload["historical_daily_counts"].reverse()

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_history_gap(client, payload):

    payload["historical_daily_counts"][0][
        "request_date"
    ] = "2025-12-03"

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_forecast_date_mismatch(client, payload):

    payload["forecast_date"] = "2026-01-02"

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_ambiguous_date(client, payload):

    payload["forecast_date"] = "01/01/2026"

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_unknown_request_field(client, payload):

    payload["unknown"] = "unexpected"

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_unknown_observation_field(client, payload):

    payload["historical_daily_counts"][0]["unknown"] = 1

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_unsupported_horizon(client, payload):

    payload["forecast_horizon"] = 7

    assert client.post(
        ENDPOINT,
        json=payload
    ).status_code == 422


def test_wrong_method(client):

    assert client.get(ENDPOINT).status_code == 405


def test_missing_body(client):

    assert client.post(ENDPOINT).status_code == 422


def test_malformed_json(client):

    response = client.post(
        ENDPOINT,
        content='{"forecast_date":',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_unavailable_model(payload):

    application = create_app()

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(None)

    with TestClient(application) as client:

        response = client.post(
            ENDPOINT,
            json=payload
        )

    assert response.status_code == 503

    assert "Private initialization details" not in (
        response.text
    )


@pytest.mark.parametrize(
    "exception, expected_status",
    [
        (ValueError("Private input details"), 422),
        (RuntimeError("Private model details"), 500),
    ],
)
def test_inference_failures(
    payload,
    exception,
    expected_status,
):

    class FailingEngine:

        def predict_next_day(self, history):

            raise exception

    application = create_app()

    application.dependency_overrides[
        get_model_registry
    ] = lambda: FakeRegistry(FailingEngine())

    with TestClient(application) as client:

        response = client.post(
            ENDPOINT,
            json=payload
        )

    assert response.status_code == expected_status

    assert str(exception) not in response.text


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("forecast_date", "2026-01-02"),
        ("forecast_horizon_days", 7),
        ("predicted_demand", -1),
        ("predicted_demand", float("nan")),
        ("predicted_demand", float("inf")),
    ],
)
def test_invalid_model_outputs(
    payload,
    field,
    invalid_value,
):

    class InvalidEngine(FakeForecastEngine):

        def predict_next_day(self, history):

            result = super().predict_next_day(history)

            result[field] = invalid_value

            return result

    request = ForecastRequest.model_validate(payload)

    with pytest.raises(RuntimeError):

        predict_forecast(
            request,
            InvalidEngine()
        )


def test_repeated_requests(client, payload, engine):

    first = client.post(
        ENDPOINT,
        json=payload
    )

    second = client.post(
        ENDPOINT,
        json=payload
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    assert engine.calls == 2


def test_openapi_contract():

    application = create_app()

    document = application.openapi()

    operation = document["paths"][ENDPOINT]["post"]

    assert "requestBody" in operation

    assert {
        "200", "422", "500", "503"
    }.issubset(operation["responses"])


def test_actual_model_parity(payload):

    application = create_app()

    with TestClient(application) as client:

        registry = application.state.model_registry

        initial_engine = registry.get("forecasting")

        response = client.post(
            ENDPOINT,
            json=payload
        )

        assert response.status_code == 200

        assert registry.get("forecasting") is initial_engine

    assert np.isclose(
        response.json()["predicted_daily_requests"],
        EXPECTED_PREDICTION,
        atol=0.001,
        rtol=0,
    )
