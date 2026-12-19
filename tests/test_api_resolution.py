"""Automated resolution API tests."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.config import get_settings

from src.api.services.model_registry import ModelRegistry

from src.api.schemas.resolution import (
    ResolutionRequest,
    ResolutionBatchRequest,
    ResolutionResponse,
    ResolutionBatchResponse,
)

from src.api.services.resolution_service import (
    predict_resolution,
    predict_resolution_batch,
)

from src.models.resolution_inference import (
    ResolutionPredictor,
)


SINGLE = "/api/v1/resolution/predict"
BATCH = "/api/v1/resolution/predict/batch"

ESTIMATORS = [
    "complaint_median",
    "agency_median",
    "global_median",
    "global_mean",
    "xgboost",
]

RECORD = {
    "created_date": "2026-01-01T22:00:00",
    "agency": "NYPD",
    "complaint_type": "NOISE - RESIDENTIAL",
    "incident_zip": "10452",
}


class FakeResolutionEngine:

    def __init__(self):
        self.calls = 0

    def predict_one(
        self,
        record,
        estimator="complaint_median",
    ):
        self.calls += 1

        hours = (
            24.0 if record["agency"] == "HPD"
            else 2.0
        )

        return {
            "predicted_resolution_hours": hours,
            "predicted_resolution_days": hours / 24,
            "estimator": estimator,
            "fallback_used": False,
            "artifact_version": "1.0.0",
            "production_ready": False,
            "warning": "Research model only.",
        }

    def predict_batch(
        self,
        records,
        estimator="complaint_median",
    ):
        return [
            self.predict_one(record, estimator)
            for record in records
        ]


def build_app(engine, settings=None):

    app = create_app(settings=settings)

    app.state.registry_factory = lambda: ModelRegistry(
        loaders={
            "forecasting": lambda: object(),
            "resolution": lambda: engine,
            "anomaly": lambda: object(),
        }
    )

    return app


@pytest.fixture
def engine():
    return FakeResolutionEngine()


@pytest.fixture
def client(engine):
    with TestClient(build_app(engine)) as client:
        yield client


def test_single_service(engine):

    result = predict_resolution(
        ResolutionRequest(**RECORD),
        engine,
    )

    assert result.predicted_resolution_hours == 2.0
    assert result.estimator == "complaint_median"


def test_batch_service(engine):

    result = predict_resolution_batch(
        ResolutionBatchRequest(
            records=[
                RECORD,
                {**RECORD, "agency": "HPD"},
            ]
        ),
        engine,
    )

    assert [
        item.predicted_resolution_hours
        for item in result.predictions
    ] == [2.0, 24.0]


def test_default_estimator(client):

    response = client.post(SINGLE, json=RECORD)

    assert response.status_code == 200

    assert response.json()["estimator"] == (
        "complaint_median"
    )


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_single_estimators(client, estimator):

    response = client.post(
        SINGLE,
        json={**RECORD, "estimator": estimator},
    )

    assert response.status_code == 200
    assert response.json()["estimator"] == estimator


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_batch_estimators(client, estimator):

    response = client.post(
        BATCH,
        json={
            "records": [RECORD, RECORD],
            "estimator": estimator,
        },
    )

    assert response.status_code == 200

    assert all(
        item["estimator"] == estimator
        for item in response.json()["predictions"]
    )


def test_single_response_schema(client):

    response = client.post(SINGLE, json=RECORD)

    assert response.status_code == 200

    result = ResolutionResponse.model_validate(
        response.json()
    )

    assert result.production_ready is False
    assert result.warning


def test_batch_response_schema(client):

    response = client.post(
        BATCH,
        json={"records": [RECORD]},
    )

    assert response.status_code == 200

    result = ResolutionBatchResponse.model_validate(
        response.json()
    )

    assert len(result.predictions) == 1


def test_batch_order(client):

    response = client.post(
        BATCH,
        json={
            "records": [
                RECORD,
                {**RECORD, "agency": "HPD"},
                RECORD,
            ]
        },
    )

    assert response.status_code == 200

    assert [
        item["predicted_resolution_hours"]
        for item in response.json()["predictions"]
    ] == [2.0, 24.0, 2.0]


@pytest.mark.parametrize("size", [1, 10, 25, 50, 100])
def test_supported_batch_sizes(client, size):

    response = client.post(
        BATCH,
        json={"records": [RECORD] * size},
    )

    assert response.status_code == 200

    assert len(
        response.json()["predictions"]
    ) == size


@pytest.mark.parametrize("size", [0, 101])
def test_invalid_batch_sizes(client, size):

    response = client.post(
        BATCH,
        json={"records": [RECORD] * size},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "field",
    ["created_date", "agency", "complaint_type"],
)
def test_missing_required_fields(client, field):

    record = deepcopy(RECORD)
    record.pop(field)

    assert client.post(
        SINGLE, json=record
    ).status_code == 422


@pytest.mark.parametrize(
    "field,value",
    [
        ("agency", ""),
        ("agency", "   "),
        ("agency", None),
        ("complaint_type", 123),
        ("created_date", 12345),
        ("incident_zip", 10452),
        ("latitude", "40.83"),
        ("longitude", True),
        ("estimator", "unsupported"),
        ("estimator", None),
        ("status", "Closed"),
        ("closed_date", "2026-01-02"),
        ("resolution_hours", 10),
    ],
)
def test_invalid_single_fields(client, field, value):

    response = client.post(
        SINGLE,
        json={**RECORD, field: value},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"records": None},
        {"records": RECORD},
        {"records": [123]},
        {
            "records": [RECORD],
            "estimator": "unsupported",
        },
        {
            "records": [{
                **RECORD,
                "estimator": "xgboost",
            }]
        },
        {
            "records": [RECORD],
            "unknown": True,
        },
    ],
)
def test_invalid_batch_fields(client, payload):

    assert client.post(
        BATCH, json=payload
    ).status_code == 422


def test_atomic_schema_rejection(client, engine):

    response = client.post(
        BATCH,
        json={
            "records": [
                RECORD,
                {"agency": "NYPD"},
            ]
        },
    )

    assert response.status_code == 422
    assert engine.calls == 0
    assert "predictions" not in response.json()


def test_runtime_batch_limit(engine):

    settings = get_settings().model_copy(
        update={"max_batch_size": 2}
    )

    with TestClient(
        build_app(engine, settings=settings)
    ) as client:

        response = client.post(
            BATCH,
            json={"records": [RECORD] * 3},
        )

        assert response.status_code == 422
        assert engine.calls == 0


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
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("endpoint", [SINGLE, BATCH])
def test_unavailable_model(endpoint):

    def fail():
        raise RuntimeError("Private loader detail")

    app = create_app()

    app.state.registry_factory = lambda: ModelRegistry(
        loaders={
            "forecasting": lambda: object(),
            "resolution": fail,
            "anomaly": lambda: object(),
        }
    )

    payload = (
        RECORD if endpoint == SINGLE
        else {"records": [RECORD]}
    )

    with TestClient(app) as client:

        response = client.post(endpoint, json=payload)

        assert response.status_code == 503
        assert "Private loader detail" not in response.text


class FailingEngine(FakeResolutionEngine):

    def __init__(self, exception):
        self.exception = exception

    def predict_one(self, *args, **kwargs):
        raise self.exception

    def predict_batch(self, *args, **kwargs):
        raise self.exception


@pytest.mark.parametrize("endpoint", [SINGLE, BATCH])
@pytest.mark.parametrize(
    "exception,status",
    [
        (ValueError("Private input detail"), 422),
        (RuntimeError("Private internal detail"), 500),
    ],
)
def test_inference_failures(endpoint, exception, status):

    payload = (
        RECORD if endpoint == SINGLE
        else {"records": [RECORD]}
    )

    with TestClient(
        build_app(FailingEngine(exception))
    ) as client:

        response = client.post(endpoint, json=payload)

        assert response.status_code == status
        assert "Private" not in response.text


@pytest.mark.parametrize(
    "field,value",
    [
        ("predicted_resolution_hours", -1),
        ("predicted_resolution_hours", float("nan")),
        ("predicted_resolution_hours", float("inf")),
        ("predicted_resolution_days", 1000),
        ("production_ready", True),
        ("estimator", "xgboost"),
    ],
)
def test_invalid_model_outputs(field, value):

    class InvalidEngine(FakeResolutionEngine):

        def predict_one(self, *args, **kwargs):

            result = super().predict_one(
                *args, **kwargs
            )

            result[field] = value

            return result

    with TestClient(
        build_app(InvalidEngine())
    ) as client:

        response = client.post(SINGLE, json=RECORD)

        assert response.status_code == 500


def test_batch_length_mismatch():

    class InvalidBatchEngine(FakeResolutionEngine):

        def predict_batch(self, *args, **kwargs):
            return []

    with TestClient(
        build_app(InvalidBatchEngine())
    ) as client:

        response = client.post(
            BATCH,
            json={"records": [RECORD]},
        )

        assert response.status_code == 500


def test_engine_reuse(client, engine):

    registry = client.app.state.model_registry

    for _ in range(3):

        response = client.post(SINGLE, json=RECORD)

        assert response.status_code == 200
        assert registry.get("resolution") is engine

    assert registry.model_status(
        "resolution"
    )["load_attempts"] == 1


def test_openapi_contract():

    document = create_app().openapi()

    for endpoint in [SINGLE, BATCH]:

        operation = document["paths"][endpoint]["post"]

        assert "requestBody" in operation

        assert {
            "200", "422", "500", "503"
        }.issubset(operation["responses"])


@pytest.fixture(scope="module")
def actual_engine():
    return ResolutionPredictor()


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_actual_single_parity(actual_engine, estimator):

    reference = actual_engine.predict_one(
        RECORD,
        estimator=estimator,
    )

    with TestClient(
        build_app(actual_engine)
    ) as client:

        response = client.post(
            SINGLE,
            json={**RECORD, "estimator": estimator},
        )

        assert response.status_code == 200
        assert response.json() == reference


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_actual_batch_parity(actual_engine, estimator):

    records = [
        RECORD,
        {
            **RECORD,
            "agency": "HPD",
            "complaint_type": "HEAT/HOT WATER",
        },
    ]

    with TestClient(
        build_app(actual_engine)
    ) as client:

        response = client.post(
            BATCH,
            json={
                "records": records,
                "estimator": estimator,
            },
        )

        assert response.status_code == 200

        predictions = response.json()["predictions"]

        assert len(predictions) == len(records)

        for record, result in zip(records, predictions):

            expected = actual_engine.predict_one(
                record,
                estimator=estimator,
            )

            assert result[
                "predicted_resolution_hours"
            ] == pytest.approx(
                expected["predicted_resolution_hours"],
                abs=1e-6,
                rel=0,
            )

            assert result["estimator"] == estimator

            assert result["fallback_used"] == (
                expected["fallback_used"]
            )


@pytest.mark.parametrize(
    "timestamp",
    ["invalid", "2026-02-30T12:00:00"],
)
def test_actual_invalid_timestamp(actual_engine, timestamp):

    with TestClient(
        build_app(actual_engine)
    ) as client:

        response = client.post(
            SINGLE,
            json={**RECORD, "created_date": timestamp},
        )

        assert response.status_code == 422


def test_actual_atomic_batch_rejection(actual_engine):

    with TestClient(
        build_app(actual_engine)
    ) as client:

        response = client.post(
            BATCH,
            json={
                "records": [
                    RECORD,
                    {
                        **RECORD,
                        "created_date": "invalid",
                    },
                ]
            },
        )

        assert response.status_code == 422
        assert "predictions" not in response.json()
