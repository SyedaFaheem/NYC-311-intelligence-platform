"""Resolution prediction API service."""

import math
from threading import RLock

import pandas as pd

from src.api.schemas.resolution import (
    ResolutionRequest,
    ResolutionResponse,
    ResolutionBatchRequest,
    ResolutionBatchResponse,
)

from src.models.resolution_inference import (
    ResolutionPredictor,
)


_RESOLUTION_INFERENCE_LOCK = RLock()


def validate_resolution_output(
    result,
    expected_estimator,
):
    """Validate an internal inference result."""

    try:
        response = ResolutionResponse.model_validate(
            result
        )

        if response.estimator != expected_estimator:
            raise RuntimeError(
                "Unexpected resolution estimator."
            )

        if response.production_ready is not False:
            raise RuntimeError(
                "Unexpected production readiness."
            )

        if not math.isclose(
            response.predicted_resolution_days,
            response.predicted_resolution_hours / 24,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise RuntimeError(
                "Inconsistent resolution duration units."
            )

        return response

    except Exception as exc:
        raise RuntimeError(
            "Invalid resolution inference output."
        ) from exc


def predict_resolution(
    request: ResolutionRequest,
    engine: ResolutionPredictor,
) -> ResolutionResponse:
    """Predict administrative closure duration."""

    record = request.model_dump(
        mode="json",
        exclude={"estimator"},
        exclude_none=True,
    )

    with _RESOLUTION_INFERENCE_LOCK:
        result = engine.predict_one(
            record,
            estimator=request.estimator,
        )

    return validate_resolution_output(
        result,
        request.estimator,
    )


def predict_resolution_batch(
    request: ResolutionBatchRequest,
    engine: ResolutionPredictor,
) -> ResolutionBatchResponse:
    """Predict closure durations for a complete batch."""

    records = [
        record.model_dump(
            mode="json",
            exclude_none=True,
        )
        for record in request.records
    ]

    with _RESOLUTION_INFERENCE_LOCK:
        results = engine.predict_batch(
            records,
            estimator=request.estimator,
        )

    if isinstance(results, pd.DataFrame):
        results = results.to_dict(orient="records")

    if not isinstance(results, list):
        raise RuntimeError(
            "Unexpected resolution batch output type."
        )

    if len(results) != len(records):
        raise RuntimeError(
            "Resolution batch output length mismatch."
        )

    predictions = [
        validate_resolution_output(
            result,
            request.estimator,
        )
        for result in results
    ]

    return ResolutionBatchResponse(
        predictions=predictions
    )
