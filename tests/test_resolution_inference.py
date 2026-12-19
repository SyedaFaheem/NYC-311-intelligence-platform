"""Automated tests for the resolution inference pipeline."""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.resolution_inference import ResolutionPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = PROJECT_ROOT / "models" / "resolution"

PREDICTION_TOLERANCE = 1e-4
FEATURE_TOLERANCE = 1e-5

ESTIMATORS = (
    "xgboost",
    "complaint_median",
    "agency_median",
    "global_median",
    "global_mean",
)

EXPECTED_ARTIFACTS = (
    "xgboost_resolution.json",
    "resolution_preprocessor.joblib",
    "resolution_baselines.json",
    "resolution_feature_schema.json",
    "resolution_model_metadata.json",
    "resolution_artifact_manifest.json",
)

RESPONSE_FIELDS = {
    "predicted_resolution_hours",
    "predicted_resolution_days",
    "estimator",
    "fallback_used",
    "production_ready",
    "artifact_version",
    "warning",
}


@pytest.fixture(scope="session")
def predictor():
    """Load the persisted inference component once."""

    return ResolutionPredictor()


@pytest.fixture
def valid_request():
    """Return an independent representative 311 request."""

    return {
        "created_date": "2026-01-01T22:00:00",
        "agency": "NYPD",
        "complaint_type": "NOISE - RESIDENTIAL",
        "descriptor": "BANGING/POUNDING",
        "location_type": "RESIDENTIAL BUILDING/HOUSE",
        "incident_zip": "10452",
        "borough": "BRONX",
        "city": "BRONX",
        "open_data_channel_type": "ONLINE",
        "latitude": 40.83453,
        "longitude": -73.920826,
    }


def prepare_one(predictor, request):
    """Prepare one request and return its feature row."""

    features = predictor.prepare_features([request])

    assert isinstance(features, pd.DataFrame)
    assert len(features) == 1

    return features.iloc[0]


def assert_prediction_contract(result, estimator):
    """Validate the common prediction response contract."""

    assert isinstance(result, dict)

    assert RESPONSE_FIELDS.issubset(result)

    hours = result["predicted_resolution_hours"]
    days = result["predicted_resolution_days"]

    assert math.isfinite(hours)
    assert math.isfinite(days)

    assert hours >= 0
    assert days >= 0

    assert days == pytest.approx(
        hours / 24,
        abs=PREDICTION_TOLERANCE
    )

    assert result["estimator"] == estimator

    assert isinstance(result["fallback_used"], bool)

    assert result["production_ready"] is False

    assert result["artifact_version"] == "1.0.0"

    assert isinstance(result["warning"], str)
    assert result["warning"].strip()

    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------
# 1. Artifact availability and predictor initialization
# ---------------------------------------------------------


@pytest.mark.parametrize("filename", EXPECTED_ARTIFACTS)
def test_required_artifact_exists(filename):

    path = ARTIFACT_DIR / filename

    assert path.is_file()
    assert path.stat().st_size > 0


def test_predictor_initialization(predictor):

    assert isinstance(predictor, ResolutionPredictor)


def test_default_estimator(predictor, valid_request):

    result = predictor.predict_one(valid_request)

    assert_prediction_contract(
        result,
        "complaint_median"
    )


# ---------------------------------------------------------
# 2. Prediction contract
# ---------------------------------------------------------


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_prediction_contract(
    predictor,
    valid_request,
    estimator
):

    result = predictor.predict_one(
        valid_request,
        estimator=estimator
    )

    assert_prediction_contract(result, estimator)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_prediction_determinism(
    predictor,
    valid_request,
    estimator
):

    first = predictor.predict_one(
        valid_request,
        estimator=estimator
    )

    second = predictor.predict_one(
        valid_request,
        estimator=estimator
    )

    assert first["predicted_resolution_hours"] == pytest.approx(
        second["predicted_resolution_hours"],
        abs=PREDICTION_TOLERANCE
    )


# ---------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------


def test_original_feature_count(predictor, valid_request):

    features = predictor.prepare_features([valid_request])

    assert features.shape == (1, 23)


def test_category_normalization(predictor, valid_request):

    valid_request["agency"] = "  nypd  "
    valid_request["complaint_type"] = " noise - residential "

    row = prepare_one(predictor, valid_request)

    assert row["agency"] == "NYPD"
    assert row["complaint_type"] == "NOISE - RESIDENTIAL"


def test_valid_zip_preserved(predictor, valid_request):

    row = prepare_one(predictor, valid_request)

    assert row["incident_zip"] == "10452"


def test_leading_zero_zip_preserved(predictor, valid_request):

    valid_request["incident_zip"] = "01234"

    row = prepare_one(predictor, valid_request)

    assert row["incident_zip"] == "01234"


@pytest.mark.parametrize(
    "invalid_zip",
    ["INVALID", "123", "123456", "", None]
)
def test_invalid_zip_normalized(
    predictor,
    valid_request,
    invalid_zip
):

    valid_request["incident_zip"] = invalid_zip

    row = prepare_one(predictor, valid_request)

    assert row["incident_zip"] == "__MISSING__"


def test_valid_coordinates(predictor, valid_request):

    row = prepare_one(predictor, valid_request)

    assert row["latitude"] == pytest.approx(
        40.83453,
        abs=FEATURE_TOLERANCE
    )

    assert row["longitude"] == pytest.approx(
        -73.920826,
        abs=FEATURE_TOLERANCE
    )

    assert row["coordinates_missing"] == 0


@pytest.mark.parametrize(
    "latitude,longitude",
    [
        (None, None),
        (None, -73.920826),
        (40.83453, None),
        (90.0, -73.920826),
        (40.83453, 0.0),
        (float("inf"), -73.920826),
        (40.83453, float("-inf")),
    ]
)
def test_invalid_coordinates(
    predictor,
    valid_request,
    latitude,
    longitude
):

    valid_request["latitude"] = latitude
    valid_request["longitude"] = longitude

    row = prepare_one(predictor, valid_request)

    assert row["coordinates_missing"] == 1
    assert pd.isna(row["latitude"])
    assert pd.isna(row["longitude"])


@pytest.mark.parametrize(
    "timestamp,hour,weekday,weekend",
    [
        ("2025-01-06T00:00:00", 0, 0, 0),
        ("2025-01-07T12:00:00", 12, 1, 0),
        ("2025-01-11T18:00:00", 18, 5, 1),
        ("2025-01-12T23:00:00", 23, 6, 1),
    ]
)
def test_calendar_features(
    predictor,
    valid_request,
    timestamp,
    hour,
    weekday,
    weekend
):

    valid_request["created_date"] = timestamp

    row = prepare_one(predictor, valid_request)

    assert row["created_hour"] == hour
    assert row["created_day_of_week"] == weekday
    assert row["is_weekend"] == weekend


@pytest.mark.parametrize("hour", [0, 6, 12, 18, 23])
def test_hour_cyclical_features(
    predictor,
    valid_request,
    hour
):

    valid_request["created_date"] = (
        f"2025-01-06T{hour:02d}:00:00"
    )

    row = prepare_one(predictor, valid_request)

    angle = 2 * np.pi * hour / 24

    assert row["hour_sin"] == pytest.approx(
        np.sin(angle),
        abs=FEATURE_TOLERANCE
    )

    assert row["hour_cos"] == pytest.approx(
        np.cos(angle),
        abs=FEATURE_TOLERANCE
    )


@pytest.mark.parametrize("month", [1, 4, 7, 10, 12])
def test_month_cyclical_features(
    predictor,
    valid_request,
    month
):

    valid_request["created_date"] = (
        f"2025-{month:02d}-15T12:00:00"
    )

    row = prepare_one(predictor, valid_request)

    angle = 2 * np.pi * (month - 1) / 12

    assert row["created_month"] == month

    assert row["created_quarter"] == (
        (month - 1) // 3 + 1
    )

    assert row["month_sin"] == pytest.approx(
        np.sin(angle),
        abs=FEATURE_TOLERANCE
    )

    assert row["month_cos"] == pytest.approx(
        np.cos(angle),
        abs=FEATURE_TOLERANCE
    )


def test_weekday_cyclical_features(
    predictor,
    valid_request
):

    valid_request["created_date"] = "2025-01-12T12:00:00"

    row = prepare_one(predictor, valid_request)

    angle = 2 * np.pi * 6 / 7

    assert row["day_of_week_sin"] == pytest.approx(
        np.sin(angle),
        abs=FEATURE_TOLERANCE
    )

    assert row["day_of_week_cos"] == pytest.approx(
        np.cos(angle),
        abs=FEATURE_TOLERANCE
    )


def test_leap_day(predictor, valid_request):

    valid_request["created_date"] = "2024-02-29T12:00:00"

    row = prepare_one(predictor, valid_request)

    assert row["created_month"] == 2
    assert row["created_day_of_month"] == 29


def test_timezone_conversion(predictor, valid_request):

    valid_request["created_date"] = (
        "2025-01-06T05:00:00+00:00"
    )

    row = prepare_one(predictor, valid_request)

    assert row["created_hour"] == 0
    assert row["created_day_of_week"] == 0

# ---------------------------------------------------------
# 4. Input validation and leakage prevention
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    ["created_date", "agency", "complaint_type"]
)
def test_required_field_missing(
    predictor,
    valid_request,
    field
):

    valid_request.pop(field)

    with pytest.raises(ValueError):
        predictor.predict_one(valid_request)


@pytest.mark.parametrize(
    "field",
    ["agency", "complaint_type"]
)
def test_blank_required_category(
    predictor,
    valid_request,
    field
):

    valid_request[field] = "   "

    with pytest.raises(ValueError):
        predictor.predict_one(valid_request)


@pytest.mark.parametrize(
    "invalid_timestamp",
    [
        "not-a-date",
        "2025-02-30T12:00:00",
        "",
        None,
        1735689600,
    ]
)
def test_invalid_timestamp(
    predictor,
    valid_request,
    invalid_timestamp
):

    valid_request["created_date"] = invalid_timestamp

    with pytest.raises(ValueError):
        predictor.predict_one(valid_request)


@pytest.mark.parametrize(
    "forbidden_field,value",
    [
        ("closed_date", "2025-01-02T12:00:00"),
        ("resolution_hours", 100),
        ("status", "Closed"),
        ("has_valid_resolution", True),
        ("is_closed", True),
        ("is_negative_duration", False),
    ]
)
def test_leakage_fields_rejected(
    predictor,
    valid_request,
    forbidden_field,
    value
):

    valid_request[forbidden_field] = value

    with pytest.raises(ValueError):
        predictor.predict_one(valid_request)


def test_unknown_input_field(predictor, valid_request):

    valid_request["unexpected_field"] = "unexpected"

    with pytest.raises(ValueError):
        predictor.predict_one(valid_request)


def test_unsupported_estimator(predictor, valid_request):

    with pytest.raises(ValueError):
        predictor.predict_one(
            valid_request,
            estimator="unsupported_model"
        )


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_minimal_request(
    predictor,
    estimator
):

    request = {
        "created_date": "2025-01-06T12:00:00",
        "agency": "NYPD",
        "complaint_type": "NOISE - RESIDENTIAL",
    }

    result = predictor.predict_one(
        request,
        estimator=estimator
    )

    assert_prediction_contract(result, estimator)

# ---------------------------------------------------------
# 5. Statistical baselines and fallback behavior
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "estimator,expected_hours",
    [
        ("complaint_median", 1.1877777777777778),
        ("agency_median", 1.2472222222222222),
        ("global_median", 5.222777777777778),
        ("global_mean", 135.14684843233317),
    ]
)
def test_baseline_reference_predictions(
    predictor,
    valid_request,
    estimator,
    expected_hours
):

    result = predictor.predict_one(
        valid_request,
        estimator=estimator
    )

    assert result["predicted_resolution_hours"] == pytest.approx(
        expected_hours,
        abs=PREDICTION_TOLERANCE
    )

    assert result["fallback_used"] is False


@pytest.mark.parametrize(
    "estimator,field",
    [
        ("complaint_median", "complaint_type"),
        ("agency_median", "agency"),
    ]
)
def test_unknown_category_baseline_fallback(
    predictor,
    valid_request,
    estimator,
    field
):

    valid_request[field] = "__UNSEEN_TEST_CATEGORY__"

    result = predictor.predict_one(
        valid_request,
        estimator=estimator
    )

    global_result = predictor.predict_one(
        valid_request,
        estimator="global_median"
    )

    assert result["fallback_used"] is True

    assert result["predicted_resolution_hours"] == pytest.approx(
        global_result["predicted_resolution_hours"],
        abs=PREDICTION_TOLERANCE
    )


def test_xgboost_unseen_categories(
    predictor,
    valid_request
):

    valid_request["agency"] = "__UNSEEN_AGENCY__"

    valid_request["complaint_type"] = (
        "__UNSEEN_COMPLAINT__"
    )

    result = predictor.predict_one(
        valid_request,
        estimator="xgboost"
    )

    assert_prediction_contract(result, "xgboost")


# ---------------------------------------------------------
# 6. Batch inference
# ---------------------------------------------------------


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_single_batch_prediction_parity(
    predictor,
    valid_request,
    estimator
):

    second_request = {
        **valid_request,
        "agency": "HPD",
        "complaint_type": "HEAT/HOT WATER",
    }

    third_request = {
        **valid_request,
        "agency": "DSNY",
        "complaint_type": "DIRTY CONDITION",
    }

    requests = [
        valid_request,
        second_request,
        third_request,
    ]

    batch = predictor.predict_batch(
        requests,
        estimator=estimator
    )

    if isinstance(batch, pd.DataFrame):
        batch = batch.to_dict(orient="records")

    assert len(batch) == len(requests)

    for request, batch_result in zip(requests, batch):

        single_result = predictor.predict_one(
            request,
            estimator=estimator
        )

        assert batch_result["predicted_resolution_hours"] == (
            pytest.approx(
                single_result["predicted_resolution_hours"],
                abs=PREDICTION_TOLERANCE
            )
        )

        assert batch_result["estimator"] == (
            single_result["estimator"]
        )

        assert batch_result["fallback_used"] == (
            single_result["fallback_used"]
        )


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_empty_batch(predictor, estimator):

    result = predictor.predict_batch(
        [],
        estimator=estimator
    )

    assert len(result) == 0


def test_batch_preserves_order(
    predictor,
    valid_request
):

    requests = [
        {
            **valid_request,
            "complaint_type": "ILLEGAL PARKING",
        },
        {
            **valid_request,
            "complaint_type": "HEAT/HOT WATER",
        },
        {
            **valid_request,
            "complaint_type": "NOISE - RESIDENTIAL",
        },
    ]

    result = predictor.predict_batch(
        requests,
        estimator="complaint_median"
    )

    if isinstance(result, pd.DataFrame):
        result = result.to_dict(orient="records")

    expected = [
        predictor.predict_one(
            request,
            estimator="complaint_median"
        )["predicted_resolution_hours"]
        for request in requests
    ]

    actual = [
        item["predicted_resolution_hours"]
        for item in result
    ]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=PREDICTION_TOLERANCE,
        rtol=0
    )

# ---------------------------------------------------------
# 7. Artifact integrity
# ---------------------------------------------------------


@pytest.fixture
def copied_artifacts(tmp_path):
    """Copy artifacts so tests never modify original files."""

    destination = tmp_path / "resolution"

    shutil.copytree(
        ARTIFACT_DIR,
        destination,
        ignore=shutil.ignore_patterns(
            "tuning_candidates"
        )
    )

    return destination


def test_artifact_reload(copied_artifacts):

    loaded = ResolutionPredictor(
        artifact_dir=copied_artifacts
    )

    assert isinstance(loaded, ResolutionPredictor)


@pytest.mark.parametrize(
    "filename",
    EXPECTED_ARTIFACTS
)
def test_missing_artifact_detected(
    copied_artifacts,
    filename
):

    (copied_artifacts / filename).unlink()

    with pytest.raises(
        (FileNotFoundError, ValueError, RuntimeError)
    ):
        ResolutionPredictor(
            artifact_dir=copied_artifacts
        )


@pytest.mark.parametrize(
    "filename",
    [
        "xgboost_resolution.json",
        "resolution_preprocessor.joblib",
        "resolution_baselines.json",
        "resolution_feature_schema.json",
        "resolution_model_metadata.json",
    ]
)
def test_modified_artifact_detected(
    copied_artifacts,
    filename
):

    path = copied_artifacts / filename

    with path.open("ab") as file:
        file.write(b"\n")

    with pytest.raises(
        (ValueError, RuntimeError)
    ):
        ResolutionPredictor(
            artifact_dir=copied_artifacts
        )


def test_artifact_reload_prediction_parity(
    predictor,
    copied_artifacts,
    valid_request
):

    reloaded = ResolutionPredictor(
        artifact_dir=copied_artifacts
    )

    for estimator in ESTIMATORS:

        original = predictor.predict_one(
            valid_request,
            estimator=estimator
        )

        restored = reloaded.predict_one(
            valid_request,
            estimator=estimator
        )

        assert original["predicted_resolution_hours"] == (
            pytest.approx(
                restored["predicted_resolution_hours"],
                abs=PREDICTION_TOLERANCE
            )
        )