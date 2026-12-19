"""
Automated tests for the NYC 311 forecasting
inference pipeline.

Model version: 1.0.0
Forecast horizon: 1 day

Tests cover:
- Model artifact integrity
- Input validation
- Historical demand validation
- Next-day forecasting
- Historical prediction parity
- Evaluation metric reproducibility
- Historical cutoff alignment
"""

import numpy as np
import pandas as pd
import pytest

from src.models import forecast_inference as fi


# ============================================================
# SHARED TEST FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def model_bundle():
    """Load the saved forecasting model once."""

    return fi.load_forecast_model()


@pytest.fixture(scope="module")
def inference_engine(model_bundle):
    """Initialize the validated prediction engine."""

    return fi.validate_forecast_prediction_engine(
        model_bundle
    )


@pytest.fixture(scope="module")
def valid_input(model_bundle):
    """Create a valid forecasting feature row."""

    return fi.create_validation_test_input(
        model_bundle["feature_names"]
    )


@pytest.fixture(scope="module")
def historical_demand():
    """Load the original daily demand dataset."""

    return fi.load_historical_demand()


@pytest.fixture(scope="module")
def next_day_result(
    inference_engine,
    historical_demand
):
    """Generate the next-day historical forecast."""

    return inference_engine.predict_next_day(
        historical_demand.copy(deep=True)
    )


@pytest.fixture(scope="module")
def historical_validation(inference_engine):
    """Run the historical integration validation once."""

    return fi.validate_historical_forecast_inference(
        inference_engine
    )
# ============================================================
# MODEL ARTIFACT TESTS
# ============================================================

@pytest.mark.parametrize(
    "artifact_path",
    [
        fi.MODEL_PATH,
        fi.FEATURE_SCHEMA_PATH,
        fi.MODEL_METADATA_PATH
    ]
)
def test_required_model_artifacts(artifact_path):

    assert artifact_path.is_file()

    assert artifact_path.stat().st_size > 0


def test_model_version(model_bundle):

    assert (
        model_bundle["metadata"]["model_version"]
        == "1.0.0"
    )


def test_model_feature_count(model_bundle):

    assert model_bundle["feature_count"] == 35

    assert len(model_bundle["feature_names"]) == 35


def test_model_boosting_rounds(model_bundle):

    assert model_bundle["boosting_rounds"] == 200


def test_model_feature_order(model_bundle):

    model = model_bundle["model"]

    assert (
        model.get_booster().feature_names
        == model_bundle["feature_names"]
    )


def test_model_checksum(model_bundle):

    expected_checksum = (
        model_bundle["metadata"]
        ["artifacts"]["model_sha256"]
    )

    actual_checksum = (
        fi.calculate_artifact_sha256(
            fi.MODEL_PATH
        )
    )

    assert actual_checksum == expected_checksum


def test_feature_schema_checksum(model_bundle):

    expected_checksum = (
        model_bundle["metadata"]
        ["artifacts"]["feature_schema_sha256"]
    )

    actual_checksum = (
        fi.calculate_artifact_sha256(
            fi.FEATURE_SCHEMA_PATH
        )
    )

    assert actual_checksum == expected_checksum

# ============================================================
# FORECAST INPUT VALIDATION TESTS
# ============================================================

def test_valid_forecast_input(
    valid_input,
    model_bundle
):

    prepared = fi.prepare_forecast_input(
        valid_input,
        model_bundle["feature_names"]
    )

    assert prepared.shape == (1, 35)

    assert not prepared.isna().any().any()


def test_feature_data_types(
    valid_input,
    model_bundle
):

    prepared = fi.prepare_forecast_input(
        valid_input,
        model_bundle["feature_names"]
    )

    assert (
        prepared.dtypes.astype(str).to_dict()
        == fi.EXPECTED_FEATURE_DTYPES
    )


def test_shuffled_feature_order(
    valid_input,
    model_bundle
):

    features = model_bundle["feature_names"]

    shuffled = valid_input[
        features[::-1]
    ]

    prepared = fi.prepare_forecast_input(
        shuffled,
        features
    )

    assert prepared.columns.tolist() == features


def test_original_input_preservation(
    valid_input,
    model_bundle
):

    original = valid_input.copy(deep=True)

    fi.prepare_forecast_input(
        valid_input,
        model_bundle["feature_names"]
    )

    pd.testing.assert_frame_equal(
        valid_input,
        original
    )


@pytest.mark.parametrize(
    "invalid_type",
    [
        "empty",
        "missing_feature",
        "unexpected_feature",
        "duplicate_feature",
        "nan",
        "positive_infinity",
        "negative_infinity",
        "non_numeric",
        "fractional_integer",
        "boolean",
        "integer_overflow",
        "invalid_object"
    ]
)
def test_invalid_forecast_inputs(
    invalid_type,
    valid_input,
    model_bundle
):

    data = valid_input.copy(deep=True)

    expected_error = ValueError

    if invalid_type == "empty":

        data = data.iloc[0:0]

    elif invalid_type == "missing_feature":

        data = data.drop(columns=["lag_7"])

    elif invalid_type == "unexpected_feature":

        data["unexpected_feature"] = 100

    elif invalid_type == "duplicate_feature":

        data = pd.concat(
            [data, data[["month"]]],
            axis=1
        )

    elif invalid_type == "nan":

        data["lag_1"] = np.nan

    elif invalid_type == "positive_infinity":

        data["lag_1"] = np.inf

    elif invalid_type == "negative_infinity":

        data["lag_1"] = -np.inf

    elif invalid_type == "non_numeric":

        data["month"] = "December"

        expected_error = TypeError

    elif invalid_type == "fractional_integer":

        data["month"] = 12.5

    elif invalid_type == "boolean":

        data["lag_1"] = True

        expected_error = TypeError

    elif invalid_type == "integer_overflow":

        data["month"] = 2 ** 31

    elif invalid_type == "invalid_object":

        data = [1, 2, 3]

        expected_error = TypeError

    with pytest.raises(expected_error):

        fi.prepare_forecast_input(
            data,
            model_bundle["feature_names"]
        )

# ============================================================
# HISTORICAL DEMAND TESTS
# ============================================================

def test_historical_observation_count(
    historical_demand
):

    assert len(historical_demand) == 365


def test_historical_total_requests(
    historical_demand
):

    assert (
        historical_demand["total_requests"].sum()
        == 3655041
    )


def test_historical_date_range(
    historical_demand
):

    assert (
        historical_demand["request_date"].min()
        == pd.Timestamp("2025-01-01")
    )

    assert (
        historical_demand["request_date"].max()
        == pd.Timestamp("2025-12-31")
    )


def test_historical_date_uniqueness(
    historical_demand
):

    assert not historical_demand[
        "request_date"
    ].duplicated().any()


def test_historical_date_continuity(
    historical_demand
):

    dates = historical_demand[
        "request_date"
    ].sort_values()

    differences = dates.diff().dropna()

    assert differences.eq(
        pd.Timedelta(days=1)
    ).all()


def test_historical_demand_values(
    historical_demand
):

    demand = historical_demand[
        "total_requests"
    ]

    assert not demand.isna().any()

    assert np.isfinite(
        demand.to_numpy(dtype=np.float64)
    ).all()

    assert (demand >= 0).all()


@pytest.mark.parametrize(
    "invalid_type",
    [
        "insufficient_history",
        "duplicate_dates",
        "missing_date",
        "negative_demand",
        "missing_demand"
    ]
)
def test_invalid_historical_demand(
    invalid_type,
    historical_demand
):

    history = historical_demand.copy(
        deep=True
    )

    if invalid_type == "insufficient_history":

        history = history.tail(10)

    elif invalid_type == "duplicate_dates":

        history = pd.concat(
            [history, history.iloc[[0]]],
            ignore_index=True
        )

    elif invalid_type == "missing_date":

        history = history.drop(
            index=history.index[10]
        )

    elif invalid_type == "negative_demand":

        history.loc[
            history.index[0],
            "total_requests"
        ] = -100

    elif invalid_type == "missing_demand":

        history.loc[
            history.index[0],
            "total_requests"
        ] = np.nan

    with pytest.raises(ValueError):

        fi.validate_historical_demand(
            history
        )

# ============================================================
# NEXT-DAY FORECASTING TESTS
# ============================================================

def test_next_day_forecast_date(
    next_day_result
):

    assert (
        pd.Timestamp(
            next_day_result["forecast_date"]
        )
        == pd.Timestamp("2026-01-01")
    )


def test_next_day_prediction_is_finite(
    next_day_result
):

    assert np.isfinite(
        next_day_result["predicted_demand"]
    )


def test_next_day_prediction_is_non_negative(
    next_day_result
):

    assert (
        next_day_result["predicted_demand"]
        >= 0
    )


def test_next_day_prediction_regression(
    next_day_result
):

    assert (
        next_day_result["predicted_demand"]
        == pytest.approx(
            9491.3740234375,
            abs=fi.PREDICTION_TOLERANCE,
            rel=0
        )
    )


def test_next_day_history_preservation(
    inference_engine,
    historical_demand
):

    history = historical_demand.copy(
        deep=True
    )

    original = history.copy(deep=True)

    inference_engine.predict_next_day(
        history
    )

    pd.testing.assert_frame_equal(
        history,
        original
    )

# ============================================================
# END-TO-END INTEGRATION TESTS
# ============================================================

def test_historical_prediction_count(
    historical_validation
):

    results = historical_validation[
        "predictions"
    ]

    assert len(results) == 51


def test_historical_prediction_dates(
    historical_validation
):

    results = historical_validation[
        "predictions"
    ]

    expected_dates = pd.date_range(
        start="2025-11-11",
        end="2025-12-31",
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(
        results["request_date"]
    )

    assert actual_dates.equals(
        expected_dates
    )


def test_historical_prediction_parity(
    historical_validation
):

    assert (
        historical_validation[
            "mismatched_predictions"
        ] == 0
    )

    assert (
        historical_validation[
            "max_prediction_difference"
        ] <= fi.PREDICTION_TOLERANCE
    )


def test_historical_residual_parity(
    historical_validation
):

    results = historical_validation[
        "predictions"
    ]

    differences = np.abs(
        results["standalone_residual"]
        - results["reference_residual"]
    )

    assert (
        differences.max()
        <= fi.PREDICTION_TOLERANCE
    )


def test_historical_cutoff_alignment(
    historical_validation
):

    results = historical_validation[
        "predictions"
    ]

    differences = (
        results["request_date"]
        - results["history_end_date"]
    )

    assert differences.eq(
        pd.Timedelta(days=1)
    ).all()


def test_historical_predictions_are_finite(
    historical_validation
):

    predictions = historical_validation[
        "predictions"
    ]["standalone_prediction"]

    assert np.isfinite(predictions).all()

    assert (predictions >= 0).all()


@pytest.mark.parametrize(
    "metric_name",
    ["mae", "rmse", "mape"]
)
def test_historical_metric_parity(
    metric_name,
    historical_validation
):

    actual = historical_validation[
        "metrics"
    ][metric_name]

    expected = historical_validation[
        "reference_metrics"
    ][metric_name]

    tolerance = (
        fi.MAPE_TOLERANCE
        if metric_name == "mape"
        else fi.METRIC_TOLERANCE
    )

    assert actual == pytest.approx(
        expected,
        abs=tolerance,
        rel=0
    )


def test_all_end_to_end_checks(
    historical_validation
):

    checks = historical_validation[
        "validation_results"
    ]

    assert len(checks) == 19

    assert all(checks.values())