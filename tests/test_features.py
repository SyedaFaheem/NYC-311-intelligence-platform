"""
NYC 311 Intelligence Platform

Automated feature engineering validation tests.

Run using:
    python -m pytest tests/test_features.py -v
"""

import pytest
import pandas as pd
import numpy as np
import duckdb
import pyarrow.parquet as pq

from configs.feature_config import (
    DAILY_DEMAND_PATH,
    FORECAST_FEATURES_PATH,
    RESOLUTION_FEATURES_PATH,
    ANOMALY_FEATURES_PATH,
    FORECAST_FEATURES,
    FORECAST_TARGET,
    FORECAST_DATE_COLUMN,
    RESOLUTION_FEATURES,
    RESOLUTION_TARGET,
    RESOLUTION_METADATA,
    RESOLUTION_FORBIDDEN_FEATURES,
    RESOLUTION_CATEGORICAL_FEATURES,
    RESOLUTION_NUMERIC_FEATURES,
    ANOMALY_FEATURES,
    ANOMALY_DATE_COLUMN,
    ANOMALY_OBSERVED_DEMAND,
    EXPECTED_DATASET_SHAPES
)


# ==================================================
# DATASET CONFIGURATION
# ==================================================

DATASETS = {
    "daily_demand": DAILY_DEMAND_PATH,
    "forecasting": FORECAST_FEATURES_PATH,
    "resolution": RESOLUTION_FEATURES_PATH,
    "anomaly": ANOMALY_FEATURES_PATH
}


# ==================================================
# REUSABLE FIXTURES
# ==================================================

@pytest.fixture(scope="module")
def daily_df():

    return pd.read_parquet(
        DAILY_DEMAND_PATH
    )


@pytest.fixture(scope="module")
def forecast_df():

    return pd.read_parquet(
        FORECAST_FEATURES_PATH
    )


@pytest.fixture(scope="module")
def anomaly_df():

    return pd.read_parquet(
        ANOMALY_FEATURES_PATH
    )


@pytest.fixture(scope="module")
def db():

    conn = duckdb.connect()

    conn.execute("SET memory_limit = '2GB'")
    conn.execute("SET threads = 2")

    yield conn

    conn.close()


# ==================================================
# TEST 1: DATASET EXISTENCE
# ==================================================

@pytest.mark.parametrize(
    "dataset_name",
    list(DATASETS)
)
def test_dataset_exists(dataset_name):

    assert DATASETS[dataset_name].exists()


# ==================================================
# TEST 2: DATASET DIMENSIONS
# ==================================================

@pytest.mark.parametrize(
    "dataset_name",
    list(DATASETS)
)
def test_dataset_shape(dataset_name):

    parquet_file = pq.ParquetFile(
        DATASETS[dataset_name]
    )

    actual_shape = (
        parquet_file.metadata.num_rows,
        len(parquet_file.schema_arrow.names)
    )

    assert actual_shape == (
        EXPECTED_DATASET_SHAPES[dataset_name]
    )


# ==================================================
# TEST 3: DAILY DEMAND COMPLETENESS
# ==================================================

def test_daily_demand_completeness(daily_df):

    dates = pd.to_datetime(
        daily_df["request_date"]
    )

    expected_dates = pd.date_range(
        start="2025-01-01",
        end="2025-12-31",
        freq="D"
    )

    assert len(daily_df) == 365

    assert dates.is_unique

    assert dates.is_monotonic_increasing

    assert pd.DatetimeIndex(dates).equals(
        expected_dates
    )

    assert daily_df["total_requests"].sum() == 3655041

    assert daily_df["total_requests"].notna().all()

    assert (daily_df["total_requests"] >= 0).all()


# ==================================================
# TEST 4: FEATURE CONFIGURATION
# ==================================================

def test_feature_counts():

    assert len(FORECAST_FEATURES) == 35

    assert len(RESOLUTION_FEATURES) == 31

    assert len(ANOMALY_FEATURES) == 12


def test_no_duplicate_predictors():

    for features in [
        FORECAST_FEATURES,
        RESOLUTION_FEATURES,
        ANOMALY_FEATURES
    ]:

        assert len(features) == len(set(features))


# ==================================================
# TEST 5: FORECASTING VALIDATION
# ==================================================

def test_forecast_required_columns(forecast_df):

    required = (
        FORECAST_FEATURES
        + [
            FORECAST_DATE_COLUMN,
            FORECAST_TARGET
        ]
    )

    assert set(required).issubset(
        forecast_df.columns
    )


def test_forecast_missing_values(forecast_df):

    assert not forecast_df.isna().any().any()


def test_forecast_finite_values(forecast_df):

    numeric = forecast_df.select_dtypes(
        include="number"
    )

    assert np.isfinite(
        numeric.to_numpy()
    ).all()


def test_forecast_target_excluded():

    assert FORECAST_TARGET not in FORECAST_FEATURES

    assert (
        FORECAST_DATE_COLUMN
        not in FORECAST_FEATURES
    )


def test_forecast_dates(forecast_df):

    dates = pd.to_datetime(
        forecast_df["request_date"]
    )

    assert dates.is_unique

    assert dates.is_monotonic_increasing

    assert dates.min() == pd.Timestamp("2025-01-29")

    assert dates.max() == pd.Timestamp("2025-12-31")


# ==================================================
# TEST 6: FORECAST HISTORICAL LAG VALIDATION
# ==================================================

def test_forecast_historical_lags(
    daily_df,
    forecast_df
):

    daily = daily_df.copy()

    daily["request_date"] = pd.to_datetime(
        daily["request_date"]
    )

    daily = daily.set_index(
        "request_date"
    ).sort_index()

    forecast = forecast_df.copy()

    forecast["request_date"] = pd.to_datetime(
        forecast["request_date"]
    )

    forecast = forecast.set_index(
        "request_date"
    )

    for lag in [1, 2, 3, 7, 14, 28]:

        expected = (
            daily["total_requests"]
            .shift(lag)
            .reindex(forecast.index)
        )

        np.testing.assert_allclose(
            forecast[f"lag_{lag}"],
            expected
        )


# ==================================================
# TEST 7: RESOLUTION FEATURE VALIDATION
# ==================================================

def test_resolution_required_columns():

    schema = pq.ParquetFile(
        RESOLUTION_FEATURES_PATH
    ).schema_arrow.names

    required = (
        RESOLUTION_FEATURES
        + RESOLUTION_METADATA
        + [RESOLUTION_TARGET]
    )

    assert set(required).issubset(schema)


def test_resolution_no_forbidden_predictors():

    forbidden = (
        set(RESOLUTION_FEATURES)
        & set(RESOLUTION_FORBIDDEN_FEATURES)
    )

    assert not forbidden


def test_resolution_feature_groups():

    categorical = set(
        RESOLUTION_CATEGORICAL_FEATURES
    )

    numeric = set(
        RESOLUTION_NUMERIC_FEATURES
    )

    assert len(categorical) == 10

    assert len(numeric) == 21

    assert not categorical.intersection(numeric)

    assert categorical.union(numeric) == set(
        RESOLUTION_FEATURES
    )


# ==================================================
# TEST 8: RESOLUTION TARGET QUALITY
# ==================================================

def test_resolution_target_quality(db):

    result = db.execute(
        """
        SELECT
            COUNT(*) AS total_rows,

            COUNT(DISTINCT unique_key)
                AS unique_requests,

            COUNT(*) FILTER (
                WHERE resolution_hours IS NULL
            ) AS missing_targets,

            COUNT(*) FILTER (
                WHERE resolution_hours < 0
            ) AS negative_targets,

            COUNT(*) FILTER (
                WHERE NOT isfinite(resolution_hours)
            ) AS non_finite_targets,

            COUNT(*) FILTER (
                WHERE created_date IS NULL
                   OR closed_date IS NULL
                   OR closed_date < created_date
            ) AS invalid_timestamps

        FROM read_parquet(?)
        """,
        [str(RESOLUTION_FEATURES_PATH)]
    ).fetchone()

    (
        total_rows,
        unique_requests,
        missing_targets,
        negative_targets,
        non_finite_targets,
        invalid_timestamps
    ) = result

    assert total_rows == 3595837

    assert total_rows == unique_requests

    assert missing_targets == 0

    assert negative_targets == 0

    assert non_finite_targets == 0

    assert invalid_timestamps == 0


# ==================================================
# TEST 9: ANOMALY FEATURE VALIDATION
# ==================================================

def test_anomaly_required_columns(anomaly_df):

    required = (
        ANOMALY_FEATURES
        + [
            ANOMALY_DATE_COLUMN,
            ANOMALY_OBSERVED_DEMAND
        ]
    )

    assert set(required).issubset(
        anomaly_df.columns
    )


def test_anomaly_missing_values(anomaly_df):

    assert not anomaly_df.isna().any().any()


def test_anomaly_finite_values(anomaly_df):

    numeric = anomaly_df.select_dtypes(
        include="number"
    )

    assert np.isfinite(
        numeric.to_numpy()
    ).all()


def test_anomaly_dates(anomaly_df):

    dates = pd.to_datetime(
        anomaly_df["request_date"]
    )

    assert dates.is_unique

    assert dates.is_monotonic_increasing

    assert dates.min() == pd.Timestamp("2025-01-29")

    assert dates.max() == pd.Timestamp("2025-12-31")


# ==================================================
# TEST 10: HISTORICAL BASELINE VALIDATION
# ==================================================

def test_anomaly_historical_baseline(
    daily_df,
    anomaly_df
):

    daily = daily_df.copy()

    daily["request_date"] = pd.to_datetime(
        daily["request_date"]
    )

    daily = daily.set_index(
        "request_date"
    ).sort_index()

    anomaly = anomaly_df.copy()

    anomaly["request_date"] = pd.to_datetime(
        anomaly["request_date"]
    )

    anomaly = anomaly.set_index(
        "request_date"
    )

    historical = daily["total_requests"].shift(1)

    for window in [7, 14, 28]:

        expected_mean = (
            historical
            .rolling(window)
            .mean()
            .reindex(anomaly.index)
        )

        expected_std = (
            historical
            .rolling(window)
            .std()
            .reindex(anomaly.index)
        )

        np.testing.assert_allclose(
            anomaly[f"rolling_mean_{window}"],
            expected_mean,
            rtol=1e-5,
            atol=1e-4
        )

        np.testing.assert_allclose(
            anomaly[f"rolling_std_{window}"],
            expected_std,
            rtol=1e-5,
            atol=1e-4
        )


# ==================================================
# TEST 11: ANOMALY Z-SCORE VALIDATION
# ==================================================

def test_anomaly_zscores(anomaly_df):

    for window in [7, 14, 28]:

        expected_zscore = (
            (
                anomaly_df["total_requests"]
                - anomaly_df[f"rolling_mean_{window}"]
            )
            / anomaly_df[f"rolling_std_{window}"]
        )

        np.testing.assert_allclose(
            anomaly_df[f"zscore_{window}"],
            expected_zscore,
            rtol=1e-5,
            atol=1e-4
        )


# ==================================================
# TEST 12: ANOMALY STATISTICAL BOUNDARIES
# ==================================================

def test_anomaly_statistical_boundaries(anomaly_df):

    expected_upper = (
        anomaly_df["rolling_mean_28"]
        + 3 * anomaly_df["rolling_std_28"]
    )

    expected_lower = (
        anomaly_df["rolling_mean_28"]
        - 3 * anomaly_df["rolling_std_28"]
    )

    np.testing.assert_allclose(
        anomaly_df["upper_bound_28"],
        expected_upper,
        rtol=1e-5,
        atol=1e-4
    )

    np.testing.assert_allclose(
        anomaly_df["lower_bound_28"],
        expected_lower,
        rtol=1e-5,
        atol=1e-4
    )