"""
NYC 311 Intelligence Platform

Centralized machine learning feature configuration.

Defines dataset paths, predictor groups,
target variables and feature engineering settings.
"""

from pathlib import Path


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURES_DIR = (
    PROJECT_ROOT / "data" / "processed" / "features"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR = PROJECT_ROOT / "models"


# ==================================================
# FEATURE DATASET PATHS
# ==================================================

DAILY_DEMAND_PATH = (
    FEATURES_DIR / "daily_demand.parquet"
)

FORECAST_FEATURES_PATH = (
    FEATURES_DIR / "forecast_features.parquet"
)

RESOLUTION_FEATURES_PATH = (
    FEATURES_DIR / "resolution_features.parquet"
)

ANOMALY_FEATURES_PATH = (
    FEATURES_DIR / "anomaly_features.parquet"
)


# ==================================================
# COMMON SETTINGS
# ==================================================

RANDOM_STATE = 42

HISTORICAL_WINDOWS = [7, 14, 28]

HISTORICAL_WARMUP_DAYS = 28

FORECAST_LAGS = [1, 2, 3, 7, 14, 28]


# ==================================================
# DEMAND FORECASTING
# ==================================================

FORECAST_TARGET = "total_requests"

FORECAST_DATE_COLUMN = "request_date"

FORECAST_CALENDAR_FEATURES = [
    "month",
    "quarter",
    "day_of_month",
    "day_of_week",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "month_sin",
    "month_cos",
    "day_of_week_sin",
    "day_of_week_cos"
]

FORECAST_LAG_FEATURES = [
    f"lag_{lag}"
    for lag in FORECAST_LAGS
]

FORECAST_ROLLING_FEATURES = [
    f"rolling_{stat}_{window}"
    for window in HISTORICAL_WINDOWS
    for stat in ["mean", "std", "min", "max"]
]

FORECAST_TREND_FEATURES = [
    "demand_change_1",
    "demand_change_7",
    "demand_trend_7_28",
    "demand_ratio_7_28"
]

FORECAST_FEATURES = (
    FORECAST_CALENDAR_FEATURES
    + FORECAST_LAG_FEATURES
    + FORECAST_ROLLING_FEATURES
    + FORECAST_TREND_FEATURES
)


# ==================================================
# RESOLUTION PREDICTION
# ==================================================

RESOLUTION_TARGET = "resolution_hours"

RESOLUTION_CATEGORICAL_FEATURES = [
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "borough",
    "city",
    "open_data_channel_type",
    "season",
    "time_of_day"
]

RESOLUTION_GEOGRAPHIC_FEATURES = [
    "latitude",
    "longitude"
]

RESOLUTION_CALENDAR_FEATURES = [
    "month",
    "quarter",
    "day_of_month",
    "day_of_week",
    "week_of_year",
    "hour",
    "is_weekend"
]

RESOLUTION_CYCLICAL_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos"
]

RESOLUTION_AVAILABILITY_FEATURES = [
    "has_coordinates",
    "has_zip",
    "has_known_borough",
    "has_known_city",
    "has_descriptor",
    "has_location_type"
]

RESOLUTION_NUMERIC_FEATURES = (
    RESOLUTION_GEOGRAPHIC_FEATURES
    + RESOLUTION_CALENDAR_FEATURES
    + RESOLUTION_CYCLICAL_FEATURES
    + RESOLUTION_AVAILABILITY_FEATURES
)

RESOLUTION_FEATURES = (
    RESOLUTION_CATEGORICAL_FEATURES
    + RESOLUTION_NUMERIC_FEATURES
)

RESOLUTION_METADATA = [
    "unique_key",
    "created_date",
    "closed_date"
]

RESOLUTION_FORBIDDEN_FEATURES = [
    "unique_key",
    "created_date",
    "closed_date",
    "status",
    "resolution_hours",
    "resolution_days",
    "log_resolution_hours",
    "filename"
]


# ==================================================
# ANOMALY DETECTION
# ==================================================

ANOMALY_DATE_COLUMN = "request_date"

ANOMALY_OBSERVED_DEMAND = "total_requests"

ANOMALY_BASELINE_WINDOW = 28

ANOMALY_ZSCORE_THRESHOLD = 3.0

ANOMALY_FEATURES = [
    "is_weekend",
    "day_of_week_sin",
    "day_of_week_cos",
    "zscore_7",
    "zscore_14",
    "zscore_28",
    "demand_ratio_7",
    "demand_ratio_28",
    "demand_pct_change_1",
    "demand_pct_change_7",
    "historical_trend_7_28",
    "rolling_std_28"
]


# ==================================================
# EXPECTED DATASET DIMENSIONS
# ==================================================

EXPECTED_DATASET_SHAPES = {
    "daily_demand": (365, 2),
    "forecasting": (337, 37),
    "resolution": (3595837, 35),
    "anomaly": (337, 31)
}