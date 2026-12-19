"""
NYC 311 Demand Forecasting Inference Pipeline.

This module provides standalone inference capabilities
for the trained XGBoost demand forecasting model.

Responsibilities:
    - Load persisted model artifacts
    - Verify artifact integrity
    - Validate forecasting features
    - Generate demand predictions
    - Support next-day forecasting
    - Provide reusable inference functionality
      for FastAPI and Streamlit

Model version: 1.0.0
Forecast horizon: 1 day
"""

# Standard library imports
import hashlib
import json
import time

from pathlib import Path

# Third-party imports
import numpy as np
import pandas as pd

from xgboost import XGBRegressor

# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Saved forecasting model artifacts.

FORECAST_MODEL_DIR = (
    PROJECT_ROOT / "models" / "forecasting"
)

MODEL_PATH = (
    FORECAST_MODEL_DIR / "xgboost_forecaster.json"
)

FEATURE_SCHEMA_PATH = (
    FORECAST_MODEL_DIR / "forecast_feature_schema.json"
)

MODEL_METADATA_PATH = (
    FORECAST_MODEL_DIR / "forecast_model_metadata.json"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

# Reference forecasting evaluation reports.

REFERENCE_PREDICTIONS_PATH = (
    REPORTS_DIR
    / "forecast_final_test_predictions.csv"
)

REFERENCE_METRICS_PATH = (
    REPORTS_DIR
    / "forecast_final_metrics.csv"
)

# Final inference validation reports.

INFERENCE_PREDICTIONS_PATH = (
    REPORTS_DIR
    / "forecast_inference_test_predictions.csv"
)

INFERENCE_VALIDATION_PATH = (
    REPORTS_DIR
    / "forecast_inference_validation.csv"
)

# Numerical comparison tolerances.

PREDICTION_TOLERANCE = 1e-3
METRIC_TOLERANCE = 1e-3
MAPE_TOLERANCE = 1e-5
# Historical forecasting datasets.

FEATURES_DIR = (
    PROJECT_ROOT / "data" / "processed" / "features"
)

DAILY_DEMAND_PATH = (
    FEATURES_DIR / "daily_demand.parquet"
)

FORECAST_FEATURES_PATH = (
    FEATURES_DIR / "forecast_features.parquet"
)

MIN_HISTORY_DAYS = 28


EXPECTED_FEATURE_COUNT = 35
EXPECTED_BOOSTING_ROUNDS = 200
FORECAST_HORIZON_DAYS = 1
MODEL_VERSION = "1.0.0"

# ============================================================
# FORECASTING FEATURE DATA TYPES
# ============================================================

EXPECTED_FEATURE_DTYPES = {
    "month": "int32",
    "quarter": "int32",
    "day_of_month": "int32",
    "day_of_week": "int32",
    "day_of_year": "int32",
    "week_of_year": "int64",
    "is_weekend": "int64",
    "is_month_start": "int64",
    "is_month_end": "int64",
    "month_sin": "float64",
    "month_cos": "float64",
    "day_of_week_sin": "float64",
    "day_of_week_cos": "float64",
    "lag_1": "float64",
    "lag_2": "float64",
    "lag_3": "float64",
    "lag_7": "float64",
    "lag_14": "float64",
    "lag_28": "float64",
    "rolling_mean_7": "float64",
    "rolling_std_7": "float64",
    "rolling_min_7": "float64",
    "rolling_max_7": "float64",
    "rolling_mean_14": "float64",
    "rolling_std_14": "float64",
    "rolling_min_14": "float64",
    "rolling_max_14": "float64",
    "rolling_mean_28": "float64",
    "rolling_std_28": "float64",
    "rolling_min_28": "float64",
    "rolling_max_28": "float64",
    "demand_change_1": "float64",
    "demand_change_7": "float64",
    "demand_trend_7_28": "float64",
    "demand_ratio_7_28": "float64"
}

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

# Locate the project root independently of the
# current working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Directory containing the saved forecasting artifacts
FORECAST_MODEL_DIR = (
    PROJECT_ROOT / "models" / "forecasting"
)


# Saved XGBoost model
MODEL_PATH = (
    FORECAST_MODEL_DIR / "xgboost_forecaster.json"
)


# Saved feature schema
FEATURE_SCHEMA_PATH = (
    FORECAST_MODEL_DIR / "forecast_feature_schema.json"
)


# Saved model metadata
MODEL_METADATA_PATH = (
    FORECAST_MODEL_DIR / "forecast_model_metadata.json"
)


# Reports directory
REPORTS_DIR = PROJECT_ROOT / "reports"


# Inference configuration
EXPECTED_FEATURE_COUNT = 35

EXPECTED_BOOSTING_ROUNDS = 200

FORECAST_HORIZON_DAYS = 1

MODEL_VERSION = "1.0.0"


# ============================================================
# ENVIRONMENT VALIDATION
# ============================================================

def validate_inference_environment():
    """
    Verify that all required forecasting artifacts exist
    before initializing the inference pipeline.
    """

    print("=" * 60)
    print("FORECASTING INFERENCE ENVIRONMENT")
    print("=" * 60)

    print(f"\nProject root: {PROJECT_ROOT}")

    print(f"Model directory: {FORECAST_MODEL_DIR}")

    print(f"Expected model version: {MODEL_VERSION}")

    print(f"Expected predictors: {EXPECTED_FEATURE_COUNT}")

    print(f"Expected boosting rounds: {EXPECTED_BOOSTING_ROUNDS}")

    print(f"Forecast horizon: {FORECAST_HORIZON_DAYS} day")

    required_artifacts = [
        MODEL_PATH,
        FEATURE_SCHEMA_PATH,
        MODEL_METADATA_PATH
    ]

    print("\nREQUIRED MODEL ARTIFACTS:")

    for artifact_path in required_artifacts:

        # Verify that the artifact exists
        if not artifact_path.is_file():

            raise FileNotFoundError(
                f"Required artifact not found: "
                f"{artifact_path}"
            )

        # Verify that the artifact is not empty
        artifact_size = artifact_path.stat().st_size

        if artifact_size == 0:

            raise ValueError(
                f"Artifact is empty: "
                f"{artifact_path.name}"
            )

        # Convert bytes into KiB
        artifact_size_kib = artifact_size / 1024

        print(
            f"{artifact_path.name}: "
            f"{artifact_size_kib:.2f} KiB"
            f" - FOUND"
        )

    # Ensure the reports directory exists
    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nENVIRONMENT VALIDATION:")

    print("Dependency imports: PASSED")

    print("Project path resolution: PASSED")

    print("Artifact existence: PASSED")

    print("Artifact non-empty checks: PASSED")

    print("Reports directory: PASSED")

    print("\nInference environment initialized successfully!")

    print("=" * 60)
# ============================================================
# ARTIFACT CHECKSUM UTILITIES
# ============================================================

def calculate_artifact_sha256(file_path):
    """
    Calculate the SHA-256 checksum of a file.

    Files are read in chunks to avoid unnecessary
    memory consumption.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Artifact not found: {file_path}"
        )

    sha256_hash = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(8192),
            b""
        ):
            sha256_hash.update(chunk)

    return sha256_hash.hexdigest()

def verify_artifact_integrity(
    file_path,
    expected_checksum
):
    """
    Verify that an artifact matches its recorded
    SHA-256 checksum.
    """

    if not isinstance(expected_checksum, str):
        raise ValueError(
            "Expected checksum must be a string."
        )

    actual_checksum = calculate_artifact_sha256(
        file_path
    )

    if actual_checksum != expected_checksum:

        raise ValueError(
            f"Artifact integrity validation failed: "
            f"{Path(file_path).name}\n"
            f"Expected: {expected_checksum}\n"
            f"Actual:   {actual_checksum}"
        )

    return actual_checksum

# ============================================================
# MODEL METADATA VALIDATION
# ============================================================

def validate_forecast_metadata(metadata):
    """
    Validate the saved forecasting model metadata.
    """

    required_sections = [
        "model_name",
        "model_version",
        "model_type",
        "forecast_horizon_days",
        "training",
        "testing",
        "metrics",
        "model_parameters",
        "artifacts"
    ]

    missing_sections = [
        section
        for section in required_sections
        if section not in metadata
    ]

    if missing_sections:
        raise ValueError(
            f"Missing metadata sections: "
            f"{missing_sections}"
        )

    if metadata["model_version"] != "1.0.0":
        raise ValueError(
            "Unexpected forecasting model version."
        )

    if metadata["model_type"] != "XGBRegressor":
        raise ValueError(
            "Unexpected forecasting model type."
        )

    if metadata["forecast_horizon_days"] != 1:
        raise ValueError(
            "Unexpected forecast horizon."
        )

    if metadata["training"]["predictor_count"] != 35:
        raise ValueError(
            "Unexpected metadata predictor count."
        )

    if metadata["training"]["boosting_rounds"] != 200:
        raise ValueError(
            "Unexpected metadata boosting rounds."
        )

    if metadata["artifacts"]["model_file"] != (
        "xgboost_forecaster.json"
    ):
        raise ValueError(
            "Unexpected model artifact filename."
        )

    if metadata["artifacts"]["feature_schema_file"] != (
        "forecast_feature_schema.json"
    ):
        raise ValueError(
            "Unexpected feature schema filename."
        )

    return True

# ============================================================
# FEATURE SCHEMA VALIDATION
# ============================================================

def validate_forecast_feature_schema(schema):
    """
    Validate the forecasting feature schema and
    return the ordered feature names.
    """

    expected_features = [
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
        "day_of_week_cos",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_std_7",
        "rolling_min_7",
        "rolling_max_7",
        "rolling_mean_14",
        "rolling_std_14",
        "rolling_min_14",
        "rolling_max_14",
        "rolling_mean_28",
        "rolling_std_28",
        "rolling_min_28",
        "rolling_max_28",
        "demand_change_1",
        "demand_change_7",
        "demand_trend_7_28",
        "demand_ratio_7_28"
    ]

    # Support common feature schema structures.
    feature_entries = schema.get("features")

    if feature_entries is None:
        feature_entries = schema.get("feature_names")

    if feature_entries is None:
        feature_entries = schema.get("feature_columns")

    if not isinstance(feature_entries, list):
        raise ValueError(
            "Feature list not found in schema. "
            f"Available keys: {list(schema.keys())}"
        )

    feature_names = []

    for entry in feature_entries:

        if isinstance(entry, str):

            feature_names.append(entry)

        elif isinstance(entry, dict):

            name = entry.get(
                "feature",
                entry.get("name")
            )

            if not isinstance(name, str):
                raise ValueError(
                    f"Invalid feature entry: {entry}"
                )

            feature_names.append(name)

        else:

            raise ValueError(
                f"Unsupported feature entry: {entry}"
            )

    if len(feature_names) != 35:
        raise ValueError(
            f"Expected 35 features, "
            f"received {len(feature_names)}."
        )

    if len(set(feature_names)) != len(feature_names):
        raise ValueError(
            "Duplicate feature names detected."
        )

    if feature_names != expected_features:
        raise ValueError(
            "Feature names or feature ordering "
            "do not match the expected schema."
        )

    return feature_names

# ============================================================
# PRODUCTION FORECASTING MODEL LOADER
# ============================================================

def load_forecast_model():
    """
    Load and validate the production forecasting
    model and its associated artifacts.

    Returns
    -------
    dict
        Validated model, feature names, schema,
        metadata and loading information.
    """

    start_time = time.perf_counter()

    project_root = Path(__file__).resolve().parents[2]

    model_directory = (
        project_root / "models" / "forecasting"
    )

    model_path = (
        model_directory / "xgboost_forecaster.json"
    )

    schema_path = (
        model_directory / "forecast_feature_schema.json"
    )

    metadata_path = (
        model_directory / "forecast_model_metadata.json"
    )

    # --------------------------------------------------------
    # 1. Load and validate metadata
    # --------------------------------------------------------

    metadata = load_json_artifact(metadata_path)

    validate_forecast_metadata(metadata)

    # --------------------------------------------------------
    # 2. Verify artifact integrity
    # --------------------------------------------------------

    model_checksum = verify_artifact_integrity(
        model_path,
        metadata["artifacts"]["model_sha256"]
    )

    schema_checksum = verify_artifact_integrity(
        schema_path,
        metadata["artifacts"]["feature_schema_sha256"]
    )

    # --------------------------------------------------------
    # 3. Load and validate feature schema
    # --------------------------------------------------------

    feature_schema = load_json_artifact(schema_path)

    feature_names = validate_forecast_feature_schema(
        feature_schema
    )

    # --------------------------------------------------------
    # 4. Restore trained XGBoost model
    # --------------------------------------------------------

    model = XGBRegressor()

    model.load_model(str(model_path))

    # --------------------------------------------------------
    # 5. Validate loaded model configuration
    # --------------------------------------------------------

    booster = model.get_booster()

    actual_feature_count = booster.num_features()

    actual_boosting_rounds = (
        booster.num_boosted_rounds()
    )

    if actual_feature_count != len(feature_names):
        raise ValueError(
            "Loaded model feature count mismatch."
        )

    if actual_boosting_rounds != (
        metadata["training"]["boosting_rounds"]
    ):
        raise ValueError(
            "Loaded model boosting rounds mismatch."
        )

    if booster.feature_names != feature_names:
        raise ValueError(
            "Loaded model feature names or ordering "
            "do not match the saved schema."
        )

    # --------------------------------------------------------
    # 6. Calculate model loading time
    # --------------------------------------------------------

    loading_seconds = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # 7. Return validated model bundle
    # --------------------------------------------------------

    return {
        "model": model,
        "feature_names": feature_names,
        "feature_schema": feature_schema,
        "metadata": metadata,
        "model_sha256": model_checksum,
        "schema_sha256": schema_checksum,
        "feature_count": actual_feature_count,
        "boosting_rounds": actual_boosting_rounds,
        "loading_seconds": loading_seconds
    }

# ============================================================
# STANDALONE MODEL LOADING VALIDATION
# ============================================================

def validate_model_loading():
    """
    Test the standalone forecasting model loader.
    """

    print("\n" + "=" * 60)
    print("PRODUCTION FORECASTING MODEL LOADING")
    print("=" * 60)

    bundle = load_forecast_model()

    model = bundle["model"]
    metadata = bundle["metadata"]

    print(
        f"\nModel name: "
        f"{metadata['model_name']}"
    )

    print(
        f"Model version: "
        f"{metadata['model_version']}"
    )

    print(
        f"Model type: "
        f"{type(model).__name__}"
    )

    print(
        f"Selected configuration: "
        f"{metadata['selected_configuration']}"
    )

    print(
        f"Predictors: "
        f"{bundle['feature_count']}"
    )

    print(
        f"Boosting rounds: "
        f"{bundle['boosting_rounds']}"
    )

    print(
        f"Forecast horizon: "
        f"{metadata['forecast_horizon_days']} day"
    )

    print(
        f"Recorded test MAE: "
        f"{metadata['metrics']['mae']:,.4f}"
    )

    print(
        f"Recorded test RMSE: "
        f"{metadata['metrics']['rmse']:,.4f}"
    )

    print(
        f"Recorded test MAPE: "
        f"{metadata['metrics']['mape_percentage']:.4f}%"
    )

    print(
        f"Total loading time: "
        f"{bundle['loading_seconds']:.6f} seconds"
    )

    print("\nARTIFACT INTEGRITY:")

    print(
        f"Model SHA-256:\n"
        f"{bundle['model_sha256']}"
    )

    print(
        f"\nFeature schema SHA-256:\n"
        f"{bundle['schema_sha256']}"
    )

    print("\nFEATURE SCHEMA:")

    for position, feature in enumerate(
        bundle["feature_names"],
        start=1
    ):
        print(f"{position:02d}. {feature}")

    print("\nMODEL LOADING VALIDATION:")

    print("Metadata validation: PASSED")
    print("Model checksum: PASSED")
    print("Feature schema checksum: PASSED")
    print("Feature schema validation: PASSED")
    print("Model deserialization: PASSED")
    print("Feature count: PASSED")
    print("Feature ordering: PASSED")
    print("Boosting rounds: PASSED")

    print(
        "\nAll standalone model loading "
        "checks passed!"
    )

    print("=" * 60)

    return bundle



# ============================================================
# FORECASTING INPUT STRUCTURE VALIDATION
# ============================================================

def validate_input_structure(input_data):
    """
    Validate the basic structure of forecasting input.

    Parameters
    ----------
    input_data : pandas.DataFrame
        Input forecasting features.

    Returns
    -------
    bool
        True if input structure is valid.

    Raises
    ------
    TypeError
        If input is not a pandas DataFrame.

    ValueError
        If input is empty or contains duplicate columns.
    """

    # Check input object type.
    if not isinstance(input_data, pd.DataFrame):
        raise TypeError(
            "Forecasting input must be a pandas "
            "DataFrame."
        )

    # Reject empty input.
    if input_data.empty:
        raise ValueError(
            "Forecasting input cannot be empty."
        )

    # Detect duplicate column names.
    duplicate_columns = (
        input_data.columns[
            input_data.columns.duplicated()
        ].tolist()
    )

    if duplicate_columns:
        raise ValueError(
            f"Duplicate input columns detected: "
            f"{duplicate_columns}"
        )

    # Confirm that column names are strings.
    if not all(
        isinstance(column, str)
        for column in input_data.columns
    ):
        raise ValueError(
            "All feature column names must be strings."
        )

    return True

# ============================================================
# FORECASTING FEATURE NAME VALIDATION
# ============================================================

def validate_input_features(
    input_data,
    expected_features
):
    """
    Validate required forecasting feature names.
    """

    validate_input_structure(input_data)

    actual_features = input_data.columns.tolist()

    # Identify missing required features.
    missing_features = [
        feature
        for feature in expected_features
        if feature not in actual_features
    ]

    # Identify unexpected features.
    unexpected_features = [
        feature
        for feature in actual_features
        if feature not in expected_features
    ]

    # Reject missing or unexpected features.
    if missing_features or unexpected_features:
        raise ValueError(
            "Forecasting feature mismatch.\n"
            f"Missing features: {missing_features}\n"
            f"Unexpected features: {unexpected_features}"
        )

    # Validate total feature count.
    if len(actual_features) != len(expected_features):
        raise ValueError(
            f"Expected {len(expected_features)} features, "
            f"received {len(actual_features)}."
        )

    return True

# ============================================================
# FORECASTING NUMERIC VALUE VALIDATION
# ============================================================

def validate_input_values(
    input_data,
    expected_features
):
    """
    Validate forecasting feature values and data types.
    """

    for feature in expected_features:

        values = input_data[feature]

        # Reject missing values.
        if values.isna().any():
            raise ValueError(
                f"Missing values detected in "
                f"feature: {feature}"
            )

        # Reject non-numeric and boolean data.
        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)
        ):
            raise TypeError(
                f"Feature '{feature}' must contain "
                f"real numeric values. "
                f"Received dtype: {values.dtype}"
            )

        # Convert temporarily for numerical validation.
        numeric_values = values.to_numpy(
            dtype=np.float64
        )

        # Reject infinity and negative infinity.
        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"Non-finite values detected in "
                f"feature: {feature}"
            )

        expected_dtype = EXPECTED_FEATURE_DTYPES[
            feature
        ]

        # Validate integer-based features.
        if expected_dtype.startswith("int"):

            if not np.equal(
                numeric_values,
                np.trunc(numeric_values)
            ).all():
                raise ValueError(
                    f"Feature '{feature}' requires "
                    f"whole-number values."
                )

            # Check integer range before conversion.
            limits = np.iinfo(expected_dtype)

            upper_exclusive = (
                int(limits.max) + 1
            )

            if (
                (numeric_values < limits.min).any()
                or
                (numeric_values >= upper_exclusive).any()
            ):
                raise ValueError(
                    f"Feature '{feature}' exceeds "
                    f"the {expected_dtype} range."
                )

    return True

# ============================================================
# FORECASTING INPUT PREPARATION
# ============================================================

def prepare_forecast_input(
    input_data,
    expected_features
):
    """
    Validate and prepare forecasting model inputs.

    Returns
    -------
    pandas.DataFrame
        Validated features in the correct order
        and expected data types.
    """

    # Validate structure and required features.
    validate_input_features(
        input_data,
        expected_features
    )

    # Validate numeric values.
    validate_input_values(
        input_data,
        expected_features
    )

    # Reorder columns and protect original input.
    prepared_data = input_data.loc[
        :,
        expected_features
    ].copy()

    # Convert features to expected training data types.
    prepared_data = prepared_data.astype(
        EXPECTED_FEATURE_DTYPES
    )

    # Verify final feature ordering.
    if prepared_data.columns.tolist() != expected_features:
        raise ValueError(
            "Prepared feature ordering is incorrect."
        )

    # Verify final data types.
    for feature in expected_features:

        actual_dtype = str(
            prepared_data[feature].dtype
        )

        expected_dtype = EXPECTED_FEATURE_DTYPES[
            feature
        ]

        if actual_dtype != expected_dtype:
            raise TypeError(
                f"Data type mismatch for '{feature}'. "
                f"Expected: {expected_dtype}, "
                f"Received: {actual_dtype}"
            )

    # Verify final numerical values.
    if not np.isfinite(
        prepared_data.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Prepared input contains non-finite values."
        )

    return prepared_data

# ============================================================
# FORECASTING VALIDATION TEST DATA
# ============================================================

def create_validation_test_input(expected_features):
    """
    Create synthetic input for testing the
    forecasting input validation pipeline.
    """

    test_values = {
        feature: 10000.0
        for feature in expected_features
    }

    test_values.update({
        "month": 12,
        "quarter": 4,
        "day_of_month": 15,
        "day_of_week": 0,
        "day_of_year": 349,
        "week_of_year": 51,
        "is_weekend": 0,
        "is_month_start": 0,
        "is_month_end": 0,
        "month_sin": 0.0,
        "month_cos": 1.0,
        "day_of_week_sin": 0.0,
        "day_of_week_cos": 1.0,
        "rolling_std_7": 500.0,
        "rolling_std_14": 600.0,
        "rolling_std_28": 700.0,
        "demand_change_1": 0.0,
        "demand_change_7": 0.0,
        "demand_trend_7_28": 0.0,
        "demand_ratio_7_28": 1.0
    })

    test_input = pd.DataFrame(
        [test_values],
        columns=expected_features
    )

    return test_input

# ============================================================
# FORECASTING INPUT VALIDATION TESTS
# ============================================================

def validate_forecast_input_pipeline(bundle):
    """
    Test valid and invalid forecasting inputs.
    """

    print("\n" + "=" * 60)
    print("FORECASTING INPUT VALIDATION")
    print("=" * 60)

    expected_features = bundle["feature_names"]

    valid_input = create_validation_test_input(
        expected_features
    )

    original_input = valid_input.copy(deep=True)

    # --------------------------------------------------------
    # 1. Positive test: valid input
    # --------------------------------------------------------

    prepared_input = prepare_forecast_input(
        valid_input,
        expected_features
    )

    print("\nVALID INPUT:")

    print(
        f"Original shape: {valid_input.shape}"
    )

    print(
        f"Prepared shape: {prepared_input.shape}"
    )

    print("\nPREPARED FEATURE DATA TYPES:")

    print(
        prepared_input.dtypes.to_string()
    )

    print("\nPOSITIVE VALIDATION TESTS:")

    positive_results = {
        "Valid input acceptance":
            prepared_input.shape == (1, 35),

        "Feature ordering":
            prepared_input.columns.tolist()
            == expected_features,

        "Feature data types":
            prepared_input.dtypes.astype(str).to_dict()
            == EXPECTED_FEATURE_DTYPES,

        "Original input preservation":
            valid_input.equals(original_input),

        "Missing value validation":
            not prepared_input.isna().any().any(),

        "Finite value validation":
            np.isfinite(
                prepared_input.to_numpy(
                    dtype=np.float64
                )
            ).all()
    }

    # --------------------------------------------------------
    # 2. Positive test: shuffled feature ordering
    # --------------------------------------------------------

    shuffled_input = valid_input[
        expected_features[::-1]
    ]

    reordered_input = prepare_forecast_input(
        shuffled_input,
        expected_features
    )

    positive_results[
        "Automatic feature reordering"
    ] = reordered_input.equals(prepared_input)

    # --------------------------------------------------------
    # 3. Positive test: batch input
    # --------------------------------------------------------

    batch_input = pd.concat(
        [valid_input] * 5,
        ignore_index=True
    )

    prepared_batch = prepare_forecast_input(
        batch_input,
        expected_features
    )

    positive_results[
        "Batch input preparation"
    ] = prepared_batch.shape == (5, 35)

    # Print positive test results.
    for test_name, passed in positive_results.items():

        if not passed:
            raise AssertionError(
                f"Positive test failed: {test_name}"
            )

        print(f"{test_name}: PASSED")

    # --------------------------------------------------------
    # 4. Create invalid test cases
    # --------------------------------------------------------

    missing_feature_input = valid_input.drop(
        columns=["lag_7"]
    )

    unexpected_feature_input = valid_input.assign(
        unexpected_feature=100
    )

    duplicate_feature_input = pd.concat(
        [
            valid_input,
            valid_input[["month"]]
        ],
        axis=1
    )

    nan_input = valid_input.assign(
        lag_1=np.nan
    )

    infinity_input = valid_input.assign(
        lag_1=np.inf
    )

    negative_infinity_input = valid_input.assign(
        lag_1=-np.inf
    )

    non_numeric_input = valid_input.assign(
        month="December"
    )

    fractional_integer_input = valid_input.assign(
        month=12.5
    )

    boolean_input = valid_input.assign(
        lag_1=True
    )

    overflow_input = valid_input.assign(
        month=2**31
    )

    invalid_test_cases = {
        "Invalid object type": (
            [1, 2, 3],
            TypeError
        ),

        "Empty DataFrame": (
            pd.DataFrame(
                columns=expected_features
            ),
            ValueError
        ),

        "Missing feature": (
            missing_feature_input,
            ValueError
        ),

        "Unexpected feature": (
            unexpected_feature_input,
            ValueError
        ),

        "Duplicate feature": (
            duplicate_feature_input,
            ValueError
        ),

        "NaN value": (
            nan_input,
            ValueError
        ),

        "Positive infinity": (
            infinity_input,
            ValueError
        ),

        "Negative infinity": (
            negative_infinity_input,
            ValueError
        ),

        "Non-numeric feature": (
            non_numeric_input,
            TypeError
        ),

        "Fractional integer feature": (
            fractional_integer_input,
            ValueError
        ),

        "Boolean feature": (
            boolean_input,
            TypeError
        ),

        "Integer overflow": (
            overflow_input,
            ValueError
        )
    }

    # --------------------------------------------------------
    # 5. Execute negative validation tests
    # --------------------------------------------------------

    print("\nNEGATIVE VALIDATION TESTS:")

    negative_passed = 0

    for test_name, test_case in (
        invalid_test_cases.items()
    ):

        invalid_input, expected_error = test_case

        try:

            prepare_forecast_input(
                invalid_input,
                expected_features
            )

        except expected_error:

            negative_passed += 1

            print(
                f"{test_name}: PASSED "
                f"(correctly rejected)"
            )

        else:

            raise AssertionError(
                f"Invalid input was accepted: "
                f"{test_name}"
            )

    # --------------------------------------------------------
    # 6. Final validation summary
    # --------------------------------------------------------

    positive_passed = sum(
        bool(result)
        for result in positive_results.values()
    )

    total_passed = (
        positive_passed + negative_passed
    )

    total_tests = (
        len(positive_results)
        + len(invalid_test_cases)
    )

    print("\nINPUT VALIDATION SUMMARY:")

    print(
        f"Positive tests: "
        f"{positive_passed}/"
        f"{len(positive_results)}"
    )

    print(
        f"Negative tests: "
        f"{negative_passed}/"
        f"{len(invalid_test_cases)}"
    )

    print(
        f"Total tests passed: "
        f"{total_passed}/{total_tests}"
    )

    print(
        "\nAll forecasting input validation "
        "checks passed!"
    )

    print("=" * 60)

    return prepared_input

# ============================================================
# FORECASTING PREDICTION OUTPUT VALIDATION
# ============================================================

def validate_prediction_output(
    predictions,
    expected_rows
):
    """
    Validate predictions generated by the
    trained forecasting model.

    Parameters
    ----------
    predictions : numpy.ndarray
        Predictions returned by XGBoost.

    expected_rows : int
        Expected number of predictions.

    Returns
    -------
    numpy.ndarray
        Validated prediction values.
    """

    # Convert predictions to a NumPy array.
    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    # Ensure predictions are one-dimensional.
    if predictions.ndim != 1:
        raise ValueError(
            "Forecast predictions must be "
            "one-dimensional."
        )

    # Verify prediction count.
    if len(predictions) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} predictions, "
            f"received {len(predictions)}."
        )

    # Reject NaN and infinite predictions.
    if not np.isfinite(predictions).all():
        raise ValueError(
            "Forecast predictions contain "
            "non-finite values."
        )

    # Daily request counts cannot be negative.
    if (predictions < 0).any():
        raise ValueError(
            "Negative demand predictions detected."
        )

    return predictions
# ============================================================
# FORECASTING INFERENCE ENGINE
# ============================================================

class ForecastInference:
    """
    Reusable inference engine for the trained
    NYC 311 demand forecasting model.

    Responsibilities:
        - Load trained model artifacts
        - Prepare and validate input features
        - Generate single and batch predictions
        - Validate prediction outputs
        - Provide model metadata
        - Measure inference execution time
    """

    def __init__(self, model_bundle=None):
        """
        Initialize the forecasting inference engine.

        An existing validated model bundle can be
        supplied to avoid loading the model again.
        """

        if model_bundle is None:

            model_bundle = load_forecast_model()

        self.model = model_bundle["model"]

        self.feature_names = list(
            model_bundle["feature_names"]
        )

        self.feature_schema = (
            model_bundle["feature_schema"]
        )

        self.metadata = model_bundle["metadata"]

        self.model_version = (
            self.metadata["model_version"]
        )

        self.forecast_horizon = (
            self.metadata["forecast_horizon_days"]
        )

        self.feature_count = len(
            self.feature_names
        )

        self.loading_seconds = (
            model_bundle["loading_seconds"]
        )

    def get_model_information(self):
        """
        Return forecasting model information.
        """

        return {
            "model_name":
                self.metadata["model_name"],

            "model_version":
                self.model_version,

            "model_type":
                type(self.model).__name__,

            "feature_count":
                self.feature_count,

            "forecast_horizon_days":
                self.forecast_horizon,

            "loading_seconds":
                self.loading_seconds,

            "test_mae":
                self.metadata["metrics"]["mae"],

            "test_rmse":
                self.metadata["metrics"]["rmse"],

            "test_mape_percentage":
                self.metadata["metrics"][
                    "mape_percentage"
                ]
        }
    def predict_batch(self, input_data):
        """
        Generate predictions for one or more
        forecasting observations.

        Parameters
        ----------
        input_data : pandas.DataFrame
            Forecasting input features.

        Returns
        -------
        dict
            Predictions and inference information.
        """

        total_start_time = time.perf_counter()

        # ----------------------------------------------------
        # 1. Prepare and validate input features
        # ----------------------------------------------------

        preparation_start_time = (
            time.perf_counter()
        )

        prepared_data = prepare_forecast_input(
            input_data,
            self.feature_names
        )

        preparation_seconds = (
            time.perf_counter()
            - preparation_start_time
        )

        # ----------------------------------------------------
        # 2. Generate model predictions
        # ----------------------------------------------------

        prediction_start_time = (
            time.perf_counter()
        )

        raw_predictions = self.model.predict(
            prepared_data
        )

        prediction_seconds = (
            time.perf_counter()
            - prediction_start_time
        )

        # ----------------------------------------------------
        # 3. Validate prediction outputs
        # ----------------------------------------------------

        predictions = validate_prediction_output(
            raw_predictions,
            expected_rows=len(prepared_data)
        )

        # ----------------------------------------------------
        # 4. Calculate total inference time
        # ----------------------------------------------------

        total_seconds = (
            time.perf_counter()
            - total_start_time
        )

        # ----------------------------------------------------
        # 5. Return prediction results
        # ----------------------------------------------------

        return {
            "model_version":
                self.model_version,

            "forecast_horizon_days":
                self.forecast_horizon,

            "prediction_count":
                len(predictions),

            "feature_count":
                self.feature_count,

            "predictions":
                predictions.tolist(),

            "preparation_seconds":
                preparation_seconds,

            "prediction_seconds":
                prediction_seconds,

            "total_inference_seconds":
                total_seconds
        }
    def predict_single(self, input_data):
        """
        Generate a prediction for exactly one
        forecasting observation.
        """

        # Validate input object type.
        if not isinstance(
            input_data,
            pd.DataFrame
        ):
            raise TypeError(
                "Single prediction input must "
                "be a pandas DataFrame."
            )

        # Require exactly one observation.
        if len(input_data) != 1:
            raise ValueError(
                "Single prediction requires "
                "exactly one observation."
            )

        # Reuse the batch prediction pipeline.
        batch_result = self.predict_batch(
            input_data
        )

        predicted_demand = float(
            batch_result["predictions"][0]
        )

        return {
            "model_version":
                self.model_version,

            "forecast_horizon_days":
                self.forecast_horizon,

            "predicted_demand":
                predicted_demand,

            "predicted_request_count":
                int(round(predicted_demand)),

            "feature_count":
                self.feature_count,

            "preparation_seconds":
                batch_result[
                    "preparation_seconds"
                ],

            "prediction_seconds":
                batch_result[
                    "prediction_seconds"
                ],

            "total_inference_seconds":
                batch_result[
                    "total_inference_seconds"
                ]
        }
    def predict_next_day(self, history):
        """
        Generate a next-day demand forecast
        using actual historical observations.
        """

        start_time = time.perf_counter()

        # Generate historical forecasting features.
        forecast_date, prepared_features = (
            generate_forecast_features(
                history,
                self.feature_names
            )
        )

        feature_generation_seconds = (
            time.perf_counter() - start_time
        )

        # Generate model prediction.
        prediction_result = self.predict_single(
            prepared_features
        )

        total_seconds = (
            time.perf_counter() - start_time
        )

        return {
            "forecast_date":
                forecast_date.strftime("%Y-%m-%d"),

            "history_end_date":
                (
                    forecast_date
                    - pd.Timedelta(days=1)
                ).strftime("%Y-%m-%d"),

            "model_version":
                self.model_version,

            "forecast_horizon_days":
                self.forecast_horizon,

            "predicted_demand":
                prediction_result[
                    "predicted_demand"
                ],

            "predicted_request_count":
                prediction_result[
                    "predicted_request_count"
                ],

            "feature_count":
                self.feature_count,

            "feature_generation_seconds":
                feature_generation_seconds,

            "prediction_seconds":
                prediction_result[
                    "prediction_seconds"
                ],

            "total_inference_seconds":
                total_seconds
        }

# ============================================================
# FORECASTING PREDICTION ENGINE VALIDATION
# ============================================================

def validate_forecast_prediction_engine(bundle):
    """
    Validate single and batch prediction functionality.
    """

    print("\n" + "=" * 60)
    print("FORECASTING PREDICTION ENGINE")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Initialize inference engine
    # --------------------------------------------------------

    engine = ForecastInference(
        model_bundle=bundle
    )

    model_information = (
        engine.get_model_information()
    )

    print("\nMODEL INFORMATION:")

    for key, value in model_information.items():

        print(f"{key}: {value}")

    # --------------------------------------------------------
    # 2. Create synthetic test observation
    # --------------------------------------------------------

    test_input = create_validation_test_input(
        engine.feature_names
    )

    original_input = test_input.copy(
        deep=True
    )

    # --------------------------------------------------------
    # 3. Test single prediction
    # --------------------------------------------------------

    single_result = engine.predict_single(
        test_input
    )

    print("\nSINGLE PREDICTION:")

    print(
        f"Input shape: {test_input.shape}"
    )

    print(
        f"Predicted demand: "
        f"{single_result['predicted_demand']:,.4f}"
    )

    print(
        f"Predicted request count: "
        f"{single_result['predicted_request_count']:,}"
    )

    print(
        f"Model prediction time: "
        f"{single_result['prediction_seconds']:.6f} "
        f"seconds"
    )

    print(
        f"Total inference time: "
        f"{single_result['total_inference_seconds']:.6f} "
        f"seconds"
    )

    # --------------------------------------------------------
    # 4. Test batch prediction
    # --------------------------------------------------------

    batch_input = pd.concat(
        [test_input] * 5,
        ignore_index=True
    )

    batch_result = engine.predict_batch(
        batch_input
    )

    batch_predictions = np.asarray(
        batch_result["predictions"]
    )

    print("\nBATCH PREDICTION:")

    print(
        f"Input shape: {batch_input.shape}"
    )

    print(
        f"Prediction count: "
        f"{batch_result['prediction_count']}"
    )

    print("\nBatch predictions:")

    for position, prediction in enumerate(
        batch_predictions,
        start=1
    ):

        print(
            f"Observation {position}: "
            f"{prediction:,.4f}"
        )

    print(
        f"\nBatch prediction time: "
        f"{batch_result['prediction_seconds']:.6f} "
        f"seconds"
    )

    print(
        f"Total batch inference time: "
        f"{batch_result['total_inference_seconds']:.6f} "
        f"seconds"
    )

    # --------------------------------------------------------
    # 5. Test direct model prediction consistency
    # --------------------------------------------------------

    prepared_input = prepare_forecast_input(
        test_input,
        engine.feature_names
    )

    direct_prediction = float(
        bundle["model"].predict(
            prepared_input
        )[0]
    )

    # --------------------------------------------------------
    # 6. Test repeated prediction reproducibility
    # --------------------------------------------------------

    repeated_result = engine.predict_single(
        test_input
    )

    # --------------------------------------------------------
    # 7. Test shuffled feature ordering
    # --------------------------------------------------------

    shuffled_input = test_input[
        engine.feature_names[::-1]
    ]

    shuffled_result = engine.predict_single(
        shuffled_input
    )

    # --------------------------------------------------------
    # 8. Validate prediction results
    # --------------------------------------------------------

    positive_results = {

        "Engine initialization":
            isinstance(
                engine.model,
                XGBRegressor
            ),

        "Single prediction":
            np.isfinite(
                single_result["predicted_demand"]
            ),

        "Batch prediction count":
            len(batch_predictions) == 5,

        "Non-negative predictions":
            (batch_predictions >= 0).all(),

        "Finite batch predictions":
            np.isfinite(
                batch_predictions
            ).all(),

        "Single and batch consistency":
            np.allclose(
                batch_predictions,
                single_result["predicted_demand"],
                rtol=0,
                atol=1e-6
            ),

        "Direct model consistency":
            np.isclose(
                direct_prediction,
                single_result["predicted_demand"],
                rtol=0,
                atol=1e-6
            ),

        "Prediction reproducibility":
            np.isclose(
                repeated_result["predicted_demand"],
                single_result["predicted_demand"],
                rtol=0,
                atol=1e-6
            ),

        "Shuffled feature consistency":
            np.isclose(
                shuffled_result["predicted_demand"],
                single_result["predicted_demand"],
                rtol=0,
                atol=1e-6
            ),

        "Original input preservation":
            test_input.equals(original_input),

        "Model version consistency":
            single_result["model_version"]
            == bundle["metadata"]["model_version"],

        "Forecast horizon consistency":
            single_result["forecast_horizon_days"]
            == 1,

        "Prediction timing":
            single_result["prediction_seconds"] >= 0
            and
            single_result["total_inference_seconds"]
            >= single_result["prediction_seconds"],

        "Rounded request count":
            single_result["predicted_request_count"]
            == int(
                round(
                    single_result["predicted_demand"]
                )
            )
    }

    print("\nPOSITIVE PREDICTION TESTS:")

    for test_name, passed in positive_results.items():

        if not passed:

            raise AssertionError(
                f"Prediction test failed: "
                f"{test_name}"
            )

        print(f"{test_name}: PASSED")

    # --------------------------------------------------------
    # 9. Test invalid prediction requests
    # --------------------------------------------------------

    invalid_test_cases = {

        "Multiple rows in single prediction": (
            lambda: engine.predict_single(
                batch_input
            ),
            ValueError
        ),

        "Invalid single input type": (
            lambda: engine.predict_single(
                [1, 2, 3]
            ),
            TypeError
        ),

        "Empty batch input": (
            lambda: engine.predict_batch(
                pd.DataFrame(
                    columns=engine.feature_names
                )
            ),
            ValueError
        ),

        "Missing feature in prediction input": (
            lambda: engine.predict_batch(
                test_input.drop(
                    columns=["lag_7"]
                )
            ),
            ValueError
        ),

        "Negative prediction output": (
            lambda: validate_prediction_output(
                np.array([-100.0]),
                expected_rows=1
            ),
            ValueError
        ),

        "NaN prediction output": (
            lambda: validate_prediction_output(
                np.array([np.nan]),
                expected_rows=1
            ),
            ValueError
        ),

        "Infinite prediction output": (
            lambda: validate_prediction_output(
                np.array([np.inf]),
                expected_rows=1
            ),
            ValueError
        ),

        "Incorrect prediction count": (
            lambda: validate_prediction_output(
                np.array([100.0, 200.0]),
                expected_rows=1
            ),
            ValueError
        ),

        "Incorrect prediction dimensions": (
            lambda: validate_prediction_output(
                np.array([[100.0]]),
                expected_rows=1
            ),
            ValueError
        )
    }

    print("\nNEGATIVE PREDICTION TESTS:")

    negative_passed = 0

    for test_name, test_case in (
        invalid_test_cases.items()
    ):

        test_function, expected_error = (
            test_case
        )

        try:

            test_function()

        except expected_error:

            negative_passed += 1

            print(
                f"{test_name}: PASSED "
                f"(correctly rejected)"
            )

        else:

            raise AssertionError(
                f"Invalid prediction request "
                f"was accepted: {test_name}"
            )

    # --------------------------------------------------------
    # 10. Final validation summary
    # --------------------------------------------------------

    positive_passed = sum(
        bool(result)
        for result in positive_results.values()
    )

    total_passed = (
        positive_passed + negative_passed
    )

    total_tests = (
        len(positive_results)
        + len(invalid_test_cases)
    )

    print("\nPREDICTION ENGINE SUMMARY:")

    print(
        f"Positive tests: "
        f"{positive_passed}/"
        f"{len(positive_results)}"
    )

    print(
        f"Negative tests: "
        f"{negative_passed}/"
        f"{len(invalid_test_cases)}"
    )

    print(
        f"Total tests passed: "
        f"{total_passed}/{total_tests}"
    )

    print(
        "\nAll forecasting prediction "
        "engine checks passed!"
    )

    print("=" * 60)

    return engine

# ============================================================
# HISTORICAL DEMAND VALIDATION
# ============================================================

def validate_historical_demand(history):
    """
    Validate historical daily demand before
    generating forecasting features.
    """

    if not isinstance(history, pd.DataFrame):
        raise TypeError(
            "Historical demand must be a DataFrame."
        )

    if history.empty:
        raise ValueError(
            "Historical demand cannot be empty."
        )

    required_columns = [
        "request_date",
        "total_requests"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in history.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing historical columns: "
            f"{missing_columns}"
        )

    if history.columns.duplicated().any():
        raise ValueError(
            "Duplicate historical columns detected."
        )

    # Preserve the original DataFrame.
    history = history[
        required_columns
    ].copy()

    # Convert historical dates.
    history["request_date"] = pd.to_datetime(
        history["request_date"],
        errors="raise"
    )

    if history["request_date"].isna().any():
        raise ValueError(
            "Missing historical dates detected."
        )

    if history["request_date"].dt.tz is not None:
        raise ValueError(
            "Historical dates must be timezone-naive."
        )

    if not history["request_date"].eq(
        history["request_date"].dt.normalize()
    ).all():
        raise ValueError(
            "Historical dates must represent "
            "complete calendar days."
        )

    # Arrange observations chronologically.
    history = history.sort_values(
        "request_date"
    ).reset_index(drop=True)

    # Reject duplicate dates.
    if history["request_date"].duplicated().any():
        raise ValueError(
            "Duplicate historical dates detected."
        )

    # Require sufficient historical observations.
    if len(history) < MIN_HISTORY_DAYS:
        raise ValueError(
            f"At least {MIN_HISTORY_DAYS} "
            f"historical days are required."
        )

    # Verify chronological continuity.
    date_differences = (
        history["request_date"]
        .diff()
        .dropna()
    )

    if not date_differences.eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError(
            "Historical demand contains missing "
            "calendar days."
        )

    demand = history["total_requests"]

    # Validate demand data type.
    if (
        not pd.api.types.is_numeric_dtype(demand)
        or pd.api.types.is_bool_dtype(demand)
        or pd.api.types.is_complex_dtype(demand)
    ):
        raise TypeError(
            "Historical demand must be real numeric data."
        )

    if demand.isna().any():
        raise ValueError(
            "Missing historical demand detected."
        )

    demand_values = demand.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(demand_values).all():
        raise ValueError(
            "Non-finite historical demand detected."
        )

    if (demand_values < 0).any():
        raise ValueError(
            "Historical demand cannot be negative."
        )

    if not np.equal(
        demand_values,
        np.trunc(demand_values)
    ).all():
        raise ValueError(
            "Historical request counts must "
            "be whole numbers."
        )

    return history

# ============================================================
# HISTORICAL DEMAND LOADING
# ============================================================

def load_historical_demand(
    file_path=DAILY_DEMAND_PATH
):
    """
    Load and validate historical daily demand.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Historical demand dataset not found: "
            f"{file_path}"
        )

    history = pd.read_parquet(
        file_path
    )

    history = validate_historical_demand(
        history
    )

    return history

# ============================================================
# HISTORICAL FORECASTING FEATURE GENERATION
# ============================================================

def generate_forecast_features(
    history,
    expected_features
):
    """
    Generate next-day forecasting features using
    the original Day 4 training formulas.

    Only historical demand observations are used.
    """

    history = validate_historical_demand(
        history
    )

    # Determine the next forecast date.
    last_date = history[
        "request_date"
    ].iloc[-1]

    forecast_date = (
        last_date + pd.Timedelta(days=1)
    )

    # Add the forecast date without its target value.
    future_row = pd.DataFrame({
        "request_date": [forecast_date],
        "total_requests": [np.nan]
    })

    forecast_df = pd.concat(
        [history, future_row],
        ignore_index=True
    )

    # --------------------------------------------------------
    # 1. Calendar features
    # --------------------------------------------------------

    dates = forecast_df["request_date"].dt

    forecast_df["month"] = dates.month

    forecast_df["quarter"] = dates.quarter

    forecast_df["day_of_month"] = dates.day

    forecast_df["day_of_week"] = (
        dates.day_of_week + 1
    )

    forecast_df["day_of_year"] = (
        dates.day_of_year
    )

    forecast_df["week_of_year"] = (
        dates.isocalendar().week.astype(int)
    )

    forecast_df["is_weekend"] = (
        forecast_df["day_of_week"] >= 6
    ).astype(int)

    forecast_df["is_month_start"] = (
        dates.is_month_start.astype(int)
    )

    forecast_df["is_month_end"] = (
        dates.is_month_end.astype(int)
    )

    # --------------------------------------------------------
    # 2. Cyclical features
    # --------------------------------------------------------

    forecast_df["month_sin"] = np.sin(
        2 * np.pi
        * (forecast_df["month"] - 1)
        / 12
    )

    forecast_df["month_cos"] = np.cos(
        2 * np.pi
        * (forecast_df["month"] - 1)
        / 12
    )

    forecast_df["day_of_week_sin"] = np.sin(
        2 * np.pi
        * (forecast_df["day_of_week"] - 1)
        / 7
    )

    forecast_df["day_of_week_cos"] = np.cos(
        2 * np.pi
        * (forecast_df["day_of_week"] - 1)
        / 7
    )

    # --------------------------------------------------------
    # 3. Historical lag features
    # --------------------------------------------------------

    lag_periods = [
        1, 2, 3, 7, 14, 28
    ]

    for lag in lag_periods:

        forecast_df[f"lag_{lag}"] = (
            forecast_df["total_requests"]
            .shift(lag)
        )

    # --------------------------------------------------------
    # 4. Rolling statistical features
    # --------------------------------------------------------

    historical_demand = (
        forecast_df["total_requests"]
        .shift(1)
    )

    rolling_windows = [
        7, 14, 28
    ]

    for window in rolling_windows:

        rolling = historical_demand.rolling(
            window=window,
            min_periods=window
        )

        forecast_df[
            f"rolling_mean_{window}"
        ] = rolling.mean()

        forecast_df[
            f"rolling_std_{window}"
        ] = rolling.std(ddof=1)

        forecast_df[
            f"rolling_min_{window}"
        ] = rolling.min()

        forecast_df[
            f"rolling_max_{window}"
        ] = rolling.max()

    # --------------------------------------------------------
    # 5. Historical demand trend features
    # --------------------------------------------------------

    forecast_df["demand_change_1"] = (
        forecast_df["lag_1"]
        - forecast_df["lag_2"]
    )

    forecast_df["demand_change_7"] = (
        forecast_df["lag_1"]
        - forecast_df["lag_7"]
    )

    forecast_df["demand_trend_7_28"] = (
        forecast_df["rolling_mean_7"]
        - forecast_df["rolling_mean_28"]
    )

    forecast_df["demand_ratio_7_28"] = (
        forecast_df["rolling_mean_7"]
        / forecast_df["rolling_mean_28"].replace(
            0, np.nan
        )
    )

    # --------------------------------------------------------
    # 6. Extract the next-day feature row
    # --------------------------------------------------------

    next_day_features = forecast_df.loc[
        forecast_df["request_date"] == forecast_date,
        expected_features
    ].copy()

    next_day_features = (
        next_day_features.reset_index(drop=True)
    )

    # Reuse Task 5.8D input validation.
    prepared_features = prepare_forecast_input(
        next_day_features,
        expected_features
    )

    return forecast_date, prepared_features

# ============================================================
# TRAINING-SERVING FEATURE PARITY VALIDATION
# ============================================================

def validate_forecast_feature_parity(
    history,
    expected_features
):
    """
    Compare standalone inference features against
    the original saved training features.
    """

    print("\n" + "=" * 60)
    print("FORECASTING FEATURE PARITY VALIDATION")
    print("=" * 60)

    start_time = time.perf_counter()

    if not FORECAST_FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Forecast feature dataset not found: "
            f"{FORECAST_FEATURES_PATH}"
        )

    history = validate_historical_demand(
        history
    )

    reference_df = pd.read_parquet(
        FORECAST_FEATURES_PATH
    )

    reference_df["request_date"] = (
        pd.to_datetime(
            reference_df["request_date"]
        )
    )

    reference_df = reference_df.sort_values(
        "request_date"
    ).reset_index(drop=True)

    if reference_df.empty:
        raise ValueError(
            "Reference feature dataset is empty."
        )

    if reference_df["request_date"].isna().any():
        raise ValueError(
            "Missing reference dates detected."
        )

    if reference_df["request_date"].duplicated().any():
        raise ValueError(
            "Duplicate reference dates detected."
        )

    # Track feature comparison results.
    checked_rows = 0

    mismatched_rows = 0

    max_absolute_difference = 0.0

    feature_max_differences = {
        feature: 0.0
        for feature in expected_features
    }

    # Regenerate features independently for each date.
    for _, reference_row in reference_df.iterrows():

        target_date = reference_row[
            "request_date"
        ]

        # Exclude target-day and future demand.
        historical_subset = history.loc[
            history["request_date"] < target_date
        ].copy()

        generated_date, generated_features = (
            generate_forecast_features(
                historical_subset,
                expected_features
            )
        )

        if generated_date != target_date:
            raise AssertionError(
                f"Forecast date mismatch: "
                f"{target_date}"
            )

        expected_values = (
            reference_row[expected_features]
            .to_numpy(dtype=np.float64)
        )

        generated_values = (
            generated_features.iloc[0]
            .to_numpy(dtype=np.float64)
        )

        if not np.isfinite(expected_values).all():
            raise ValueError(
                f"Invalid reference features "
                f"for {target_date}"
            )

        differences = np.abs(
            expected_values - generated_values
        )

        row_max_difference = float(
            differences.max()
        )

        max_absolute_difference = max(
            max_absolute_difference,
            row_max_difference
        )

        for feature, difference in zip(
            expected_features,
            differences
        ):

            feature_max_differences[feature] = max(
                feature_max_differences[feature],
                float(difference)
            )

        if not np.allclose(
            expected_values,
            generated_values,
            rtol=1e-10,
            atol=1e-8
        ):

            mismatched_rows += 1

            print(
                f"Feature mismatch: "
                f"{target_date.date()}"
            )

        checked_rows += 1

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    print("\nFEATURE PARITY SUMMARY:")

    print(
        f"Reference observations: "
        f"{len(reference_df)}"
    )

    print(
        f"Compared observations: "
        f"{checked_rows}"
    )

    print(
        f"Features per observation: "
        f"{len(expected_features)}"
    )

    print(
        f"Total feature values compared: "
        f"{checked_rows * len(expected_features):,}"
    )

    print(
        f"Mismatched observations: "
        f"{mismatched_rows}"
    )

    print(
        f"Maximum absolute difference: "
        f"{max_absolute_difference:.12f}"
    )

    print(
        f"Validation time: "
        f"{elapsed_seconds:.4f} seconds"
    )

    print("\nFEATURE-LEVEL MAXIMUM DIFFERENCES:")

    for feature, difference in (
        feature_max_differences.items()
    ):

        print(
            f"{feature}: "
            f"{difference:.12f}"
        )

    if mismatched_rows != 0:
        raise AssertionError(
            "Training-serving feature parity failed."
        )

    if checked_rows != len(reference_df):
        raise AssertionError(
            "Incomplete feature parity validation."
        )

    print(
        "\nTraining-serving feature parity: PASSED"
    )

    print(
        "All historical feature parity checks passed!"
    )

    print("=" * 60)

    return {
        "reference_observations":
            len(reference_df),

        "compared_observations":
            checked_rows,

        "mismatched_observations":
            mismatched_rows,

        "feature_count":
            len(expected_features),

        "max_absolute_difference":
            max_absolute_difference,

        "validation_seconds":
            elapsed_seconds
    }


# ============================================================
# NEXT-DAY FORECAST VALIDATION
# ============================================================

def validate_next_day_forecast(engine):
    """
    Validate historical feature generation and
    next-day forecasting.
    """

    print("\n" + "=" * 60)
    print("HISTORICAL DEMAND DATA")
    print("=" * 60)

    history = load_historical_demand()

    original_history = history.copy(
        deep=True
    )

    print(
        f"\nHistorical observations: "
        f"{len(history)}"
    )

    print(
        f"Start date: "
        f"{history['request_date'].min().date()}"
    )

    print(
        f"End date: "
        f"{history['request_date'].max().date()}"
    )

    print(
        f"Total historical requests: "
        f"{history['total_requests'].sum():,}"
    )

    print("\nLATEST 7 DAYS OF HISTORICAL DEMAND:")

    print(
        history.tail(7).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 1. Validate training-serving feature parity
    # --------------------------------------------------------

    parity_result = (
        validate_forecast_feature_parity(
            history,
            engine.feature_names
        )
    )

    # --------------------------------------------------------
    # 2. Generate next-day features
    # --------------------------------------------------------

    forecast_date, next_day_features = (
        generate_forecast_features(
            history,
            engine.feature_names
        )
    )

    print("\n" + "=" * 60)
    print("NEXT-DAY FORECASTING FEATURES")
    print("=" * 60)

    print(
        f"\nForecast date: "
        f"{forecast_date.date()}"
    )

    print(
        f"Generated feature shape: "
        f"{next_day_features.shape}"
    )

    print("\nGENERATED FEATURE VALUES:")

    print(
        next_day_features.iloc[0]
        .to_string()
    )

    # --------------------------------------------------------
    # 3. Generate next-day prediction
    # --------------------------------------------------------

    forecast_result = engine.predict_next_day(
        history
    )

    print("\n" + "=" * 60)
    print("NEXT-DAY DEMAND FORECAST")
    print("=" * 60)

    print(
        "\nForecast type: "
        "Historical cutoff demonstration"
    )

    print(
        f"History end date: "
        f"{forecast_result['history_end_date']}"
    )

    print(
        f"Forecast date: "
        f"{forecast_result['forecast_date']}"
    )

    print(
        f"Forecast horizon: "
        f"{forecast_result['forecast_horizon_days']} day"
    )

    print(
        f"Predicted demand: "
        f"{forecast_result['predicted_demand']:,.4f}"
    )

    print(
        f"Predicted request count: "
        f"{forecast_result['predicted_request_count']:,}"
    )

    print(
        f"Feature generation time: "
        f"{forecast_result['feature_generation_seconds']:.6f} "
        f"seconds"
    )

    print(
        f"Model prediction time: "
        f"{forecast_result['prediction_seconds']:.6f} "
        f"seconds"
    )

    print(
        f"Total inference time: "
        f"{forecast_result['total_inference_seconds']:.6f} "
        f"seconds"
    )

    # --------------------------------------------------------
    # 4. Validate next-day forecasting
    # --------------------------------------------------------

    direct_result = engine.predict_single(
        next_day_features
    )

    expected_date = (
        history["request_date"].max()
        + pd.Timedelta(days=1)
    )

    positive_results = {

        "Historical demand loading":
            not history.empty,

        "Minimum historical observations":
            len(history) >= MIN_HISTORY_DAYS,

        "Historical date continuity":
            history["request_date"]
            .diff()
            .dropna()
            .eq(pd.Timedelta(days=1))
            .all(),

        "Training-serving feature parity":
            parity_result[
                "mismatched_observations"
            ] == 0,

        "Next-day date alignment":
            forecast_date == expected_date,

        "Forecast feature count":
            next_day_features.shape == (1, 35),

        "Feature ordering":
            next_day_features.columns.tolist()
            == engine.feature_names,

        "Latest demand lag":
            np.isclose(
                next_day_features["lag_1"].iloc[0],
                history["total_requests"].iloc[-1]
            ),

        "Historical lag 28":
            np.isclose(
                next_day_features["lag_28"].iloc[0],
                history["total_requests"].iloc[-28]
            ),

        "Seven-day rolling mean":
            np.isclose(
                next_day_features[
                    "rolling_mean_7"
                ].iloc[0],
                history["total_requests"].tail(7).mean()
            ),

        "Twenty-eight-day rolling mean":
            np.isclose(
                next_day_features[
                    "rolling_mean_28"
                ].iloc[0],
                history["total_requests"].tail(28).mean()
            ),

        "Finite generated features":
            np.isfinite(
                next_day_features.to_numpy(
                    dtype=np.float64
                )
            ).all(),

        "Non-negative forecast":
            forecast_result["predicted_demand"] >= 0,

        "Finite forecast":
            np.isfinite(
                forecast_result["predicted_demand"]
            ),

        "Direct prediction consistency":
            np.isclose(
                forecast_result["predicted_demand"],
                direct_result["predicted_demand"],
                rtol=0,
                atol=1e-6
            ),

        "Original history preservation":
            history.equals(original_history)
    }

    print("\nPOSITIVE NEXT-DAY FORECAST TESTS:")

    for test_name, passed in (
        positive_results.items()
    ):

        if not passed:
            raise AssertionError(
                f"Next-day forecast test failed: "
                f"{test_name}"
            )

        print(f"{test_name}: PASSED")

    # --------------------------------------------------------
    # 5. Test invalid historical inputs
    # --------------------------------------------------------

    duplicate_history = pd.concat(
        [history, history.tail(1)],
        ignore_index=True
    )

    missing_date_history = history.drop(
        index=history.index[-10]
    )

    negative_history = history.copy()

    negative_history.loc[
        negative_history.index[-1],
        "total_requests"
    ] = -100

    missing_demand_history = history.copy()

    missing_demand_history["total_requests"] = (
        missing_demand_history[
            "total_requests"
        ].astype(float)
    )

    missing_demand_history.loc[
        missing_demand_history.index[-1],
        "total_requests"
    ] = np.nan

    zero_history = history.assign(
        total_requests=0
    )

    invalid_test_cases = {

        "Insufficient historical observations":
            history.tail(27),

        "Duplicate historical dates":
            duplicate_history,

        "Missing calendar date":
            missing_date_history,

        "Negative historical demand":
            negative_history,

        "Missing historical demand":
            missing_demand_history,

        "Undefined historical demand ratio":
            zero_history
    }

    print("\nNEGATIVE NEXT-DAY FORECAST TESTS:")

    negative_passed = 0

    for test_name, invalid_history in (
        invalid_test_cases.items()
    ):

        try:

            engine.predict_next_day(
                invalid_history
            )

        except ValueError:

            negative_passed += 1

            print(
                f"{test_name}: PASSED "
                f"(correctly rejected)"
            )

        else:

            raise AssertionError(
                f"Invalid historical input accepted: "
                f"{test_name}"
            )

    # --------------------------------------------------------
    # 6. Final validation summary
    # --------------------------------------------------------

    positive_passed = sum(
        bool(result)
        for result in positive_results.values()
    )

    total_passed = (
        positive_passed + negative_passed
    )

    total_tests = (
        len(positive_results)
        + len(invalid_test_cases)
    )

    print("\nNEXT-DAY FORECAST SUMMARY:")

    print(
        f"Positive tests: "
        f"{positive_passed}/"
        f"{len(positive_results)}"
    )

    print(
        f"Negative tests: "
        f"{negative_passed}/"
        f"{len(invalid_test_cases)}"
    )

    print(
        f"Total tests passed: "
        f"{total_passed}/{total_tests}"
    )

    print(
        "\nAll next-day forecasting checks passed!"
    )

    print("=" * 60)

    return forecast_result



# ============================================================
# REFERENCE FORECAST PREDICTION LOADING
# ============================================================

def load_reference_forecast_predictions():
    """
    Load and validate the original notebook's
    saved test predictions.
    """

    if not REFERENCE_PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Reference prediction report not found: "
            f"{REFERENCE_PREDICTIONS_PATH}"
        )

    reference = pd.read_csv(
        REFERENCE_PREDICTIONS_PATH
    )

    required_columns = [
        "request_date",
        "actual_demand",
        "xgboost_prediction",
        "xgboost_residual",
        "xgboost_absolute_error",
        "xgboost_ape"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in reference.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing reference columns: "
            f"{missing_columns}"
        )

    reference = reference[
        required_columns
    ].copy()

    # Convert reference dates.

    reference["request_date"] = pd.to_datetime(
        reference["request_date"],
        errors="raise"
    )

    # Reject missing values.

    if reference.isna().any().any():
        raise ValueError(
            "Missing reference prediction values."
        )

    # Arrange observations chronologically.

    reference = reference.sort_values(
        "request_date"
    ).reset_index(drop=True)

    # Verify unique test dates.

    if reference["request_date"].duplicated().any():
        raise ValueError(
            "Duplicate reference test dates."
        )

    # Verify the original test period.

    expected_dates = pd.date_range(
        start="2025-11-11",
        end="2025-12-31",
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(
        reference["request_date"]
    )

    if not actual_dates.equals(expected_dates):
        raise ValueError(
            "Reference test dates do not match "
            "the original test period."
        )

    # Verify numeric reference values.

    numeric_columns = [
        column
        for column in required_columns
        if column != "request_date"
    ]

    for column in numeric_columns:

        reference[column] = pd.to_numeric(
            reference[column],
            errors="raise"
        )

    numeric_values = reference[
        numeric_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Non-finite reference values detected."
        )

    if (reference["actual_demand"] <= 0).any():
        raise ValueError(
            "Actual test demand must be positive "
            "for MAPE calculation."
        )

    return reference

# ============================================================
# HISTORICAL END-TO-END FORECASTING
# ============================================================

def generate_historical_test_predictions(
    engine,
    history,
    reference
):
    """
    Reproduce the original 51 test predictions
    using rolling one-step-ahead inference.

    Only actual demand observations before each
    forecast date are supplied to the model.
    """

    history = validate_historical_demand(
        history
    )

    results = []

    for _, reference_row in reference.iterrows():

        target_date = reference_row[
            "request_date"
        ]

        # Exclude target-day and future demand.

        historical_subset = history.loc[
            history["request_date"] < target_date
        ].copy()

        if historical_subset.empty:
            raise ValueError(
                f"No history available for "
                f"{target_date.date()}"
            )

        historical_cutoff = historical_subset[
            "request_date"
        ].max()

        expected_cutoff = (
            target_date - pd.Timedelta(days=1)
        )

        if historical_cutoff != expected_cutoff:
            raise AssertionError(
                f"Historical cutoff mismatch: "
                f"{target_date.date()}"
            )

        # Generate the standalone forecast.

        forecast = engine.predict_next_day(
            historical_subset
        )

        generated_date = pd.Timestamp(
            forecast["forecast_date"]
        )

        if generated_date != target_date:
            raise AssertionError(
                f"Generated forecast date mismatch: "
                f"{target_date.date()}"
            )

        # Retrieve actual demand independently.

        actual_rows = history.loc[
            history["request_date"] == target_date,
            "total_requests"
        ]

        if len(actual_rows) != 1:
            raise ValueError(
                f"Expected one actual observation "
                f"for {target_date.date()}"
            )

        actual_demand = float(
            actual_rows.iloc[0]
        )

        reference_actual = float(
            reference_row["actual_demand"]
        )

        if actual_demand != reference_actual:
            raise AssertionError(
                f"Actual demand mismatch: "
                f"{target_date.date()}"
            )

        # Preserve unrounded model predictions.

        standalone_prediction = float(
            forecast["predicted_demand"]
        )

        reference_prediction = float(
            reference_row["xgboost_prediction"]
        )

        prediction_difference = (
            standalone_prediction
            - reference_prediction
        )

        # Calculate evaluation errors.

        residual = (
            actual_demand
            - standalone_prediction
        )

        absolute_error = abs(residual)

        squared_error = residual ** 2

        absolute_percentage_error = (
            absolute_error
            / actual_demand
            * 100
        )

        results.append({

            "request_date":
                target_date,

            "history_end_date":
                historical_cutoff,

            "historical_observations":
                len(historical_subset),

            "actual_demand":
                actual_demand,

            "reference_prediction":
                reference_prediction,

            "standalone_prediction":
                standalone_prediction,

            "prediction_difference":
                prediction_difference,

            "absolute_prediction_difference":
                abs(prediction_difference),

            "reference_residual":
                float(
                    reference_row[
                        "xgboost_residual"
                    ]
                ),

            "standalone_residual":
                residual,

            "absolute_error":
                absolute_error,

            "squared_error":
                squared_error,

            "absolute_percentage_error":
                absolute_percentage_error,

            "prediction_seconds":
                forecast["prediction_seconds"],

            "total_inference_seconds":
                forecast["total_inference_seconds"]
        })

    return pd.DataFrame(results)

# ============================================================
# INDEPENDENT FORECAST METRIC CALCULATION
# ============================================================

def calculate_inference_metrics(results):
    """
    Independently calculate evaluation metrics
    from standalone historical predictions.
    """

    if results.empty:
        raise ValueError(
            "Cannot evaluate empty predictions."
        )

    actual = results[
        "actual_demand"
    ].to_numpy(dtype=np.float64)

    predicted = results[
        "standalone_prediction"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(actual).all():
        raise ValueError(
            "Invalid actual demand values."
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Invalid predicted demand values."
        )

    if (actual <= 0).any():
        raise ValueError(
            "MAPE requires positive actual demand."
        )

    residuals = actual - predicted

    mae = np.mean(
        np.abs(residuals)
    )

    rmse = np.sqrt(
        np.mean(residuals ** 2)
    )

    mape = np.mean(
        np.abs(residuals / actual)
    ) * 100

    return {
        "observations": len(actual),
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape)
    }

# ============================================================
# REFERENCE FORECAST METRIC LOADING
# ============================================================

def load_reference_forecast_metrics():
    """
    Load the original final XGBoost testing metrics.
    """

    if not REFERENCE_METRICS_PATH.is_file():
        raise FileNotFoundError(
            REFERENCE_METRICS_PATH
        )

    metrics = pd.read_csv(
        REFERENCE_METRICS_PATH
    )

    selected = metrics.loc[
        (metrics["model"] == "Final XGBoost")
        &
        (metrics["partition"] == "Testing")
    ]

    if len(selected) != 1:
        raise ValueError(
            "Expected exactly one final XGBoost "
            "testing metric record."
        )

    row = selected.iloc[0]

    return {
        "observations": int(row["observations"]),
        "mae": float(row["mae"]),
        "rmse": float(row["rmse"]),
        "mape": float(row["mape"])
    }

# ============================================================
# END-TO-END FORECAST INFERENCE VALIDATION
# ============================================================

def validate_historical_forecast_inference(engine):
    """
    Validate the complete forecasting pipeline
    against the original held-out test results.
    """

    print("\n" + "=" * 60)
    print("END-TO-END FORECAST INFERENCE VALIDATION")
    print("=" * 60)

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # 1. Load historical and reference datasets
    # --------------------------------------------------------

    history = load_historical_demand()

    reference = (
        load_reference_forecast_predictions()
    )

    reference_metrics = (
        load_reference_forecast_metrics()
    )

    original_history = history.copy(
        deep=True
    )

    print(
        f"\nReference observations: "
        f"{len(reference)}"
    )

    print(
        f"Test start date: "
        f"{reference['request_date'].min().date()}"
    )

    print(
        f"Test end date: "
        f"{reference['request_date'].max().date()}"
    )

    # --------------------------------------------------------
    # 2. Generate historical predictions
    # --------------------------------------------------------

    results = generate_historical_test_predictions(
        engine,
        history,
        reference
    )

    print(
        f"\nGenerated predictions: "
        f"{len(results)}"
    )

    print("\nFIRST 5 PREDICTION COMPARISONS:")

    comparison_columns = [
        "request_date",
        "actual_demand",
        "reference_prediction",
        "standalone_prediction",
        "absolute_prediction_difference"
    ]

    print(
        results[comparison_columns]
        .head()
        .to_string(index=False)
    )

    print("\nLAST 5 PREDICTION COMPARISONS:")

    print(
        results[comparison_columns]
        .tail()
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 3. Calculate prediction differences
    # --------------------------------------------------------

    max_difference = float(
        results[
            "absolute_prediction_difference"
        ].max()
    )

    mean_difference = float(
        results[
            "absolute_prediction_difference"
        ].mean()
    )

    mismatched_predictions = int(
        (
            results[
                "absolute_prediction_difference"
            ] > PREDICTION_TOLERANCE
        ).sum()
    )

    max_residual_difference = float(
        np.abs(
            results["standalone_residual"]
            - results["reference_residual"]
        ).max()
    )

    print("\nPREDICTION PARITY SUMMARY:")

    print(
        f"Maximum prediction difference: "
        f"{max_difference:.10f}"
    )

    print(
        f"Mean prediction difference: "
        f"{mean_difference:.10f}"
    )

    print(
        f"Maximum residual difference: "
        f"{max_residual_difference:.10f}"
    )

    print(
        f"Prediction tolerance: "
        f"{PREDICTION_TOLERANCE}"
    )

    print(
        f"Mismatched predictions: "
        f"{mismatched_predictions}"
    )

    # --------------------------------------------------------
    # 4. Independently calculate evaluation metrics
    # --------------------------------------------------------

    inference_metrics = (
        calculate_inference_metrics(results)
    )

    metric_comparison = []

    for metric_name in [
        "mae",
        "rmse",
        "mape"
    ]:

        reference_value = (
            reference_metrics[metric_name]
        )

        inference_value = (
            inference_metrics[metric_name]
        )

        difference = abs(
            inference_value
            - reference_value
        )

        tolerance = (
            MAPE_TOLERANCE
            if metric_name == "mape"
            else METRIC_TOLERANCE
        )

        metric_comparison.append({

            "metric":
                metric_name.upper(),

            "reference":
                reference_value,

            "standalone":
                inference_value,

            "absolute_difference":
                difference,

            "tolerance":
                tolerance,

            "passed":
                difference <= tolerance
        })

    metric_comparison_df = pd.DataFrame(
        metric_comparison
    )

    print("\nEVALUATION METRIC COMPARISON:")

    print(
        metric_comparison_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 5. Validate the complete inference pipeline
    # --------------------------------------------------------

    metadata_metrics = engine.metadata["metrics"]

    validation_results = {

        "Reference observation count":
            len(reference) == 51,

        "Generated observation count":
            len(results) == 51,

        "Test date alignment":
            results["request_date"].equals(
                reference["request_date"]
            ),

        "Unique prediction dates":
            not results[
                "request_date"
            ].duplicated().any(),

        "Chronological prediction order":
            results[
                "request_date"
            ].is_monotonic_increasing,

        "Historical cutoff alignment":
            (
                results["request_date"]
                - results["history_end_date"]
            ).eq(
                pd.Timedelta(days=1)
            ).all(),

        "Actual demand consistency":
            np.array_equal(
                results["actual_demand"],
                reference["actual_demand"]
            ),

        "Finite predictions":
            np.isfinite(
                results[
                    "standalone_prediction"
                ]
            ).all(),

        "Non-negative predictions":
            (
                results[
                    "standalone_prediction"
                ] >= 0
            ).all(),

        "Prediction parity":
            mismatched_predictions == 0,

        "Residual parity":
            max_residual_difference
            <= PREDICTION_TOLERANCE,

        "Metric observation count":
            inference_metrics["observations"]
            == reference_metrics["observations"],

        "MAE parity":
            abs(
                inference_metrics["mae"]
                - reference_metrics["mae"]
            ) <= METRIC_TOLERANCE,

        "RMSE parity":
            abs(
                inference_metrics["rmse"]
                - reference_metrics["rmse"]
            ) <= METRIC_TOLERANCE,

        "MAPE parity":
            abs(
                inference_metrics["mape"]
                - reference_metrics["mape"]
            ) <= MAPE_TOLERANCE,

        "Metadata MAE consistency":
            abs(
                inference_metrics["mae"]
                - metadata_metrics["mae"]
            ) <= METRIC_TOLERANCE,

        "Metadata RMSE consistency":
            abs(
                inference_metrics["rmse"]
                - metadata_metrics["rmse"]
            ) <= METRIC_TOLERANCE,

        "Metadata MAPE consistency":
            abs(
                inference_metrics["mape"]
                - metadata_metrics["mape_percentage"]
            ) <= MAPE_TOLERANCE,

        "Original history preservation":
            history.equals(original_history)
    }

    print("\nEND-TO-END VALIDATION TESTS:")

    for test_name, passed in (
        validation_results.items()
    ):

        if not passed:
            raise AssertionError(
                f"End-to-end validation failed: "
                f"{test_name}"
            )

        print(f"{test_name}: PASSED")

    # --------------------------------------------------------
    # 6. Final validation summary
    # --------------------------------------------------------

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    total_passed = sum(
        bool(result)
        for result in validation_results.values()
    )

    print("\nEND-TO-END VALIDATION SUMMARY:")

    print(
        f"Historical predictions reproduced: "
        f"{len(results)}/51"
    )

    print(
        f"Mismatched predictions: "
        f"{mismatched_predictions}"
    )

    print(
        f"Total tests passed: "
        f"{total_passed}/"
        f"{len(validation_results)}"
    )

    print(
        f"Total validation time: "
        f"{elapsed_seconds:.4f} seconds"
    )

    print(
        "\nAll end-to-end forecasting "
        "validation checks passed!"
    )

    print("=" * 60)

    return {
        "predictions":
            results,

        "metrics":
            inference_metrics,

        "reference_metrics":
            reference_metrics,

        "metric_comparison":
            metric_comparison_df,

        "validation_results":
            validation_results,

        "max_prediction_difference":
            max_difference,

        "mean_prediction_difference":
            mean_difference,

        "mismatched_predictions":
            mismatched_predictions,

        "validation_seconds":
            elapsed_seconds
    }
# ============================================================
# FORECAST INFERENCE VALIDATION REPORTS
# ============================================================

def save_forecast_inference_reports(
    historical_validation
):
    """
    Save historical prediction comparisons and
    end-to-end inference validation results.

    Reports are generated only after successful
    historical inference validation.
    """

    print("\n" + "=" * 60)
    print("FORECAST INFERENCE REPORT GENERATION")
    print("=" * 60)

    start_time = time.perf_counter()

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Extract verified validation results
    # --------------------------------------------------------

    predictions = historical_validation[
        "predictions"
    ].copy(deep=True)

    validation_checks = historical_validation[
        "validation_results"
    ]

    metric_comparison = historical_validation[
        "metric_comparison"
    ]

    if len(predictions) != 51:
        raise ValueError(
            "Expected 51 historical predictions."
        )

    if len(validation_checks) != 19:
        raise ValueError(
            "Expected 19 validation checks."
        )

    if not all(validation_checks.values()):
        raise ValueError(
            "Cannot save successful validation "
            "reports when checks have failed."
        )

    if not metric_comparison["passed"].all():
        raise ValueError(
            "Metric parity validation failed."
        )

    # --------------------------------------------------------
    # 2. Save historical prediction comparisons
    # --------------------------------------------------------

    predictions.to_csv(
        INFERENCE_PREDICTIONS_PATH,
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.12f"
    )

    # --------------------------------------------------------
    # 3. Prepare validation report records
    # --------------------------------------------------------

    validation_records = []

    for check_name, passed in (
        validation_checks.items()
    ):

        validation_records.append({

            "category":
                "validation_check",

            "name":
                check_name,

            "reference_value":
                None,

            "observed_value":
                None,

            "absolute_difference":
                None,

            "tolerance":
                None,

            "status":
                "PASSED" if passed else "FAILED"
        })

    # --------------------------------------------------------
    # 4. Add evaluation metric comparisons
    # --------------------------------------------------------

    for _, row in metric_comparison.iterrows():

        validation_records.append({

            "category":
                "metric_comparison",

            "name":
                row["metric"],

            "reference_value":
                row["reference"],

            "observed_value":
                row["standalone"],

            "absolute_difference":
                row["absolute_difference"],

            "tolerance":
                row["tolerance"],

            "status":
                "PASSED" if row["passed"] else "FAILED"
        })

    # --------------------------------------------------------
    # 5. Add inference summary statistics
    # --------------------------------------------------------

    summary_records = [

        (
            "Historical predictions reproduced",
            len(predictions)
        ),

        (
            "Mismatched predictions",
            historical_validation[
                "mismatched_predictions"
            ]
        ),

        (
            "Maximum prediction difference",
            historical_validation[
                "max_prediction_difference"
            ]
        ),

        (
            "Mean prediction difference",
            historical_validation[
                "mean_prediction_difference"
            ]
        ),

        (
            "Validation checks passed",
            sum(
                bool(value)
                for value in validation_checks.values()
            )
        ),

        (
            "Total validation checks",
            len(validation_checks)
        ),

        (
            "Historical validation time seconds",
            historical_validation[
                "validation_seconds"
            ]
        )
    ]

    for name, value in summary_records:

        validation_records.append({

            "category":
                "summary",

            "name":
                name,

            "reference_value":
                None,

            "observed_value":
                value,

            "absolute_difference":
                None,

            "tolerance":
                None,

            "status":
                "RECORDED"
        })

    # --------------------------------------------------------
    # 6. Save final validation report
    # --------------------------------------------------------

    validation_report = pd.DataFrame(
        validation_records
    )

    validation_report.to_csv(
        INFERENCE_VALIDATION_PATH,
        index=False,
        float_format="%.12f"
    )

    # --------------------------------------------------------
    # 7. Reload saved reports
    # --------------------------------------------------------

    saved_predictions = pd.read_csv(
        INFERENCE_PREDICTIONS_PATH
    )

    saved_validation = pd.read_csv(
        INFERENCE_VALIDATION_PATH
    )

    # --------------------------------------------------------
    # 8. Verify saved report integrity
    # --------------------------------------------------------

    saved_dates = pd.to_datetime(
        saved_predictions["request_date"]
    )

    expected_dates = pd.date_range(
        start="2025-11-11",
        end="2025-12-31",
        freq="D"
    )

    saved_checks = saved_validation.loc[
        saved_validation["category"]
        == "validation_check"
    ]

    saved_metrics = saved_validation.loc[
        saved_validation["category"]
        == "metric_comparison"
    ]

    saved_summary = saved_validation.loc[
        saved_validation["category"]
        == "summary"
    ]

    report_checks = {

        "Prediction report exists":
            INFERENCE_PREDICTIONS_PATH.is_file(),

        "Validation report exists":
            INFERENCE_VALIDATION_PATH.is_file(),

        "Prediction report non-empty":
            INFERENCE_PREDICTIONS_PATH.stat().st_size > 0,

        "Validation report non-empty":
            INFERENCE_VALIDATION_PATH.stat().st_size > 0,

        "Saved prediction count":
            len(saved_predictions) == 51,

        "Saved prediction columns":
            saved_predictions.columns.tolist()
            == predictions.columns.tolist(),

        "Saved prediction date alignment":
            pd.DatetimeIndex(saved_dates).equals(
                expected_dates
            ),

        "Saved prediction precision":
            np.allclose(
                saved_predictions[
                    "standalone_prediction"
                ],
                predictions[
                    "standalone_prediction"
                ],
                atol=1e-9,
                rtol=0
            ),

        "Saved validation check count":
            len(saved_checks) == 19,

        "Saved validation statuses":
            saved_checks["status"].eq("PASSED").all(),

        "Saved metric comparison count":
            len(saved_metrics) == 3,

        "Saved metric comparison statuses":
            saved_metrics["status"].eq("PASSED").all(),

        "Saved summary record count":
            len(saved_summary) == 7,

        "Saved validation report row count":
            len(saved_validation) == 29
    }

    print("\nREPORT INTEGRITY VALIDATION:")

    for check_name, passed in report_checks.items():

        if not passed:
            raise AssertionError(
                f"Report validation failed: "
                f"{check_name}"
            )

        print(f"{check_name}: PASSED")

    # --------------------------------------------------------
    # 9. Display generated report information
    # --------------------------------------------------------

    print("\nGENERATED REPORTS:")

    for report_path in [
        INFERENCE_PREDICTIONS_PATH,
        INFERENCE_VALIDATION_PATH
    ]:

        size_kib = (
            report_path.stat().st_size / 1024
        )

        print(
            f"\nFile: {report_path.name}"
        )

        print(
            f"Size: {size_kib:.2f} KiB"
        )

        print(
            f"SHA-256: "
            f"{calculate_artifact_sha256(report_path)}"
        )

    print("\nREPORT DIMENSIONS:")

    print(
        f"Historical predictions: "
        f"{saved_predictions.shape}"
    )

    print(
        f"Validation report: "
        f"{saved_validation.shape}"
    )

    print("\nVALIDATION REPORT CONTENTS:")

    print(
        saved_validation.to_string(index=False)
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    total_passed = sum(
        bool(value)
        for value in report_checks.values()
    )

    print("\nREPORT GENERATION SUMMARY:")

    print("Reports generated: 2/2")

    print(
        f"Report validation checks: "
        f"{total_passed}/{len(report_checks)}"
    )

    print(
        f"Report generation time: "
        f"{elapsed_seconds:.4f} seconds"
    )

    print(
        "\nAll forecasting inference reports "
        "saved and verified successfully!"
    )

    print("=" * 60)

    return {
        "predictions_path":
            INFERENCE_PREDICTIONS_PATH,

        "validation_path":
            INFERENCE_VALIDATION_PATH,

        "prediction_rows":
            len(saved_predictions),

        "validation_rows":
            len(saved_validation),

        "report_checks":
            report_checks,

        "generation_seconds":
            elapsed_seconds
    }

# ============================================================
# JSON ARTIFACT LOADING
# ============================================================

def load_json_artifact(file_path):
    """
    Load and validate a JSON artifact.

    Parameters
    ----------
    file_path : Path
        Path to the JSON artifact.

    Returns
    -------
    dict
        Parsed JSON content.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"JSON artifact not found: {file_path}"
        )

    try:
        with file_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            content = json.load(file)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Invalid JSON artifact: {file_path.name}"
        ) from error

    if not isinstance(content, dict):
        raise ValueError(
            f"Expected a JSON object: {file_path.name}"
        )

    if not content:
        raise ValueError(
            f"Empty JSON artifact: {file_path.name}"
        )

    return content
# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    validate_inference_environment()

    model_bundle = validate_model_loading()

    validate_forecast_input_pipeline(
        model_bundle
    )
    inference_engine = (
        validate_forecast_prediction_engine(
            model_bundle
        )
    )
    next_day_forecast = (
        validate_next_day_forecast(
            inference_engine
        )
    )
    historical_validation = (
        validate_historical_forecast_inference(
            inference_engine
        )
    )
    inference_reports = (
        save_forecast_inference_reports(
            historical_validation
        )
    )
