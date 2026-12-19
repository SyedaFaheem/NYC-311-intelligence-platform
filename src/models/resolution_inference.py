
"""Standalone inference for NYC 311 closure-duration estimation."""

from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

import hashlib
import json
import re

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from scipy import sparse
from sklearn.utils.validation import check_is_fitted


DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "resolution"
)


def read_json(path):
    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_category(value, missing_category):
    """Normalize one categorical input."""

    if value is None:
        return missing_category

    if not pd.api.types.is_scalar(value):
        raise ValueError(
            "Categorical values must be scalar."
        )

    if pd.isna(value):
        return missing_category

    if not isinstance(value, str):
        raise ValueError(
            "Categorical values must be strings."
        )

    normalized = value.strip().upper()

    return normalized or missing_category


def normalize_zip(value, missing_category):
    """Preserve valid five-digit ZIP codes."""

    normalized = normalize_category(
        value,
        missing_category
    )

    if re.fullmatch(r"[0-9]{5}", normalized):
        return normalized

    return missing_category


def parse_created_date(value):
    """Convert a timestamp to NYC local wall-clock time."""

    if value is None or isinstance(
        value,
        (int, float, bool, np.number)
    ):
        raise ValueError(
            "created_date must be a valid timestamp."
        )

    try:
        timestamp = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(
            "Invalid created_date."
        ) from exc

    if pd.isna(timestamp):
        raise ValueError(
            "created_date cannot be missing."
        )

    if timestamp.tzinfo is not None:
        timestamp = (
            timestamp
            .tz_convert("America/New_York")
            .tz_localize(None)
        )

    return timestamp


def parse_coordinate(value):
    """Convert an optional coordinate to a finite float."""

    if isinstance(value, (bool, np.bool_)):
        return np.nan

    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return np.nan

    if not np.isfinite(number):
        return np.nan

    return number


def prepare_coordinates(latitude, longitude, bounds):
    """Validate coordinates as a pair."""

    latitude = parse_coordinate(latitude)
    longitude = parse_coordinate(longitude)

    valid = (
        np.isfinite(latitude)
        and np.isfinite(longitude)
        and bounds["latitude_min"]
        <= latitude
        <= bounds["latitude_max"]
        and bounds["longitude_min"]
        <= longitude
        <= bounds["longitude_max"]
    )

    if not valid:
        return np.nan, np.nan, 1

    return latitude, longitude, 0


def validate_raw_record(record, schema):
    """Reject missing required fields and unknown inputs."""

    if not isinstance(record, Mapping):
        raise TypeError(
            "Each request must be a mapping."
        )

    allowed = set(schema["raw_fields"])

    unknown = set(record) - allowed

    if unknown:
        raise ValueError(
            f"Unknown input fields: {sorted(unknown)}"
        )

    missing = [
        field
        for field in schema["required_raw_fields"]
        if field not in record
    ]

    if missing:
        raise ValueError(
            f"Missing required fields: {missing}"
        )

    for field in ("agency", "complaint_type"):
        normalized = normalize_category(
            record[field],
            schema["missing_category"]
        )

        if normalized == schema["missing_category"]:
            raise ValueError(
                f"{field} cannot be missing."
            )


def prepare_resolution_record(record, schema):
    """Convert one raw complaint to approved model features."""

    validate_raw_record(record, schema)

    missing_category = schema["missing_category"]

    timestamp = parse_created_date(
        record["created_date"]
    )

    features = {}

    for column in schema["categorical_features"]:
        value = record.get(column)

        if column == "incident_zip":
            features[column] = normalize_zip(
                value,
                missing_category
            )
        else:
            features[column] = normalize_category(
                value,
                missing_category
            )

    latitude, longitude, coordinates_missing = (
        prepare_coordinates(
            record.get("latitude"),
            record.get("longitude"),
            schema["geographical_bounds"]
        )
    )

    hour = timestamp.hour
    weekday = timestamp.dayofweek
    month = timestamp.month

    features.update({
        "latitude": latitude,
        "longitude": longitude,
        "coordinates_missing": coordinates_missing,
        "created_hour": hour,
        "created_day_of_week": weekday,
        "created_day_of_month": timestamp.day,
        "created_month": month,
        "created_quarter": timestamp.quarter,
        "is_weekend": int(weekday >= 5),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_of_week_sin": np.sin(
            2 * np.pi * weekday / 7
        ),
        "day_of_week_cos": np.cos(
            2 * np.pi * weekday / 7
        ),
        "month_sin": np.sin(
            2 * np.pi * (month - 1) / 12
        ),
        "month_cos": np.cos(
            2 * np.pi * (month - 1) / 12
        )
    })

    return {
        column: features[column]
        for column in schema["model_features"]
    }


def prepare_resolution_features(records, schema):
    """Prepare a batch of raw complaint records."""

    if isinstance(records, pd.DataFrame):
        records = records.to_dict(orient="records")
    elif isinstance(records, Mapping):
        records = [records]
    elif isinstance(records, (list, tuple)):
        records = list(records)
    else:
        raise TypeError(
            "Expected a mapping, list, tuple or DataFrame."
        )

    prepared = []

    for index, record in enumerate(records):
        try:
            prepared.append(
                prepare_resolution_record(
                    record,
                    schema
                )
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid record at position {index}: {exc}"
            ) from exc

    dataframe = pd.DataFrame(
        prepared,
        columns=schema["model_features"]
    )

    for column in schema["categorical_features"]:
        dataframe[column] = dataframe[column].astype(
            object
        )

    for column in schema["numerical_features"]:
        dataframe[column] = dataframe[column].astype(
            np.float32
        )

    return dataframe


def transform_resolution_sparse(
    preprocessor,
    features,
    schema
):
    """Transform features while preserving numerical zeros."""

    categorical_columns = schema[
        "categorical_features"
    ]

    numerical_columns = schema[
        "numerical_features"
    ]

    categorical_transformer = (
        preprocessor.named_transformers_[
            "categorical"
        ]
    )

    numerical_transformer = (
        preprocessor.named_transformers_[
            "numerical"
        ]
    )

    categorical_matrix = sparse.csr_matrix(
        categorical_transformer.transform(
            features[categorical_columns]
        ),
        dtype=np.float32
    )

    numerical_values = np.asarray(
        numerical_transformer.transform(
            features[numerical_columns]
        ),
        dtype=np.float32
    )

    rows, columns = numerical_values.shape

    numerical_indices = np.tile(
        np.arange(columns, dtype=np.int32),
        rows
    )

    numerical_indptr = (
        np.arange(rows + 1, dtype=np.int64)
        * columns
    )

    numerical_matrix = sparse.csr_matrix(
        (
            numerical_values.ravel(),
            numerical_indices,
            numerical_indptr
        ),
        shape=(rows, columns)
    )

    combined_matrix = sparse.hstack(
        [
            categorical_matrix,
            numerical_matrix
        ],
        format="csr",
        dtype=np.float32
    )

    combined_matrix.sort_indices()

    if combined_matrix.shape[1] != schema[
        "encoded_feature_count"
    ]:
        raise RuntimeError(
            "Encoded feature count mismatch."
        )

    if not np.isfinite(combined_matrix.data).all():
        raise RuntimeError(
            "Non-finite encoded features."
        )

    expected_numerical_entries = rows * columns

    observed_numerical_entries = np.count_nonzero(
        combined_matrix.indices
        >= categorical_matrix.shape[1]
    )

    if observed_numerical_entries != (
        expected_numerical_entries
    ):
        raise RuntimeError(
            "Numerical sparse entries were lost."
        )

    return combined_matrix

def verify_resolution_artifacts(artifact_dir):
    """Verify artifact existence, size and SHA-256."""

    artifact_dir = Path(artifact_dir)

    manifest = read_json(
        artifact_dir
        / "resolution_artifact_manifest.json"
    )

    expected_files = {
        "model": "xgboost_resolution.json",
        "preprocessor": "resolution_preprocessor.joblib",
        "baselines": "resolution_baselines.json",
        "schema": "resolution_feature_schema.json",
        "metadata": "resolution_model_metadata.json"
    }

    entries = manifest["artifacts"]

    if set(entries) != set(expected_files):
        raise RuntimeError(
            "Artifact manifest entries mismatch."
        )

    for name, filename in expected_files.items():
        entry = entries[name]

        if entry["filename"] != filename:
            raise RuntimeError(
                f"Unexpected artifact filename: {name}"
            )

        path = artifact_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != entry["size_bytes"]:
            raise RuntimeError(
                f"Artifact size mismatch: {filename}"
            )

        if file_sha256(path) != entry["sha256"]:
            raise RuntimeError(
                f"Artifact hash mismatch: {filename}"
            )

    return manifest


class ResolutionPredictor:
    """Load persisted artifacts and estimate closure duration."""

    def __init__(
        self,
        artifact_dir=None,
        batch_size=None
    ):
        self.artifact_dir = (
            Path(artifact_dir)
            if artifact_dir is not None
            else DEFAULT_ARTIFACT_DIR
        )

        self.manifest = verify_resolution_artifacts(
            self.artifact_dir
        )

        self.schema = read_json(
            self.artifact_dir
            / "resolution_feature_schema.json"
        )

        self.metadata = read_json(
            self.artifact_dir
            / "resolution_model_metadata.json"
        )

        self.baselines = read_json(
            self.artifact_dir
            / "resolution_baselines.json"
        )

        artifact_versions = {
            self.manifest["artifact_version"],
            self.schema["artifact_version"],
            self.metadata["artifact_version"],
            self.baselines["artifact_version"]
        }

        if len(artifact_versions) != 1:
            raise RuntimeError(
                "Artifact version mismatch."
            )

        expected_sklearn = self.metadata[
            "dependency_versions"
        ]["scikit-learn"]

        if version("scikit-learn") != expected_sklearn:
            raise RuntimeError(
                "scikit-learn version differs from "
                "the serialized preprocessor version."
            )

        self.preprocessor = joblib.load(
            self.artifact_dir
            / "resolution_preprocessor.joblib"
        )

        check_is_fitted(self.preprocessor)

        self.model = xgb.XGBRegressor()

        self.model.load_model(
            str(
                self.artifact_dir
                / "xgboost_resolution.json"
            )
        )

        encoded_names = (
            self.preprocessor
            .get_feature_names_out()
            .tolist()
        )

        if encoded_names != self.schema[
            "encoded_feature_names"
        ]:
            raise RuntimeError(
                "Encoded feature schema mismatch."
            )

        if self.model.n_features_in_ != self.schema[
            "encoded_feature_count"
        ]:
            raise RuntimeError(
                "Model feature count mismatch."
            )

        self.default_estimator = self.metadata[
            "inference"
        ]["default_estimator"]

        self.supported_estimators = tuple(
            self.metadata["inference"][
                "supported_estimators"
            ]
        )

        self.batch_size = (
            batch_size
            if batch_size is not None
            else self.metadata["inference"][
                "batch_size"
            ]
        )

        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise ValueError(
                "batch_size must be a positive integer."
            )

    def prepare_features(self, records):
        return prepare_resolution_features(
            records,
            self.schema
        )

    def _predict_xgboost(self, features):
        matrix = transform_resolution_sparse(
            self.preprocessor,
            features,
            self.schema
        )

        log_predictions = np.asarray(
            self.model.predict(matrix),
            dtype=np.float64
        )

        if not np.isfinite(log_predictions).all():
            raise RuntimeError(
                "Non-finite model output."
            )

        with np.errstate(over="raise", invalid="raise"):
            predictions = np.expm1(log_predictions)

        predictions = np.maximum(
            predictions,
            0.0
        )

        fallback = np.zeros(
            len(features),
            dtype=bool
        )

        return predictions, fallback

    def _predict_baseline(self, features, estimator):
        count = len(features)

        fallback = np.zeros(count, dtype=bool)

        if estimator in ("global_mean", "global_median"):
            predictions = np.full(
                count,
                self.baselines[estimator],
                dtype=np.float64
            )

            return predictions, fallback

        if estimator == "agency_median":
            column = "agency"
            lookup = self.baselines["agency_medians"]

        elif estimator == "complaint_median":
            column = "complaint_type"
            lookup = self.baselines["complaint_medians"]

        else:
            raise ValueError(
                f"Unsupported baseline: {estimator}"
            )

        mapped = features[column].map(lookup)

        fallback = mapped.isna().to_numpy()

        predictions = mapped.fillna(
            self.baselines["global_median"]
        ).to_numpy(dtype=np.float64)

        return predictions, fallback

    def predict_prepared(
        self,
        features,
        estimator=None
    ):
        """Predict from already prepared model features."""

        if estimator is None:
            estimator = self.default_estimator

        if estimator not in self.supported_estimators:
            raise ValueError(
                f"Unsupported estimator: {estimator}"
            )

        if list(features.columns) != self.schema[
            "model_features"
        ]:
            raise ValueError(
                "Prepared feature order mismatch."
            )

        prediction_batches = []
        fallback_batches = []

        for start in range(
            0,
            len(features),
            self.batch_size
        ):
            batch = features.iloc[
                start:start + self.batch_size
            ]

            if estimator == "xgboost":
                predictions, fallback = (
                    self._predict_xgboost(batch)
                )
            else:
                predictions, fallback = (
                    self._predict_baseline(
                        batch,
                        estimator
                    )
                )

            prediction_batches.append(predictions)
            fallback_batches.append(fallback)

        if prediction_batches:
            predictions = np.concatenate(
                prediction_batches
            )
            fallback = np.concatenate(
                fallback_batches
            )
        else:
            predictions = np.empty(
                0,
                dtype=np.float64
            )
            fallback = np.empty(
                0,
                dtype=bool
            )

        if len(predictions) != len(features):
            raise RuntimeError(
                "Prediction count mismatch."
            )

        if (
            not np.isfinite(predictions).all()
            or (predictions < 0).any()
        ):
            raise RuntimeError(
                "Invalid predicted duration."
            )

        return pd.DataFrame({
            "predicted_resolution_hours": predictions,
            "predicted_resolution_days": predictions / 24,
            "estimator": [estimator] * len(features),
            "fallback_used": fallback,
            "production_ready": (
                [False] * len(features)
            ),
            "artifact_version": (
                [self.schema["artifact_version"]]
                * len(features)
            ),
            "warning": (
                [self.metadata["inference"]["warning"]]
                * len(features)
            )
        })

    def predict_batch(
        self,
        records,
        estimator=None
    ):
        """Predict from raw complaint records."""

        features = self.prepare_features(records)

        return self.predict_prepared(
            features,
            estimator=estimator
        )

    def predict_one(
        self,
        record,
        estimator=None
    ):
        """Return a JSON-compatible single prediction."""

        if not isinstance(record, Mapping):
            raise TypeError(
                "predict_one requires a mapping."
            )

        result = self.predict_batch(
            [record],
            estimator=estimator
        ).iloc[0]

        return {
            "predicted_resolution_hours": float(
                result["predicted_resolution_hours"]
            ),
            "predicted_resolution_days": float(
                result["predicted_resolution_days"]
            ),
            "estimator": str(result["estimator"]),
            "fallback_used": bool(
                result["fallback_used"]
            ),
            "production_ready": bool(
                result["production_ready"]
            ),
            "artifact_version": str(
                result["artifact_version"]
            ),
            "warning": str(result["warning"])
        }
