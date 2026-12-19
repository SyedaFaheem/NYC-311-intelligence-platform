"""Reusable citywide daily NYC 311 anomaly inference."""

import hashlib
import json
import numbers
import re

from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import IsolationForest


DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "anomaly"
)

ARTIFACT_VERSION = "1.0.0"

FEATURE_ORDER = (
    "zscore_7",
    "zscore_28",
    "demand_pct_change_7",
    "rolling_std_28",
    "historical_trend_7_28",
    "day_of_week_sin",
    "day_of_week_cos",
)

ARTIFACT_FILENAMES = {
    "model": "isolation_forest.joblib",
    "schema": "anomaly_feature_schema.json",
    "metadata": "anomaly_model_metadata.json",
}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_anomaly_artifacts(artifact_dir=DEFAULT_ARTIFACT_DIR):
    """Check artifact sizes and SHA-256 hashes."""

    artifact_dir = Path(artifact_dir)

    manifest = _read_json(
        artifact_dir / "anomaly_artifact_manifest.json"
    )

    if manifest["artifact_version"] != ARTIFACT_VERSION:
        raise ValueError("Unsupported artifact version.")

    if manifest["detector_family"] != "isolation_forest":
        raise ValueError("Unexpected detector family.")

    if set(manifest["artifacts"]) != set(ARTIFACT_FILENAMES):
        raise ValueError("Unexpected artifact inventory.")

    for name, filename in ARTIFACT_FILENAMES.items():

        entry = manifest["artifacts"][name]

        if entry["filename"] != filename:
            raise ValueError(f"Unexpected filename: {name}")

        path = artifact_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"Artifact size mismatch: {name}")

        if _sha256(path) != entry["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {name}")

    return manifest


def _parse_date(value):
    """Accept an unambiguous ISO calendar date."""

    if type(value) is date:
        return value

    if not isinstance(value, str):
        raise TypeError("Date must be YYYY-MM-DD or a date object.")

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None:
        raise ValueError("Date must use YYYY-MM-DD format.")

    return date.fromisoformat(value)


def _parse_count(value):
    """Reject booleans, fractions, strings and negative counts."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Boolean counts are not permitted.")

    if not isinstance(value, numbers.Integral):
        raise TypeError("Complaint counts must be integers.")

    value = int(value)

    if value < 0:
        raise ValueError("Complaint counts cannot be negative.")

    if value > 2**53 - 1:
        raise ValueError("Count exceeds exact numeric representation.")

    return value


def _validate_fields(record, required):
    if not isinstance(record, Mapping):
        raise TypeError("Input must be a mapping.")

    missing = set(required) - set(record)
    unknown = set(record) - set(required)

    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")

    if unknown:
        raise ValueError(f"Unknown fields: {sorted(map(str, unknown))}")


class AnomalyDetector:
    """Frozen Isolation Forest research inference interface."""

    def __init__(self, artifact_dir=DEFAULT_ARTIFACT_DIR):

        self.artifact_dir = Path(artifact_dir)

        self.manifest = verify_anomaly_artifacts(
            self.artifact_dir
        )

        self.schema = _read_json(
            self.artifact_dir / ARTIFACT_FILENAMES["schema"]
        )

        self.metadata = _read_json(
            self.artifact_dir / ARTIFACT_FILENAMES["metadata"]
        )

        if (
            self.schema["artifact_version"] != ARTIFACT_VERSION
            or self.metadata["artifact_version"] != ARTIFACT_VERSION
        ):
            raise ValueError("Artifact versions do not match.")

        if tuple(self.schema["feature_order"]) != FEATURE_ORDER:
            raise ValueError("Unexpected feature order.")

        if tuple(
            self.metadata["model_configuration"]["features"]
        ) != FEATURE_ORDER:
            raise ValueError("Metadata feature order mismatch.")

        if self.schema["representation"] != "unscaled":
            raise ValueError("Unexpected feature representation.")

        if self.schema["history_days_required"] != 28:
            raise ValueError("Unexpected history requirement.")

        if self.schema["standard_deviation_ddof"] != 1:
            raise ValueError("Unexpected standard deviation convention.")

        if self.schema["percentage_change_multiplier"] != 100:
            raise ValueError("Unexpected percentage change convention.")

        if self.metadata["threshold_operator"] != ">=":
            raise ValueError("Unexpected threshold operator.")

        if self.metadata["score_direction"] != "higher_is_more_anomalous":
            raise ValueError("Unexpected score direction.")

        if self.metadata["production_ready"] is not False:
            raise ValueError("Unexpected production readiness status.")

        versions = self.metadata["dependency_versions"]

        if sklearn.__version__ != versions["scikit_learn"]:
            raise RuntimeError("Scikit-learn version mismatch.")

        if joblib.__version__ != versions["joblib"]:
            raise RuntimeError("Joblib version mismatch.")

        if np.__version__ != versions["numpy"]:
            raise RuntimeError("NumPy version mismatch.")

        self.features = list(FEATURE_ORDER)
        self.threshold = float(self.metadata["threshold"])

        severity = self.metadata["severity_calibration"]

        self.medium_threshold = float(severity["medium_threshold"])
        self.high_threshold = float(severity["high_threshold"])

        thresholds = [
            self.threshold,
            self.medium_threshold,
            self.high_threshold,
        ]

        if not np.isfinite(thresholds).all():
            raise ValueError("Nonfinite severity thresholds.")

        if float(severity["low_threshold"]) != self.threshold:
            raise ValueError("Binary and severity thresholds disagree.")

        if not self.threshold < self.medium_threshold < self.high_threshold:
            raise ValueError("Invalid severity threshold ordering.")

        self.benchmark_threshold = float(
            self.metadata["statistical_benchmark"]["threshold"]
        )

        if self.benchmark_threshold != 2.0:
            raise ValueError("Unexpected statistical benchmark threshold.")

        # Load only trusted, integrity-checked local artifacts.
        self.model = joblib.load(
            self.artifact_dir / ARTIFACT_FILENAMES["model"]
        )

        if not isinstance(self.model, IsolationForest):
            raise TypeError("Unexpected estimator type.")

        if self.model.n_features_in_ != len(self.features):
            raise ValueError("Estimator feature count mismatch.")

        params = self.metadata["model_configuration"]["hyperparameters"]

        for name in (
            "n_estimators",
            "max_samples",
            "max_features",
            "contamination",
            "bootstrap",
            "random_state",
        ):
            if getattr(self.model, name) != params[name]:
                raise ValueError(f"Estimator parameter mismatch: {name}")

        if len(self.model.estimators_) != params["n_estimators"]:
            raise ValueError("Fitted tree count mismatch.")

        if self.model.max_samples_ != params["max_samples"]:
            raise ValueError("Fitted sample size mismatch.")

    def prepare_features(self, observation):
        """Reconstruct causal features from a completed daily count."""

        _validate_fields(
            observation,
            {"request_date", "total_requests", "history"},
        )

        request_date = _parse_date(observation["request_date"])
        count = _parse_count(observation["total_requests"])

        history = observation["history"]

        if not isinstance(history, (list, tuple)):
            raise TypeError("History must be a list or tuple.")

        if len(history) != 28:
            raise ValueError("Exactly 28 historical days are required.")

        historical_dates = []
        historical_counts = []

        for record in history:

            _validate_fields(
                record,
                {"request_date", "total_requests"},
            )

            historical_dates.append(
                _parse_date(record["request_date"])
            )

            historical_counts.append(
                _parse_count(record["total_requests"])
            )

        expected_dates = [
            request_date - timedelta(days=offset)
            for offset in range(28, 0, -1)
        ]

        if historical_dates != expected_dates:
            raise ValueError(
                "History must contain 28 contiguous prior dates "
                "in oldest-to-newest order."
            )

        values = np.asarray(historical_counts, dtype=np.float64)

        means = {
            w: float(np.mean(values[-w:]))
            for w in (7, 14, 28)
        }

        stds = {
            w: float(np.std(values[-w:], ddof=1))
            for w in (7, 14, 28)
        }

        if any(std <= 0 for std in stds.values()):
            raise ValueError(
                "Historical standard deviation must be positive."
            )

        lag_7 = float(values[-7])

        if lag_7 <= 0:
            raise ValueError(
                "Seven-day percentage change has a zero denominator."
            )

        angle = 2.0 * np.pi * request_date.weekday() / 7.0

        features = {
            "zscore_7": (count - means[7]) / stds[7],
            "zscore_28": (count - means[28]) / stds[28],
            "demand_pct_change_7": 100.0 * (count - lag_7) / lag_7,
            "rolling_std_28": stds[28],
            "historical_trend_7_28": means[7] - means[28],
            "day_of_week_sin": float(np.sin(angle)),
            "day_of_week_cos": float(np.cos(angle)),
        }

        frame = pd.DataFrame(
            [features],
            columns=self.features,
            dtype=np.float64,
        )

        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Nonfinite reconstructed features.")

        deviation = count - means[28]

        if deviation > 0:
            direction = "above_reference"
        elif deviation < 0:
            direction = "below_reference"
        else:
            direction = "at_reference"

        context = {
            "request_date": request_date.isoformat(),
            "total_requests": count,
            "history_days": len(values),
            "rolling_mean_7": means[7],
            "rolling_mean_14": means[14],
            "rolling_mean_28": means[28],
            "rolling_std_28": stds[28],
            "deviation_28": float(deviation),
            "direction": direction,
            "benchmark_score": abs(
                (count - means[14]) / stds[14]
            ),
        }

        return frame, context

    def classify_score(self, score):
        """Apply full-precision frozen severity boundaries."""

        if isinstance(score, (bool, np.bool_)):
            raise TypeError("Score must be numeric.")

        if not isinstance(score, numbers.Real):
            raise TypeError("Score must be numeric.")

        score = float(score)

        if not np.isfinite(score):
            raise ValueError("Score must be finite.")

        if score >= self.high_threshold:
            severity, rank = "high", 3
        elif score >= self.medium_threshold:
            severity, rank = "medium", 2
        elif score >= self.threshold:
            severity, rank = "low", 1
        else:
            severity, rank = "normal", 0

        return {
            "is_anomaly": bool(score >= self.threshold),
            "severity": severity,
            "severity_rank": rank,
        }

    def predict_prepared(self, frame):
        """Score a validated, correctly ordered feature matrix."""

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Prepared features must be a DataFrame.")

        if list(frame.columns) != self.features:
            raise ValueError("Prepared feature order mismatch.")

        if len(frame) == 0:
            raise ValueError("Prepared feature matrix is empty.")

        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and not pd.api.types.is_complex_dtype(dtype)
            for dtype in frame.dtypes
        ):
            raise TypeError("Prepared features must be real numeric values.")

        X = frame.to_numpy(dtype=np.float64)

        if not np.isfinite(X).all():
            raise ValueError("Prepared features must be finite.")

        scores = -self.model.score_samples(X)

        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite model scores.")

        return pd.DataFrame([
            {
                "anomaly_score": float(score),
                "threshold": self.threshold,
                "threshold_margin": float(score - self.threshold),
                **self.classify_score(score),
            }
            for score in scores
        ])

    def predict_batch(self, observations):
        """Evaluate independent completed daily observations."""

        if not isinstance(observations, (list, tuple)):
            raise TypeError("Observations must be a list or tuple.")

        if not observations:
            raise ValueError("Observation batch cannot be empty.")

        prepared = [
            self.prepare_features(observation)
            for observation in observations
        ]

        frame = pd.concat(
            [item[0] for item in prepared],
            ignore_index=True,
        )

        scored = self.predict_prepared(frame).to_dict("records")

        results = []

        for prediction, (_, context) in zip(scored, prepared):

            benchmark_score = context["benchmark_score"]

            result = {
                **context,
                **prediction,
                "benchmark_detector": "rolling_deviation_14",
                "benchmark_threshold": self.benchmark_threshold,
                "benchmark_is_anomaly": bool(
                    benchmark_score >= self.benchmark_threshold
                ),
                "detector": "isolation_forest",
                "artifact_version": ARTIFACT_VERSION,
                "severity_provisional": True,
                "production_ready": False,
                "warning": self.metadata["inference_warning"],
            }

            results.append(result)

        return results

    def predict_one(self, observation):
        """Evaluate one completed daily observation."""

        return self.predict_batch([observation])[0]
