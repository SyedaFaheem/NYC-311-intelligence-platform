
import copy
import json
import math
import shutil

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.anomaly_inference import AnomalyDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "models" / "anomaly"

FEATURE_ORDER = [
    "zscore_7",
    "zscore_28",
    "demand_pct_change_7",
    "rolling_std_28",
    "historical_trend_7_28",
    "day_of_week_sin",
    "day_of_week_cos",
]

LOW_THRESHOLD = 0.5355093104846681
MEDIUM_THRESHOLD = 0.5742872428964421
HIGH_THRESHOLD = 0.5816079030106531


@pytest.fixture(scope="module")
def detector():
    return AnomalyDetector(artifact_dir=ARTIFACT_DIR)


@pytest.fixture
def observation():
    current_date = date(2026, 1, 1)

    history = [
        {
            "request_date": (
                current_date - timedelta(days=28 - i)
            ).isoformat(),
            "total_requests": 9000 + (i % 7) * 200 + i * 10,
        }
        for i in range(28)
    ]

    return {
        "request_date": current_date.isoformat(),
        "total_requests": 10500,
        "history": history,
    }


def test_detector_loads(detector):
    assert isinstance(detector, AnomalyDetector)


@pytest.mark.parametrize("method", [
    "prepare_features",
    "classify_score",
    "predict_prepared",
    "predict_one",
    "predict_batch",
])
def test_public_interface(detector, method):
    assert callable(getattr(detector, method))


@pytest.mark.parametrize("filename", [
    "isolation_forest.joblib",
    "anomaly_feature_schema.json",
    "anomaly_model_metadata.json",
    "anomaly_artifact_manifest.json",
])
def test_required_artifacts(filename):
    assert (ARTIFACT_DIR / filename).is_file()


def test_prediction_is_dictionary(detector, observation):
    result = detector.predict_one(observation)
    assert isinstance(result, dict)


def test_prediction_is_json_serializable(detector, observation):
    result = detector.predict_one(observation)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("field", [
    "request_date",
    "total_requests",
    "history_days",
    "anomaly_score",
    "threshold",
    "threshold_margin",
    "is_anomaly",
    "severity",
    "severity_rank",
    "benchmark_score",
    "benchmark_is_anomaly",
    "production_ready",
    "warning",
    "artifact_version",
])
def test_required_output_fields(detector, observation, field):
    assert field in detector.predict_one(observation)


def test_output_date(detector, observation):
    result = detector.predict_one(observation)
    assert result["request_date"] == observation["request_date"]


def test_output_count(detector, observation):
    result = detector.predict_one(observation)
    assert result["total_requests"] == observation["total_requests"]


def test_history_length(detector, observation):
    assert detector.predict_one(observation)["history_days"] == 28


def test_finite_score(detector, observation):
    result = detector.predict_one(observation)
    assert math.isfinite(result["anomaly_score"])


def test_score_range(detector, observation):
    result = detector.predict_one(observation)
    assert 0 <= result["anomaly_score"] <= 1


def test_frozen_threshold(detector, observation):
    assert detector.predict_one(observation)["threshold"] == LOW_THRESHOLD


def test_threshold_margin(detector, observation):
    result = detector.predict_one(observation)

    assert result["threshold_margin"] == pytest.approx(
        result["anomaly_score"] - LOW_THRESHOLD
    )


def test_binary_alert_consistency(detector, observation):
    result = detector.predict_one(observation)

    assert result["is_anomaly"] == (
        result["anomaly_score"] >= LOW_THRESHOLD
    )


def test_benchmark_alert_consistency(detector, observation):
    result = detector.predict_one(observation)

    assert result["benchmark_is_anomaly"] == (
        result["benchmark_score"] >= 2.0
    )


def test_production_readiness_false(detector, observation):
    assert detector.predict_one(observation)["production_ready"] is False


def test_severity_provisional(detector, observation):
    assert detector.predict_one(observation)["severity_provisional"] is True


def test_warning_present(detector, observation):
    result = detector.predict_one(observation)
    assert isinstance(result["warning"], str)
    assert result["warning"].strip()


def test_artifact_version(detector, observation):
    assert detector.predict_one(observation)["artifact_version"] == "1.0.0"


def test_input_not_mutated(detector, observation):
    original = copy.deepcopy(observation)

    detector.predict_one(observation)

    assert observation == original


def test_deterministic_prediction(detector, observation):
    first = detector.predict_one(observation)
    second = detector.predict_one(observation)

    assert first == second


def test_single_batch_parity(detector, observation):
    single = detector.predict_one(observation)
    batch = detector.predict_batch([observation])

    assert len(batch) == 1
    assert single == batch[0]


def test_batch_order_preserved(detector, observation):
    observations = []

    for count in [7000, 10500, 15000]:
        item = copy.deepcopy(observation)
        item["total_requests"] = count
        observations.append(item)

    results = detector.predict_batch(observations)

    assert len(results) == 3
    assert [
        result["total_requests"]
        for result in results
    ] == [7000, 10500, 15000]


@pytest.mark.parametrize("window", [7, 14, 28])
def test_historical_rolling_mean(detector, observation, window):
    result = detector.predict_one(observation)

    counts = np.array([
        row["total_requests"]
        for row in observation["history"]
    ])

    assert result[f"rolling_mean_{window}"] == pytest.approx(
        counts[-window:].mean()
    )


def test_historical_standard_deviation(detector, observation):
    result = detector.predict_one(observation)

    counts = np.array([
        row["total_requests"]
        for row in observation["history"]
    ])

    assert result["rolling_std_28"] == pytest.approx(
        counts.std(ddof=1)
    )


def test_historical_deviation(detector, observation):
    result = detector.predict_one(observation)

    assert result["deviation_28"] == pytest.approx(
        observation["total_requests"] - result["rolling_mean_28"]
    )


def test_statistical_benchmark_score(detector, observation):
    result = detector.predict_one(observation)

    counts = np.array([
        row["total_requests"]
        for row in observation["history"]
    ])

    expected = abs(
        observation["total_requests"] - counts[-14:].mean()
    ) / counts[-14:].std(ddof=1)

    assert result["benchmark_score"] == pytest.approx(expected)


def test_current_count_excluded_from_history(detector, observation):
    first = detector.predict_one(observation)

    changed = copy.deepcopy(observation)
    changed["total_requests"] = 50000

    second = detector.predict_one(changed)

    for field in [
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_mean_28",
        "rolling_std_28",
    ]:
        assert first[field] == second[field]


@pytest.mark.parametrize("field", [
    "request_date",
    "total_requests",
    "history",
])
def test_missing_required_fields(detector, observation, field):
    del observation[field]

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_unknown_input_field(detector, observation):
    observation["unknown_field"] = 1

    with pytest.raises(ValueError):
        detector.predict_one(observation)


@pytest.mark.parametrize("invalid_date", [
    "invalid",
    "01/01/2026",
    "2026-01-01T12:00:00",
    "2026-02-30",
])
def test_invalid_dates(detector, observation, invalid_date):
    observation["request_date"] = invalid_date

    with pytest.raises(ValueError):
        detector.predict_one(observation)


@pytest.mark.parametrize("invalid_count", [
    1.5,
    "100",
    True,
    None,
    np.nan,
    np.inf,
])
def test_invalid_count_types(detector, observation, invalid_count):
    observation["total_requests"] = invalid_count

    with pytest.raises(TypeError):
        detector.predict_one(observation)


def test_negative_count(detector, observation):
    observation["total_requests"] = -1

    with pytest.raises(ValueError):
        detector.predict_one(observation)


@pytest.mark.parametrize("valid_count", [
    0,
    100000,
    np.int64(10500),
])
def test_valid_count_edge_cases(detector, observation, valid_count):
    observation["total_requests"] = valid_count

    result = detector.predict_one(observation)

    assert math.isfinite(result["anomaly_score"])


def test_insufficient_history(detector, observation):
    observation["history"] = observation["history"][1:]

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_excess_history(detector, observation):
    observation["history"].append(
        copy.deepcopy(observation["history"][-1])
    )

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_reversed_history(detector, observation):
    observation["history"].reverse()

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_duplicate_history_date(detector, observation):
    observation["history"][1]["request_date"] = (
        observation["history"][0]["request_date"]
    )

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_future_history_date(detector, observation):
    observation["history"][-1]["request_date"] = "2026-01-02"

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_invalid_history_type(detector, observation):
    observation["history"] = "invalid"

    with pytest.raises(TypeError):
        detector.predict_one(observation)


def test_negative_history_count(detector, observation):
    observation["history"][0]["total_requests"] = -1

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_fractional_history_count(detector, observation):
    observation["history"][0]["total_requests"] = 10.5

    with pytest.raises(TypeError):
        detector.predict_one(observation)


def test_unknown_history_field(detector, observation):
    observation["history"][0]["unknown"] = 1

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_constant_history_rejected(detector, observation):
    for item in observation["history"]:
        item["total_requests"] = 10000

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_zero_lag_denominator(detector, observation):
    observation["history"][-7]["total_requests"] = 0

    with pytest.raises(ValueError):
        detector.predict_one(observation)


def test_tuple_history_supported(detector, observation):
    expected = detector.predict_one(observation)

    observation["history"] = tuple(observation["history"])

    assert detector.predict_one(observation) == expected


@pytest.mark.parametrize(
    "count,expected_direction",
    [
        (0, "below_reference"),
        (100000, "above_reference"),
    ],
)
def test_deviation_direction(
    detector, observation, count, expected_direction
):
    observation["total_requests"] = count

    assert detector.predict_one(observation)["direction"] == (
        expected_direction
    )


def test_severity_rank_consistency(detector, observation):
    result = detector.predict_one(observation)

    ranks = {
        "normal": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
    }

    assert result["severity_rank"] == ranks[result["severity"]]


def test_severity_score_consistency(detector, observation):
    result = detector.predict_one(observation)
    score = result["anomaly_score"]

    if score >= HIGH_THRESHOLD:
        expected = "high"
    elif score >= MEDIUM_THRESHOLD:
        expected = "medium"
    elif score >= LOW_THRESHOLD:
        expected = "low"
    else:
        expected = "normal"

    assert result["severity"] == expected


@pytest.mark.parametrize("score", [
    np.nextafter(LOW_THRESHOLD, -np.inf),
    LOW_THRESHOLD,
    np.nextafter(MEDIUM_THRESHOLD, -np.inf),
    MEDIUM_THRESHOLD,
    np.nextafter(HIGH_THRESHOLD, -np.inf),
    HIGH_THRESHOLD,
])
def test_severity_boundary_callable(detector, score):
    result = detector.classify_score(float(score))

    if score >= HIGH_THRESHOLD:
        expected = "high"
    elif score >= MEDIUM_THRESHOLD:
        expected = "medium"
    elif score >= LOW_THRESHOLD:
        expected = "low"
    else:
        expected = "normal"

    # Support the classifier's structured return value.
    if isinstance(result, dict):
        assert result["severity"] == expected
    elif isinstance(result, (tuple, list)):
        assert expected in result
    else:
        assert result == expected


def test_missing_model_detected(tmp_path):
    copied = tmp_path / "anomaly"
    shutil.copytree(ARTIFACT_DIR, copied)

    (copied / "isolation_forest.joblib").unlink()

    with pytest.raises(FileNotFoundError):
        AnomalyDetector(artifact_dir=copied)


@pytest.mark.parametrize("filename", [
    "isolation_forest.joblib",
    "anomaly_feature_schema.json",
    "anomaly_model_metadata.json",
])
def test_modified_artifact_detected(tmp_path, filename):
    copied = tmp_path / "anomaly"
    shutil.copytree(ARTIFACT_DIR, copied)

    with (copied / filename).open("ab") as file:
        file.write(b"\nmodified")

    with pytest.raises(ValueError):
        AnomalyDetector(artifact_dir=copied)


def test_manifest_version_mismatch(tmp_path):
    copied = tmp_path / "anomaly"
    shutil.copytree(ARTIFACT_DIR, copied)

    manifest_path = copied / "anomaly_artifact_manifest.json"

    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_version"] = "999.0.0"

    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError):
        AnomalyDetector(artifact_dir=copied)


def test_independent_artifact_copy(tmp_path, observation, detector):
    copied = tmp_path / "anomaly"
    shutil.copytree(ARTIFACT_DIR, copied)

    independent = AnomalyDetector(artifact_dir=copied)

    assert independent.predict_one(observation) == (
        detector.predict_one(observation)
    )
