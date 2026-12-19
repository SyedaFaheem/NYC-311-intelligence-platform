"""Read-only historical model performance evidence."""

from datetime import date
from pathlib import Path
import json
import math

import pandas as pd

from src.frontend.config import get_frontend_settings


MODEL_NAMES = (
    "forecasting",
    "resolution",
    "anomaly",
)

EVIDENCE_FILENAME = "streamlit_performance_evidence.json"


class PerformanceEvidenceError(ValueError):
    """Historical performance evidence is unavailable or invalid."""


def finite_number(value, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PerformanceEvidenceError("Invalid numerical evidence.")

    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise PerformanceEvidenceError(
            "Invalid numerical evidence."
        ) from exc

    if not math.isfinite(number):
        raise PerformanceEvidenceError("Nonfinite numerical evidence.")

    if minimum is not None and number < minimum:
        raise PerformanceEvidenceError("Evidence below permitted range.")

    if maximum is not None and number > maximum:
        raise PerformanceEvidenceError("Evidence above permitted range.")

    return number


def percentage_change(candidate, reference):
    candidate = finite_number(candidate, minimum=0)
    reference = finite_number(reference, minimum=0)

    if reference == 0:
        return None

    return 100.0 * (candidate - reference) / reference


def alert_rate(alerts, observations):
    if type(alerts) is not int or type(observations) is not int:
        raise PerformanceEvidenceError("Invalid alert counts.")

    if observations <= 0 or alerts < 0 or alerts > observations:
        raise PerformanceEvidenceError("Invalid alert counts.")

    return 100.0 * alerts / observations


def validate_period(section):
    start = date.fromisoformat(section["evaluation_start"])
    end = date.fromisoformat(section["evaluation_end"])

    count = section["evaluation_observations"]

    if end < start or type(count) is not int or count <= 0:
        raise PerformanceEvidenceError("Invalid evaluation period.")

    return (end - start).days + 1


def validate_evidence(data):
    if not isinstance(data, dict):
        raise PerformanceEvidenceError("Invalid evidence object.")

    try:
        if data["schema_version"] != "1.0.0":
            raise PerformanceEvidenceError("Unsupported evidence version.")

        if data["evidence_type"] != "curated_historical_evaluation":
            raise PerformanceEvidenceError("Invalid evidence type.")

        if data["historical_data_year"] != 2025:
            raise PerformanceEvidenceError("Unexpected historical year.")

        if data["production_ready"] is not False:
            raise PerformanceEvidenceError("Invalid readiness claim.")

        if type(data["independent_source_reconciliation_complete"]) is not bool:
            raise PerformanceEvidenceError("Invalid reconciliation status.")

        if data["provenance"]["new_evaluation_performed"] is not False:
            raise PerformanceEvidenceError("Unexpected evaluation claim.")

        for name in MODEL_NAMES:
            section = data[name]
            validate_period(section)

            limitations = section["limitations"]

            if (
                not isinstance(limitations, list)
                or not limitations
                or not all(
                    isinstance(item, str) and item.strip()
                    for item in limitations
                )
            ):
                raise PerformanceEvidenceError("Missing model limitations.")

        forecast = data["forecasting"]

        if forecast["forecast_horizon_days"] != 1:
            raise PerformanceEvidenceError("Invalid forecast horizon.")

        if forecast["evaluation_method"] != "rolling_one_day_ahead":
            raise PerformanceEvidenceError("Invalid forecasting method.")

        if validate_period(forecast) != forecast["evaluation_observations"]:
            raise PerformanceEvidenceError("Forecast observation mismatch.")

        for key in ("mae", "rmse", "mape_percent"):
            finite_number(forecast["metrics"][key], minimum=0)

        if forecast["metrics"]["rmse"] < forecast["metrics"]["mae"]:
            raise PerformanceEvidenceError("Inconsistent forecast errors.")

        finite_number(forecast["train_mae"], minimum=0)

        for key in ("naive", "seasonal_naive"):
            finite_number(forecast["baseline_mae"][key], minimum=0)

        resolution = data["resolution"]

        if resolution["target"] != "administrative_closure_hours":
            raise PerformanceEvidenceError("Invalid resolution target.")

        if resolution["default_estimator"] != "complaint_median":
            raise PerformanceEvidenceError("Unexpected default estimator.")

        if resolution["selection_after_test"] is not True:
            raise PerformanceEvidenceError("Missing selection disclosure.")

        for name in ("complaint_median", "xgboost"):
            metrics = resolution["estimators"][name]

            for key in ("mae", "rmse", "median_absolute_error", "rmsle"):
                finite_number(metrics[key], minimum=0)

            finite_number(metrics["r2"], maximum=1)
            finite_number(metrics["bias"])

            if metrics["rmse"] < metrics["mae"]:
                raise PerformanceEvidenceError("Inconsistent resolution errors.")

            if abs(metrics["bias"]) > metrics["mae"] + 1e-6:
                raise PerformanceEvidenceError("Inconsistent resolution bias.")

        duration = resolution["long_duration"]

        n7 = duration["over_7_days_records"]
        n90 = duration["over_90_days_records"]

        if (
            type(n7) is not int
            or type(n90) is not int
            or not 0 <= n90 <= n7 <= resolution["evaluation_observations"]
        ):
            raise PerformanceEvidenceError("Invalid duration population.")

        share7 = finite_number(
            duration["over_7_days_error_share_percent"], 0, 100
        )

        share90 = finite_number(
            duration["over_90_days_error_share_percent"], 0, 100
        )

        if share90 > share7:
            raise PerformanceEvidenceError("Invalid duration error shares.")

        anomaly = data["anomaly"]

        if anomaly["history_days"] != 28:
            raise PerformanceEvidenceError("Invalid anomaly history.")

        if anomaly["verified_real_world_labels"] is not False:
            raise PerformanceEvidenceError("Unsupported label claim.")

        if anomaly["severity_provisional"] is not True:
            raise PerformanceEvidenceError("Invalid severity claim.")

        if validate_period(anomaly) != anomaly["evaluation_observations"]:
            raise PerformanceEvidenceError("Anomaly observation mismatch.")

        for key in (
            "precision", "recall", "f1",
            "average_precision", "roc_auc"
        ):
            finite_number(
                anomaly["synthetic_validation"][key], 0, 1
            )

        thresholds = anomaly["thresholds"]

        low = finite_number(thresholds["anomaly"], 0, 1)
        medium = finite_number(thresholds["medium"], 0, 1)
        high = finite_number(thresholds["high"], 0, 1)

        settings = get_frontend_settings()

        if not math.isclose(
            low,
            settings.anomaly_threshold,
            rel_tol=0,
            abs_tol=1e-12
        ):
            raise PerformanceEvidenceError("Frozen threshold mismatch.")

        if not low < medium < high:
            raise PerformanceEvidenceError("Invalid severity thresholds.")

        if thresholds["benchmark"] != 2.0:
            raise PerformanceEvidenceError("Benchmark threshold mismatch.")

        for name in ("isolation_forest", "rolling_deviation_14"):
            counts = anomaly["historical_alerts"][name]

            for partition in ("validation", "held_out"):
                alert_rate(
                    counts[f"{partition}_alerts"],
                    counts[f"{partition}_observations"]
                )

            if (
                counts["held_out_observations"]
                != anomaly["evaluation_observations"]
            ):
                raise PerformanceEvidenceError("Alert population mismatch.")

    except PerformanceEvidenceError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise PerformanceEvidenceError(
            "Historical evidence has an invalid structure."
        ) from exc

    return data


def load_performance_evidence(path=None):
    if path is None:
        path = (
            get_frontend_settings().reports_dir
            / EVIDENCE_FILENAME
        )

    try:
        data = json.loads(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PerformanceEvidenceError(
            "Historical performance evidence could not be loaded."
        ) from exc

    return validate_evidence(data)


def forecast_comparison(data):
    section = data["forecasting"]

    return pd.DataFrame([
        {
            "model": "XGBoost",
            "mae": section["metrics"]["mae"],
        },
        {
            "model": "Naive",
            "mae": section["baseline_mae"]["naive"],
        },
        {
            "model": "Seasonal naive",
            "mae": section["baseline_mae"]["seasonal_naive"],
        },
    ])


def resolution_comparison(data):
    estimators = data["resolution"]["estimators"]

    return pd.DataFrame([
        {
            "estimator": label,
            **estimators[name],
        }
        for name, label in (
            ("complaint_median", "Complaint median"),
            ("xgboost", "XGBoost"),
        )
    ])


def anomaly_comparison(data):
    rows = []

    for name, label in (
        ("isolation_forest", "Isolation Forest"),
        ("rolling_deviation_14", "Rolling deviation (14 days)"),
    ):
        counts = data["anomaly"]["historical_alerts"][name]

        rows.append({
            "detector": label,
            **counts,
            "validation_alert_rate_percent": alert_rate(
                counts["validation_alerts"],
                counts["validation_observations"]
            ),
            "held_out_alert_rate_percent": alert_rate(
                counts["held_out_alerts"],
                counts["held_out_observations"]
            ),
        })

    return pd.DataFrame(rows)


def evaluation_inventory(data):
    return pd.DataFrame([
        {
            "system": name,
            "model": data[name]["model"],
            "evaluation_start": data[name]["evaluation_start"],
            "evaluation_end": data[name]["evaluation_end"],
            "observations": data[name]["evaluation_observations"],
            "observation_unit": (
                "requests" if name == "resolution" else "days"
            ),
            "production_ready": False,
        }
        for name in MODEL_NAMES
    ])


def performance_summary(data):
    forecast = data["forecasting"]
    resolution = data["resolution"]
    anomaly = data["anomaly"]

    counts = anomaly["historical_alerts"]["isolation_forest"]

    return {
        "forecast_mae": forecast["metrics"]["mae"],
        "forecast_naive_improvement_percent": -percentage_change(
            forecast["metrics"]["mae"],
            forecast["baseline_mae"]["naive"]
        ),
        "resolution_default_mae": (
            resolution["estimators"]["complaint_median"]["mae"]
        ),
        "resolution_xgboost_mae_change_percent": percentage_change(
            resolution["estimators"]["xgboost"]["mae"],
            resolution["estimators"]["complaint_median"]["mae"]
        ),
        "anomaly_synthetic_f1": (
            anomaly["synthetic_validation"]["f1"]
        ),
        "anomaly_held_out_alert_rate_percent": alert_rate(
            counts["held_out_alerts"],
            counts["held_out_observations"]
        ),
        "production_ready": False,
    }
