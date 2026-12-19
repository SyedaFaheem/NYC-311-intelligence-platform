"""Public model metadata and operational status service."""

from copy import deepcopy

from src.api.schemas.system import (
    ModelRuntimeStatus,
    ReadinessResponse
)

from src.api.schemas.metadata import (
    ModelSummary,
    ModelInventoryResponse,
    ModelMetadataResponse
)

from src.api.services.model_registry import (
    MODEL_NAMES,
    ModelRegistry,
    UnknownModelError
)


PUBLIC_MODEL_CATALOG = {
    "forecasting": {
        "display_name": "Daily Demand Forecasting",
        "artifact_version": "1.0.0",
        "model_type": "XGBoost regression",
        "endpoint_suffixes": [
            "/forecast/predict"
        ],
        "purpose": (
            "Forecast the next day's citywide NYC 311 "
            "service request count."
        ),
        "training_data_period": (
            "2025 NYC 311 historical data"
        ),
        "required_inputs": [
            "forecast_date",
            "historical_daily_counts"
        ],
        "supported_capabilities": [
            "One-day-ahead demand forecasting"
        ],
        "configuration": {
            "forecast_horizon_days": 1,
            "minimum_history_days": 28,
            "feature_count": 35
        },
        "evaluation_metrics": {
            "test_mae_requests": 1173.06,
            "test_rmse_requests": 1567.08,
            "test_mape_percent": 11.70
        },
        "limitations": [
            "One-day-ahead forecasting only.",
            "Historical evaluation uses observed prior-day counts.",
            "Not validated for recursive multi-day forecasting."
        ],
        "warning": (
            "Experimental demand forecast. "
            "Not a guaranteed future request count."
        )
    },
    "resolution": {
        "display_name": "Resolution Duration Prediction",
        "artifact_version": "1.0.0",
        "model_type": "Median baselines and XGBoost regression",
        "endpoint_suffixes": [
            "/resolution/predict",
            "/resolution/predict/batch"
        ],
        "purpose": (
            "Estimate hours until administrative closure "
            "of a NYC 311 service request."
        ),
        "training_data_period": (
            "2025 NYC 311 request cohort"
        ),
        "required_inputs": [
            "created_date",
            "agency",
            "complaint_type"
        ],
        "supported_capabilities": [
            "Single-record duration estimation",
            "Batch duration estimation",
            "Complaint median estimator",
            "Agency median estimator",
            "Global median estimator",
            "Global mean estimator",
            "Experimental XGBoost estimator"
        ],
        "configuration": {
            "default_estimator": "complaint_median",
            "feature_count": 23,
            "maximum_batch_size": 100
        },
        "evaluation_metrics": {
            "complaint_median_test_mae_hours": 163.8240,
            "xgboost_test_mae_hours": 180.2184
        },
        "limitations": [
            "Administrative closure is not physical resolution.",
            "Long-duration requests are substantially underpredicted.",
            "Default estimator selected after final evaluation.",
            "Future untouched evaluation is required."
        ],
        "warning": (
            "Experimental closure-duration estimate. "
            "Not a guaranteed resolution deadline."
        )
    },
    "anomaly": {
        "display_name": "Daily Demand Anomaly Detection",
        "artifact_version": "1.0.0",
        "model_type": "Isolation Forest",
        "endpoint_suffixes": [
            "/anomaly/predict",
            "/anomaly/predict/batch"
        ],
        "purpose": (
            "Identify statistically unusual completed "
            "citywide daily complaint counts."
        ),
        "training_data_period": (
            "2025 NYC 311 historical data"
        ),
        "required_inputs": [
            "request_date",
            "total_requests",
            "history"
        ],
        "supported_capabilities": [
            "Single-day anomaly detection",
            "Batch anomaly detection",
            "Statistical benchmark comparison",
            "Provisional severity classification"
        ],
        "configuration": {
            "history_days": 28,
            "feature_count": 7,
            "maximum_batch_size": 100,
            "anomaly_threshold": 0.5355093104846681,
            "medium_threshold": 0.5742872428964421,
            "high_threshold": 0.5816079030106531,
            "benchmark_threshold": 2.0,
            "benchmark_detector": "rolling_deviation_14",
            "severity_provisional": True
        },
        "evaluation_metrics": {
            "synthetic_validation_f1": 0.8888289465324682,
            "heldout_historical_alert_rate_percent": (
                33 / 51 * 100
            )
        },
        "limitations": [
            "No verified real-world anomaly labels.",
            "High held-out historical alert rate.",
            "Severity measures statistical unusualness.",
            "Severity does not measure harm."
        ],
        "warning": (
            "Research model only. Held-out historical "
            "alert rate was 64.71%. Alerts and severity "
            "are not verified operational anomalies "
            "or measures of harm."
        )
    }
}


def get_runtime_status(
    registry: ModelRegistry | None,
    model_name: str
) -> ModelRuntimeStatus:
    """Return an allowlisted runtime status."""

    if model_name not in MODEL_NAMES:
        raise UnknownModelError(model_name)

    if registry is None:
        return ModelRuntimeStatus(
            name=model_name,
            status="not_loaded",
            available=False,
            load_seconds=None,
            load_attempts=0,
            error_code=None
        )

    status = registry.model_status(model_name)

    return ModelRuntimeStatus(
        name=model_name,
        status=status["status"],
        available=status["available"],
        load_seconds=status["load_seconds"],
        load_attempts=status["load_attempts"],
        error_code=(
            "MODEL_LOAD_FAILED"
            if status["error_code"] is not None
            else None
        )
    )


def build_readiness(
    registry: ModelRegistry | None
) -> ReadinessResponse:
    """Report readiness without running model inference."""

    if registry is None:
        return ReadinessResponse(
            status="not_ready",
            ready=False,
            registry_status="not_initialized",
            initialized=False,
            available_models=0,
            models=[
                get_runtime_status(None, name)
                for name in MODEL_NAMES
            ]
        )

    snapshot = registry.snapshot()

    models = [
        ModelRuntimeStatus(
            name=item["name"],
            status=item["status"],
            available=item["available"],
            load_seconds=item["load_seconds"],
            load_attempts=item["load_attempts"],
            error_code=(
                "MODEL_LOAD_FAILED"
                if item["error_code"] is not None
                else None
            )
        )
        for item in snapshot["models"]
    ]

    ready = bool(snapshot["ready"])

    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        ready=ready,
        registry_status=snapshot["status"],
        initialized=snapshot["initialized"],
        available_models=snapshot["available_models"],
        models=models
    )


def build_model_summary(
    model_name: str,
    runtime: ModelRuntimeStatus,
    api_prefix: str
) -> ModelSummary:
    """Combine public identity with current runtime state."""

    if model_name not in PUBLIC_MODEL_CATALOG:
        raise UnknownModelError(model_name)

    catalog = PUBLIC_MODEL_CATALOG[model_name]

    return ModelSummary(
        name=model_name,
        display_name=catalog["display_name"],
        artifact_version=catalog["artifact_version"],
        model_type=catalog["model_type"],
        available=runtime.available,
        status=runtime.status,
        endpoints=[
            api_prefix + suffix
            for suffix in catalog["endpoint_suffixes"]
        ]
    )


def build_model_inventory(
    registry: ModelRegistry | None,
    api_prefix: str
) -> ModelInventoryResponse:
    """Return all supported models, including unavailable models."""

    readiness = build_readiness(registry)

    return ModelInventoryResponse(
        available_models=readiness.available_models,
        models=[
            build_model_summary(
                runtime.name,
                runtime,
                api_prefix
            )
            for runtime in readiness.models
        ]
    )


def build_model_metadata(
    registry: ModelRegistry | None,
    model_name: str,
    api_prefix: str,
    max_batch_size: int = 100
) -> ModelMetadataResponse:
    """Return explicitly selected model metadata."""

    if model_name not in PUBLIC_MODEL_CATALOG:
        raise UnknownModelError(model_name)

    catalog = deepcopy(
        PUBLIC_MODEL_CATALOG[model_name]
    )

    runtime = get_runtime_status(
        registry,
        model_name
    )

    summary = build_model_summary(
        model_name,
        runtime,
        api_prefix
    )

    configuration = catalog["configuration"]

    if "maximum_batch_size" in configuration:
        configuration["maximum_batch_size"] = min(
            configuration["maximum_batch_size"],
            max_batch_size
        )

    return ModelMetadataResponse(
        **summary.model_dump(),
        purpose=catalog["purpose"],
        training_data_period=catalog["training_data_period"],
        required_inputs=catalog["required_inputs"],
        supported_capabilities=catalog["supported_capabilities"],
        configuration=configuration,
        evaluation_metrics=catalog["evaluation_metrics"],
        limitations=catalog["limitations"],
        warning=catalog["warning"],
        runtime=runtime
    )
