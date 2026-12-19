"""Validated configuration for the Streamlit application."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class FrontendSettings(BaseModel):
    """Immutable frontend development settings."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    project_name: str = "NYC 311 Intelligence Platform"
    application_name: str = "NYC 311 Intelligence Application"
    application_version: Literal["1.0.0"] = "1.0.0"

    environment: Literal["development", "testing"] = "development"

    api_base_url: str = "http://127.0.0.1:8000"
    api_prefix: Literal["/api/v1"] = "/api/v1"

    api_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=120,
    )

    api_connect_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        le=30,
    )

    frontend_host: Literal["127.0.0.1"] = "127.0.0.1"

    frontend_port: int = Field(
        default=8501,
        ge=1024,
        le=65535,
    )

    application_pages: Literal[6] = 6
    supported_api_operations: Literal[10] = 10

    historical_data_year: Literal[2025] = 2025
    historical_total_requests: Literal[3655041] = 3655041

    forecast_horizon_days: Literal[1] = 1
    forecast_minimum_history_days: Literal[28] = 28

    resolution_default_estimator: Literal[
        "complaint_median"
    ] = "complaint_median"

    resolution_supported_estimators: tuple[
        Literal[
            "complaint_median",
            "agency_median",
            "global_median",
            "global_mean",
            "xgboost",
        ],
        ...,
    ] = (
        "complaint_median",
        "agency_median",
        "global_median",
        "global_mean",
        "xgboost",
    )

    anomaly_history_days: Literal[28] = 28

    anomaly_detector: Literal[
        "isolation_forest"
    ] = "isolation_forest"

    anomaly_threshold: Literal[
        0.5355093104846681
    ] = 0.5355093104846681

    maximum_batch_size: int = Field(
        default=100,
        ge=1,
        le=100,
    )

    maximum_request_body_bytes: int = Field(
        default=1048576,
        ge=1,
        le=1048576,
    )

    maximum_upload_bytes: int = Field(
        default=1048576,
        ge=1,
        le=1048576,
    )

    historical_report_cache_ttl_seconds: int = Field(
        default=300,
        ge=1,
        le=3600,
    )

    historical_report_caching_allowed: Literal[True] = True
    prediction_result_caching_allowed: Literal[False] = False

    direct_model_loading_allowed: Literal[False] = False
    model_refitting_allowed: Literal[False] = False
    backend_contract_changes_allowed: Literal[False] = False
    user_data_persistence_allowed: Literal[False] = False

    production_ready: Literal[False] = False
    public_deployment_enabled: Literal[False] = False

    random_state: Literal[42] = 42

    @field_validator("api_base_url")
    @classmethod
    def validate_local_api_destination(cls, value: str) -> str:
        """Permit only explicit IPv4 loopback HTTP destinations."""

        if not re.fullmatch(
            r"http://127[.]0[.]0[.]1:[0-9]{1,5}/?",
            value,
        ):
            raise ValueError(
                "API destination must be an approved local HTTP URL."
            )

        parsed = urlsplit(value)

        try:
            port = parsed.port
        except ValueError:
            raise ValueError("Invalid API port.") from None

        if port is None or not 1024 <= port <= 65535:
            raise ValueError(
                "API port must be between 1024 and 65535."
            )

        return f"http://127.0.0.1:{port}"

    @model_validator(mode="after")
    def validate_consistency(self):
        if self.api_connect_timeout_seconds > self.api_timeout_seconds:
            raise ValueError(
                "Connection timeout cannot exceed request timeout."
            )

        expected_estimators = {
            "complaint_median",
            "agency_median",
            "global_median",
            "global_mean",
            "xgboost",
        }

        if (
            len(self.resolution_supported_estimators) != 5
            or set(self.resolution_supported_estimators)
            != expected_estimators
        ):
            raise ValueError(
                "All five approved resolution estimators are required."
            )

        return self

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def payloads_dir(self) -> Path:
        return self.project_root / "examples" / "payloads"

    @property
    def api_documentation_url(self) -> str:
        return f"{self.api_base_url}/docs"


@lru_cache(maxsize=1)
def get_frontend_settings() -> FrontendSettings:
    """Return the shared immutable application configuration."""

    return FrontendSettings()
