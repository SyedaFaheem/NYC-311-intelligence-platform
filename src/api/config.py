"""Centralized configuration for the NYC 311 Intelligence API."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class APISettings(BaseModel):
    """Validated, immutable API application settings."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True
    )

    project_name: str = "NYC 311 Intelligence Platform"
    api_title: str = "NYC 311 Intelligence API"
    api_version: str = "1.0.0"
    api_prefix: Literal["/api/v1"] = "/api/v1"

    description: str = (
        "Research and portfolio demonstration API for NYC 311 "
        "demand forecasting, administrative closure-time estimation "
        "and completed-day anomaly detection."
    )

    environment: Literal["development", "testing"] = "development"

    project_root: Path = PROJECT_ROOT

    max_batch_size: int = Field(
        default=100,
        ge=1,
        le=100
    )

    max_request_body_bytes: int = Field(
        default=1048576,
        ge=1,
        le=1048576
    )

    forecast_horizon_days: Literal[1] = 1
    anomaly_history_days: Literal[28] = 28

    resolution_default_estimator: Literal[
        "complaint_median"
    ] = "complaint_median"

    model_refitting_allowed: Literal[False] = False
    production_ready: Literal[False] = False
    public_deployment_enabled: Literal[False] = False

    authentication_required_for_public_deployment: Literal[
        True
    ] = True

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def forecasting_artifact_dir(self) -> Path:
        return self.models_dir / "forecasting"

    @property
    def resolution_artifact_dir(self) -> Path:
        return self.models_dir / "resolution"

    @property
    def anomaly_artifact_dir(self) -> Path:
        return self.models_dir / "anomaly"


@lru_cache(maxsize=1)
def get_settings() -> APISettings:
    """Return the shared default API settings."""
    return APISettings()
