"""Runtime registry for the existing inference engines."""

import logging
import time

from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable

from src.models.forecast_inference import ForecastInference
from src.models.resolution_inference import ResolutionPredictor
from src.models.anomaly_inference import AnomalyDetector


logger = logging.getLogger(__name__)

MODEL_NAMES = (
    "forecasting",
    "resolution",
    "anomaly"
)


class ModelUnavailableError(RuntimeError):
    """Requested inference engine is unavailable."""


class UnknownModelError(KeyError):
    """Requested model is not registered."""


@dataclass
class ModelEntry:
    name: str
    status: str = "not_loaded"
    engine: Any = None
    load_seconds: float | None = None
    error_code: str | None = None
    load_attempts: int = 0


def default_model_loaders():
    """Return factories for the existing inference engines."""

    return {
        "forecasting": ForecastInference,
        "resolution": ResolutionPredictor,
        "anomaly": AnomalyDetector
    }


class ModelRegistry:
    """Manage inference engines for one application instance."""

    def __init__(
        self,
        loaders: dict[str, Callable] | None = None
    ):
        self._loaders = dict(
            default_model_loaders()
            if loaders is None
            else loaders
        )

        if set(self._loaders) != set(MODEL_NAMES):
            raise ValueError(
                "Exactly three registered model loaders "
                "are required."
            )

        if not all(
            callable(loader)
            for loader in self._loaders.values()
        ):
            raise TypeError(
                "All model loaders must be callable."
            )

        self._entries = {
            name: ModelEntry(name=name)
            for name in MODEL_NAMES
        }

        self._lock = RLock()

        self._initialized = False
        self._closed = False

    @property
    def initialized(self):
        with self._lock:
            return self._initialized

    @property
    def ready(self):
        with self._lock:
            return (
                self._initialized
                and not self._closed
                and all(
                    entry.status == "available"
                    for entry in self._entries.values()
                )
            )

    @property
    def available_count(self):
        with self._lock:
            return sum(
                entry.status == "available"
                for entry in self._entries.values()
            )

    @property
    def status(self):
        with self._lock:
            if self._closed:
                return "stopped"

            if not self._initialized:
                return "not_initialized"

            if self.ready:
                return "ready"

            if self.available_count > 0:
                return "degraded"

            return "unavailable"

    def initialize(self):
        """Attempt to load each engine once."""

        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "A stopped registry cannot be restarted."
                )

            if self._initialized:
                return self.snapshot()

            for name, entry in self._entries.items():
                entry.status = "loading"
                entry.load_attempts += 1

                start = time.perf_counter()

                try:
                    engine = self._loaders[name]()

                    if engine is None:
                        raise RuntimeError(
                            "Model loader returned no engine."
                        )

                    entry.engine = engine
                    entry.status = "available"
                    entry.error_code = None

                except Exception:
                    entry.engine = None
                    entry.status = "failed"
                    entry.error_code = "MODEL_LOAD_FAILED"

                    logger.error(
                        "Model initialization failed: %s",
                        name
                    )

                finally:
                    entry.load_seconds = (
                        time.perf_counter() - start
                    )

            self._initialized = True

            return self.snapshot()

    def get(self, name):
        """Return an available engine without reloading it."""

        with self._lock:
            if name not in self._entries:
                raise UnknownModelError(name)

            entry = self._entries[name]

            if entry.status != "available":
                raise ModelUnavailableError(
                    f"Model unavailable: {name}"
                )

            return entry.engine

    def model_status(self, name):
        """Return sanitized model status information."""

        with self._lock:
            if name not in self._entries:
                raise UnknownModelError(name)

            entry = self._entries[name]

            return {
                "name": entry.name,
                "status": entry.status,
                "available": (
                    entry.status == "available"
                ),
                "load_seconds": entry.load_seconds,
                "load_attempts": entry.load_attempts,
                "error_code": entry.error_code,
                "production_ready": False
            }

    def snapshot(self):
        """Return a JSON-compatible registry summary."""

        with self._lock:
            return {
                "status": self.status,
                "initialized": self.initialized,
                "ready": self.ready,
                "available_models": self.available_count,
                "total_models": len(self._entries),
                "production_ready": False,
                "models": [
                    self.model_status(name)
                    for name in MODEL_NAMES
                ]
            }

    def shutdown(self):
        """Release references and mark engines unavailable."""

        with self._lock:
            for entry in self._entries.values():
                entry.engine = None
                entry.status = "stopped"

            self._initialized = False
            self._closed = True
