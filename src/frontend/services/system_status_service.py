"""Read-only frontend system status collection."""

from datetime import datetime, timezone

from src.frontend.api_client import (
    FrontendAPIClient,
    FrontendAPIError,
)
from src.frontend.config import get_frontend_settings


MODEL_NAMES = (
    "forecasting",
    "resolution",
    "anomaly",
)

ENDPOINT_NAMES = (
    "health",
    "readiness",
    "overview",
    "models",
)

TRANSPORT_ERROR_CODES = {
    "CONNECTION_ERROR",
    "TIMEOUT",
}


def utc_timestamp():
    """Return the current UTC observation timestamp."""
    return datetime.now(timezone.utc).isoformat()


def validate_model_name(name):
    """Accept only known model identifiers."""
    if not isinstance(name, str) or name not in MODEL_NAMES:
        raise ValueError("Unknown model identifier.")

    return name


def observe_endpoint(operation, name):
    """Collect one endpoint result without losing other observations."""
    started_at = utc_timestamp()

    try:
        result = operation()

        return {
            "endpoint": name,
            "success": True,
            "status_code": result.status_code,
            "request_id": result.request_id,
            "data": result.data,
            "error_code": None,
            "observed_at": started_at,
        }

    except FrontendAPIError as exc:
        return {
            "endpoint": name,
            "success": False,
            "status_code": exc.status_code,
            "request_id": exc.request_id,
            "data": None,
            "error_code": exc.code,
            "observed_at": started_at,
        }


def validate_model_inventory(data):
    """Check model counts and unique model identities."""
    if not isinstance(data, dict):
        return False

    models = data.get("models")

    if not isinstance(models, list):
        return False

    if len(models) != len(MODEL_NAMES):
        return False

    if not all(isinstance(model, dict) for model in models):
        return False

    names = [model.get("name") for model in models]

    if not all(isinstance(name, str) for name in names):
        return False

    if set(names) != set(MODEL_NAMES):
        return False

    if not all(
        type(model.get("available")) is bool
        for model in models
    ):
        return False

    if not all(
        model.get("production_ready") is False
        for model in models
    ):
        return False

    available = sum(
        model["available"] for model in models
    )

    return (
        type(data.get("total_models")) is int
        and data["total_models"] == len(MODEL_NAMES)
        and type(data.get("available_models")) is int
        and data["available_models"] == available
        and data.get("production_ready") is False
    )


def validate_readiness(data, status_code):
    """Validate the semantic meaning of readiness responses."""
    if not validate_model_inventory(data):
        return False

    ready = data.get("ready")
    initialized = data.get("initialized")

    if type(ready) is not bool:
        return False

    if type(initialized) is not bool:
        return False

    if status_code == 200:
        return (
            ready is True
            and initialized is True
            and data.get("status") == "ready"
            and data["available_models"] == len(MODEL_NAMES)
        )

    if status_code == 503:
        return (
            ready is False
            and data.get("status") == "not_ready"
            and not (
                initialized
                and data["available_models"] == len(MODEL_NAMES)
            )
        )

    return False


def availability_mapping(data):
    """Return model availability indexed by model name."""
    return {
        model["name"]: model["available"]
        for model in data["models"]
    }


def interpret_status(observations):
    """Interpret observations without assuming atomic API state."""
    health = observations["health"]
    readiness = observations["readiness"]
    overview = observations["overview"]
    inventory = observations["models"]

    issues = []

    health_valid = (
        health["success"]
        and health["status_code"] == 200
        and health["data"].get("alive") is True
        and health["data"].get("status") == "alive"
        and health["data"].get("production_ready") is False
    )

    readiness_valid = (
        readiness["success"]
        and validate_readiness(
            readiness["data"],
            readiness["status_code"],
        )
    )

    inventory_valid = (
        inventory["success"]
        and inventory["status_code"] == 200
        and validate_model_inventory(inventory["data"])
    )

    overview_valid = (
        overview["success"]
        and overview["status_code"] == 200
        and overview["data"].get("production_ready") is False
        and overview["data"].get("public_deployment_enabled") is False
    )

    if health["success"] and not health_valid:
        issues.append("INVALID_HEALTH_STATE")

    if readiness["success"] and not readiness_valid:
        issues.append("INVALID_READINESS_STATE")

    if inventory["success"] and not inventory_valid:
        issues.append("INVALID_MODEL_INVENTORY")

    if overview["success"] and not overview_valid:
        issues.append("INVALID_APPLICATION_STATE")

    consistent = True

    if readiness_valid and inventory_valid:
        if availability_mapping(
            readiness["data"]
        ) != availability_mapping(inventory["data"]):
            consistent = False
            issues.append("MODEL_AVAILABILITY_MISMATCH")

    if health_valid and overview_valid:
        if health["data"].get("api_version") != (
            overview["data"].get("api_version")
        ):
            consistent = False
            issues.append("API_VERSION_MISMATCH")

    response_received = any(
        observation["success"]
        or observation["status_code"] is not None
        for observation in observations.values()
    )

    if response_received:
        connectivity = "connected"
    elif all(
        observation["error_code"] == "CONNECTION_ERROR"
        for observation in observations.values()
    ):
        connectivity = "unavailable"
    else:
        connectivity = "unconfirmed"

    technical_ready = None

    if readiness_valid and consistent:
        if readiness["data"]["ready"] is False:
            technical_ready = False

        elif health_valid and inventory_valid and not issues:
            technical_ready = True

    if connectivity == "unavailable":
        state = "unavailable"

    elif technical_ready is False:
        state = "degraded"

    elif (
        technical_ready is True
        and overview_valid
        and all(
            observation["success"]
            for observation in observations.values()
        )
    ):
        state = "ready"

    elif response_received:
        state = "partial"

    else:
        state = "unknown"

    model_data = None

    if inventory_valid:
        model_data = inventory["data"]

    elif readiness_valid:
        model_data = readiness["data"]

    return {
        "connectivity": connectivity,
        "state": state,
        "alive": True if health_valid else None,
        "technical_ready": technical_ready,
        "available_models": (
            model_data["available_models"]
            if model_data is not None else None
        ),
        "total_models": len(MODEL_NAMES),
        "registry_initialized": (
            readiness["data"]["initialized"]
            if readiness_valid else None
        ),
        "health_valid": health_valid,
        "readiness_valid": readiness_valid,
        "inventory_valid": inventory_valid,
        "overview_valid": overview_valid,
        "consistent": consistent,
        "issues": issues,
        "production_ready": False,
        "public_deployment_enabled": False,
    }


def collect_system_status(settings=None, *, transport=None):
    """Collect one explicitly requested status snapshot."""
    settings = settings or get_frontend_settings()

    started_at = utc_timestamp()

    with FrontendAPIClient(
        settings,
        transport=transport,
    ) as client:
        observations = {}

        for name in ENDPOINT_NAMES:
            observations[name] = observe_endpoint(
                getattr(client, name),
                name,
            )

    return {
        "started_at": started_at,
        "completed_at": utc_timestamp(),
        "observations": observations,
        "summary": interpret_status(observations),
    }


def request_model_metadata(
    name,
    settings=None,
    *,
    transport=None,
):
    """Retrieve metadata without generating predictions."""
    name = validate_model_name(name)
    settings = settings or get_frontend_settings()

    with FrontendAPIClient(
        settings,
        transport=transport,
    ) as client:
        observation = observe_endpoint(
            lambda: client.model_metadata(name),
            "model_metadata",
        )

    if observation["success"]:
        data = observation["data"]

        if (
            data.get("name") != name
            or data.get("production_ready") is not False
            or not isinstance(data.get("runtime"), dict)
            or data["runtime"].get("name") != name
            or data["runtime"].get("production_ready") is not False
        ):
            observation = {
                **observation,
                "success": False,
                "data": None,
                "error_code": "RESPONSE_CONTRACT_ERROR",
            }

    return observation
