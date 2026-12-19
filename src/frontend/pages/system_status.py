"""Streamlit system status and model metadata page."""

import pandas as pd
import streamlit as st

from src.frontend.components.layout import (
    render_page_header,
    render_research_warning,
)
from src.frontend.components.feedback import (
    render_feedback,
    render_empty_state,
)
from src.frontend.config import get_frontend_settings
from src.frontend.services.system_status_service import (
    MODEL_NAMES,
    collect_system_status,
    request_model_metadata,
)


MODEL_LABELS = {
    "forecasting": "Demand forecasting",
    "resolution": "Resolution prediction",
    "anomaly": "Anomaly detection",
}

ERROR_MESSAGES = {
    "CONNECTION_ERROR": "The API could not be reached.",
    "TIMEOUT": "The API request timed out.",
    "MODEL_UNAVAILABLE": "The requested service is unavailable.",
    "RESPONSE_CONTRACT_ERROR": "The API response failed validation.",
    "INTERNAL_SERVER_ERROR": "The API reported an internal error.",
    "NOT_FOUND": "The requested resource was not found.",
}

ISSUE_MESSAGES = {
    "INVALID_HEALTH_STATE":
        "The health response contains inconsistent information.",
    "INVALID_READINESS_STATE":
        "The readiness response contains inconsistent information.",
    "INVALID_MODEL_INVENTORY":
        "The model inventory contains inconsistent information.",
    "INVALID_APPLICATION_STATE":
        "The application overview failed semantic validation.",
    "MODEL_AVAILABILITY_MISMATCH":
        "Model availability differed between endpoint observations.",
    "API_VERSION_MISMATCH":
        "API versions differed between endpoint observations.",
}


def format_boolean(value):
    """Format a known or unknown Boolean state."""
    if value is True:
        return "Yes"

    if value is False:
        return "No"

    return "Unknown"


def render_status_summary(snapshot):
    summary = snapshot["summary"]

    st.subheader("Current status observation")

    columns = st.columns(3)

    columns[0].metric(
        "Backend connectivity",
        summary["connectivity"].title(),
    )

    columns[1].metric(
        "Technical readiness",
        format_boolean(summary["technical_ready"]),
    )

    available = summary["available_models"]

    columns[2].metric(
        "Available models",
        (
            f"{available}/{summary['total_models']}"
            if available is not None
            else "Unknown"
        ),
    )

    state = summary["state"]

    if state == "ready":
        st.success(
            "The API is responding and all model services are available."
        )

    elif state == "degraded":
        st.warning(
            "The API is responding but the registry is not ready."
        )

    elif state == "unavailable":
        st.error(
            "The backend could not be reached."
        )

    elif state == "partial":
        st.warning(
            "Only partial or inconsistent system status "
            "information is available."
        )

    else:
        st.warning(
            "The current system state could not be established."
        )

    st.caption(
        f"Observation started: {snapshot['started_at']}"
    )

    st.caption(
        f"Observation completed: {snapshot['completed_at']}"
    )

    st.caption(
        "This is a point-in-time collection of sequential "
        "endpoint observations, not continuous monitoring."
    )

    for issue in summary["issues"]:
        st.warning(
            ISSUE_MESSAGES.get(
                issue,
                "An inconsistent status observation was detected.",
            )
        )


def render_endpoint_observations(snapshot):
    st.subheader("Endpoint observations")

    labels = {
        "health": "GET /health",
        "readiness": "GET /ready",
        "overview": "GET /",
        "models": "GET /api/v1/models",
    }

    rows = []

    for name, observation in snapshot["observations"].items():
        rows.append({
            "Endpoint": labels[name],
            "HTTP status": observation["status_code"],
            "Response validated": observation["success"],
            "Error code": observation["error_code"],
            "Request ID": observation["request_id"],
            "Observed at": observation["observed_at"],
        })

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
    )

    for name, observation in snapshot["observations"].items():
        if not observation["success"]:
            message = ERROR_MESSAGES.get(
                observation["error_code"],
                "The endpoint observation was unsuccessful.",
            )

            st.warning(f"{labels[name]}: {message}")

    readiness = snapshot["observations"]["readiness"]

    if readiness["success"] and readiness["status_code"] == 503:
        st.info(
            "HTTP 503 is a valid readiness response indicating "
            "that the registry is not ready. It does not mean "
            "the backend is disconnected."
        )


def render_application_status(snapshot):
    st.subheader("Application and registry")

    summary = snapshot["summary"]

    health = snapshot["observations"]["health"]
    overview = snapshot["observations"]["overview"]
    readiness = snapshot["observations"]["readiness"]

    health_data = (
        health["data"] if summary["health_valid"] else {}
    )

    overview_data = (
        overview["data"] if summary["overview_valid"] else {}
    )

    readiness_data = (
        readiness["data"] if summary["readiness_valid"] else {}
    )

    rows = [
        ("API alive", format_boolean(summary["alive"])),
        ("API version", health_data.get("api_version", "Unknown")),
        ("Environment", overview_data.get("environment", "Unknown")),
        (
            "Lifecycle status",
            health_data.get("lifecycle_status", "Unknown"),
        ),
        (
            "Registry initialized",
            format_boolean(summary["registry_initialized"]),
        ),
        (
            "Registry status",
            readiness_data.get("registry_status", "Unknown"),
        ),
        ("Production ready", "No"),
        ("Public deployment enabled", "No"),
    ]

    st.dataframe(
        pd.DataFrame(rows, columns=["Property", "Value"]),
        width="stretch",
        hide_index=True,
    )


def render_model_availability(snapshot):
    st.subheader("Model availability")

    summary = snapshot["summary"]
    observations = snapshot["observations"]

    if not summary["consistent"]:
        st.warning(
            "Endpoint observations disagree. Individual model "
            "availability is not presented as a confirmed state."
        )
        return

    inventory = (
        observations["models"]["data"]
        if summary["inventory_valid"]
        else None
    )

    readiness = (
        observations["readiness"]["data"]
        if summary["readiness_valid"]
        else None
    )

    if inventory is None and readiness is None:
        render_empty_state(
            "No validated model availability information is available."
        )
        return

    inventory_map = {
        model["name"]: model
        for model in (
            inventory["models"] if inventory else []
        )
    }

    runtime_map = {
        model["name"]: model
        for model in (
            readiness["models"] if readiness else []
        )
    }

    rows = []

    for name in MODEL_NAMES:
        model = inventory_map.get(name, {})
        runtime = runtime_map.get(name, {})

        available = model.get(
            "available",
            runtime.get("available"),
        )

        rows.append({
            "Model": MODEL_LABELS[name],
            "Available": format_boolean(available),
            "Status": runtime.get(
                "status",
                model.get("status", "Unknown"),
            ),
            "Artifact version": model.get(
                "artifact_version",
                "Unknown",
            ),
            "Load seconds": runtime.get("load_seconds"),
            "Load attempts": runtime.get("load_attempts"),
            "Error code": runtime.get("error_code"),
            "Production ready": "No",
        })

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
    )


def render_metadata(observation):
    if not observation["success"]:
        st.error(
            ERROR_MESSAGES.get(
                observation["error_code"],
                "Model metadata could not be retrieved.",
            )
        )

        if observation["request_id"]:
            st.caption(
                f"Request ID: {observation['request_id']}"
            )

        return

    data = observation["data"]

    st.subheader(data["display_name"])

    columns = st.columns(3)

    columns[0].metric(
        "Artifact version",
        data["artifact_version"],
    )

    columns[1].metric(
        "Model available",
        format_boolean(data["available"]),
    )

    columns[2].metric(
        "Production ready",
        "No",
    )

    st.write(data["purpose"])

    st.caption(
        f"Training data period: {data['training_data_period']}"
    )

    st.caption(
        f"Model type: {data['model_type']}"
    )

    st.markdown("**Supported capabilities**")

    for capability in data["supported_capabilities"]:
        st.write(f"- {capability}")

    with st.expander("Required inputs"):
        st.write(data["required_inputs"])

    with st.expander("Model configuration"):
        st.json(data["configuration"])

    with st.expander("Historical evaluation metrics"):
        metrics = [
            {"Metric": key, "Value": value}
            for key, value in data["evaluation_metrics"].items()
        ]

        if metrics:
            st.dataframe(
                pd.DataFrame(metrics),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No evaluation metrics supplied.")

    with st.expander("Scientific limitations"):
        for limitation in data["limitations"]:
            st.write(f"- {limitation}")

    st.warning(data["warning"])

    st.caption(
        f"Metadata observation: {observation['observed_at']}"
    )

    if observation["request_id"]:
        st.caption(
            f"Request ID: {observation['request_id']}"
        )


def render():
    settings = get_frontend_settings()

    render_page_header(
        "System Status",
        "Inspect API connectivity, technical readiness and model availability.",
    )

    render_research_warning()

    st.info(
        "Status checks are read-only and run only when requested. "
        "No predictions are generated."
    )

    st.caption(
        f"Configured API destination: {settings.api_base_url}"
    )

    if st.button(
        "Check system status",
        key="status_refresh",
        type="primary",
    ):
        try:
            with st.spinner("Collecting system status..."):
                snapshot = collect_system_status(settings)

            render_status_summary(snapshot)
            render_endpoint_observations(snapshot)
            render_application_status(snapshot)
            render_model_availability(snapshot)

        except Exception:
            st.error(
                "System status could not be collected safely."
            )

    else:
        render_empty_state(
            "Select Check system status to obtain a new observation."
        )

    st.divider()

    st.subheader("Model metadata")

    name = st.selectbox(
        "Select model",
        options=MODEL_NAMES,
        format_func=lambda value: MODEL_LABELS[value],
        key="status_model_name",
    )

    if st.button(
        "Retrieve model metadata",
        key="status_metadata_submit",
    ):
        try:
            with st.spinner("Retrieving model metadata..."):
                observation = request_model_metadata(
                    name,
                    settings,
                )

            render_metadata(observation)

        except Exception:
            st.error(
                "Model metadata could not be displayed safely."
            )

    else:
        st.caption(
            "Select a model and request its metadata."
        )

    st.divider()

    st.subheader("Scientific production readiness")

    st.warning(
        "Technical readiness does not establish model reliability "
        "or production suitability. All three modeling systems "
        "remain research systems. Public deployment is disabled."
    )

    st.caption(
        "Changing inputs or requesting another observation "
        "requires a new status check."
    )
