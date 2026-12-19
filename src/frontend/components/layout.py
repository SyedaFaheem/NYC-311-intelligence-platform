"""Shared application layout components."""

import streamlit as st

from src.frontend.config import get_frontend_settings


PAGE_CATALOG = {
    "overview": {
        "title": "Historical Overview",
        "description": "Historical NYC 311 service request analytics.",
        "task": "9.5"
    },
    "forecasting": {
        "title": "Demand Forecasting",
        "description": "Experimental one-day-ahead demand forecasting.",
        "task": "9.6"
    },
    "resolution": {
        "title": "Resolution Prediction",
        "description": "Estimated administrative closure duration.",
        "task": "9.7"
    },
    "anomaly": {
        "title": "Anomaly Detection",
        "description": "Experimental daily demand anomaly detection.",
        "task": "9.8"
    },
    "performance": {
        "title": "Model Performance",
        "description": "Historical model evaluation and limitations.",
        "task": "9.9"
    },
    "system_status": {
        "title": "System Status",
        "description": "Backend availability and model readiness.",
        "task": "9.10"
    }
}

RESEARCH_WARNING = (
    "Research application only. Predictions and anomaly alerts "
    "are experimental and are not guaranteed operational outcomes. "
    "This application is not production ready."
)


def get_page_definition(page_id: str) -> dict:
    if page_id not in PAGE_CATALOG:
        raise ValueError("Unknown application page.")

    return PAGE_CATALOG[page_id].copy()


def render_page_header(
    title: str,
    description: str
) -> None:
    st.header(title)
    st.caption(description)


def render_research_warning() -> None:
    st.warning(RESEARCH_WARNING)


def render_sidebar() -> None:
    """Render shared application identity and context."""

    settings = get_frontend_settings()

    with st.sidebar:
        st.divider()

        st.markdown(
            f"### {settings.project_name}"
        )

        st.caption(
            f"Version {settings.application_version}"
        )

        st.caption(
            f"Historical data: "
            f"{settings.historical_data_year}"
        )

        st.divider()

        st.markdown("**Application context**")

        st.caption("Research and portfolio demonstration")

        st.caption(
            "Environment: "
            f"{settings.environment.capitalize()}"
        )

        st.caption("Production ready: No")
        st.caption("Public deployment: Disabled")

        st.divider()

        st.markdown("**Backend service**")

        st.caption(
            f"API destination: {settings.api_base_url}"
        )

        st.caption(
            "Use System Status to check "
            "backend availability and model readiness."
        )


def render_footer() -> None:
    settings = get_frontend_settings()

    st.divider()

    st.caption(
        f"Historical data: {settings.historical_data_year}"
        " | Research use only"
        " | Production ready: No"
    )


def render_placeholder(page_id: str) -> None:
    definition = get_page_definition(page_id)

    render_page_header(
        definition["title"],
        definition["description"]
    )

    render_research_warning()

    st.info(
        f"Functional implementation is scheduled "
        f"for Task {definition['task']}."
    )

    st.caption(
        "No live prediction or backend request has been "
        "performed by this placeholder."
    )
