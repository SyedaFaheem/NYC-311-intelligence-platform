"""Streamlit application entry point."""

import streamlit as st

from src.frontend.config import (
    get_frontend_settings
)

from src.frontend.state import (
    initialize_session_state,
    set_active_page
)

from src.frontend.components.layout import (
    PAGE_CATALOG,
    render_sidebar,
    render_footer
)

from src.frontend.pages import (
    overview,
    forecasting,
    resolution,
    anomaly,
    performance,
    system_status
)


PAGE_RENDERERS = {
    "overview": overview.render,
    "forecasting": forecasting.render,
    "resolution": resolution.render,
    "anomaly": anomaly.render,
    "performance": performance.render,
    "system_status": system_status.render
}


def render_foundation() -> None:
    """Configure the application page."""

    settings = get_frontend_settings()

    st.set_page_config(
        page_title=settings.project_name,
        page_icon="🏙️",
        layout="wide",
        initial_sidebar_state="expanded"
    )



def render_project_introduction() -> None:
    """Display the project identity and application context."""

    settings = get_frontend_settings()

    st.title(settings.project_name)

    st.caption(
        f"Application version {settings.application_version}"
    )

    st.info(
        "Urban service analytics and experimental machine learning "
        "using NYC 311 service requests from 2025."
    )

    st.warning(
        "Research application only. Not production ready. "
        "Public deployment is disabled."
    )

    st.subheader("Application Configuration")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Application pages",
        settings.application_pages
    )

    col2.metric(
        "Supported API operations",
        settings.supported_api_operations
    )

    col3.metric(
        "Historical requests",
        "3,655,041"
    )

    st.subheader("Application Status")

    st.write(
        "All six application pages have been implemented."
    )

    st.caption(
        "Use System Status to check backend availability "
        "and model readiness."
    )

    st.subheader("Application Pages")

    for definition in PAGE_CATALOG.values():
        st.markdown(f"- {definition['title']}")

    st.divider()


def make_page_renderer(page_id):
    """Create a renderer for a navigation page."""

    def render_selected_page():
        set_active_page(
            st.session_state,
            page_id
        )

        if page_id == "overview":
            render_project_introduction()

        PAGE_RENDERERS[page_id]()

    return render_selected_page


def build_navigation_pages():
    """Build the six functional navigation pages."""

    return [
        st.Page(
            make_page_renderer(page_id),
            title=definition["title"],
            url_path=page_id,
            default=page_id == "overview"
        )
        for page_id, definition
        in PAGE_CATALOG.items()
    ]


def main():
    """Run the integrated research application."""

    render_foundation()

    initialize_session_state(
        st.session_state
    )

    selected_page = st.navigation(
        build_navigation_pages(),
        position="sidebar"
    )

    render_sidebar()

    selected_page.run()

    render_footer()


if __name__ == "__main__":
    main()
