"""Temporary, non-sensitive frontend session state."""

from collections.abc import MutableMapping


PAGE_IDS = (
    "overview",
    "forecasting",
    "resolution",
    "anomaly",
    "performance",
    "system_status"
)

STATE_DEFAULTS = {
    "nyc311_active_page": "overview",
    "nyc311_show_help": False,
    "nyc311_navigation_count": 0
}


def initialize_session_state(
    state: MutableMapping
) -> None:
    """Initialize missing application-owned keys."""

    for key, value in STATE_DEFAULTS.items():
        if key not in state:
            state[key] = value

    if state["nyc311_active_page"] not in PAGE_IDS:
        state["nyc311_active_page"] = "overview"

    if type(state["nyc311_show_help"]) is not bool:
        state["nyc311_show_help"] = False

    count = state["nyc311_navigation_count"]

    if type(count) is not int or count < 0:
        state["nyc311_navigation_count"] = 0


def set_active_page(
    state: MutableMapping,
    page_id: str
) -> None:
    """Record a valid page transition."""

    if page_id not in PAGE_IDS:
        raise ValueError("Unknown application page.")

    initialize_session_state(state)

    if state["nyc311_active_page"] != page_id:
        state["nyc311_active_page"] = page_id
        state["nyc311_navigation_count"] += 1


def reset_application_state(
    state: MutableMapping
) -> None:
    """Reset only application-owned interface state."""

    for key, value in STATE_DEFAULTS.items():
        state[key] = value


def get_state_snapshot(
    state: MutableMapping
) -> dict:
    """Return only approved interface state."""

    initialize_session_state(state)

    return {
        key: state[key]
        for key in STATE_DEFAULTS
    }
