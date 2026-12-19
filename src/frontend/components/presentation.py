
"""Shared presentation utilities for the Streamlit frontend."""

import math

import pandas as pd


MISSING_VALUE = "Not available"

CHART_COLORS = (
    "#2563EB",
    "#0891B2",
    "#0D9488",
    "#7C3AED",
    "#D97706",
    "#64748B",
)

STATUS_COLORS = {
    "success": "#15803D",
    "warning": "#B45309",
    "error": "#B91C1C",
    "unknown": "#64748B",
}


def is_missing(value):
    """Return whether a scalar presentation value is missing."""
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def finite_number(value):
    """Convert a finite numeric scalar for display only."""
    if is_missing(value) or isinstance(value, bool):
        return None

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return result if math.isfinite(result) else None


def format_integer(value):
    """Format a whole-number metric."""
    number = finite_number(value)

    if number is None:
        return MISSING_VALUE

    return f"{number:,.0f}"


def format_decimal(value, decimals=2):
    """Format a numeric metric without changing its source."""
    number = finite_number(value)

    if number is None:
        return MISSING_VALUE

    return f"{number:,.{decimals}f}"


def format_percentage(value, *, fraction=False, decimals=2):
    """Format a percentage using an explicit input convention."""
    number = finite_number(value)

    if number is None:
        return MISSING_VALUE

    if fraction:
        number *= 100

    return f"{number:,.{decimals}f}%"


def format_hours(value, decimals=2):
    """Format a duration measured in hours."""
    number = finite_number(value)

    if number is None:
        return MISSING_VALUE

    return f"{number:,.{decimals}f} hrs"


def format_optional_text(value):
    """Represent missing text without inventing information."""
    if is_missing(value):
        return MISSING_VALUE

    text = str(value).strip()

    return text if text else MISSING_VALUE


def style_plotly_figure(figure):
    """Apply presentation-only layout to a Plotly figure."""
    figure.update_layout(
        font={"size": 13},
        title_font={"size": 18},
        margin={
            "l": 45,
            "r": 25,
            "t": 60,
            "b": 45,
        },
        hoverlabel={"font_size": 12},
    )

    return figure
