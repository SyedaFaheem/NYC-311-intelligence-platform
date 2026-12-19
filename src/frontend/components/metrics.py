"""Reusable KPI formatting and rendering."""

from dataclasses import dataclass
from numbers import Real
import math

import streamlit as st


def format_metric(
    value,
    kind: str = "number",
    decimals: int = 2
) -> str:
    """Format a supported numerical metric."""

    allowed_kinds = {
        "number",
        "integer",
        "percent",
        "hours",
        "days"
    }

    if kind not in allowed_kinds:
        raise ValueError("Unsupported metric format.")

    if type(decimals) is not int or not 0 <= decimals <= 6:
        raise ValueError("Invalid decimal precision.")

    if value is None:
        return "N/A"

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Metric must be numeric.")

    numeric = float(value)

    if not math.isfinite(numeric):
        raise ValueError("Metric must be finite.")

    if kind == "integer":
        if not numeric.is_integer():
            raise ValueError("Integer metric requires a whole number.")

        return f"{int(value):,}"

    suffixes = {
        "number": "",
        "percent": "%",
        "hours": " h",
        "days": " d"
    }

    return f"{numeric:,.{decimals}f}{suffixes[kind]}"


@dataclass(frozen=True)
class MetricSpec:
    label: str
    value: Real | None
    kind: str = "number"
    decimals: int = 2
    help_text: str | None = None


def render_metric(spec: MetricSpec) -> None:
    if not isinstance(spec, MetricSpec):
        raise TypeError("Expected MetricSpec.")

    if not spec.label.strip():
        raise ValueError("Metric label cannot be empty.")

    st.metric(
        label=spec.label,
        value=format_metric(
            spec.value,
            spec.kind,
            spec.decimals
        ),
        help=spec.help_text
    )


def render_metric_grid(
    metrics,
    columns: int = 3
) -> None:
    if type(columns) is not int or not 1 <= columns <= 4:
        raise ValueError("Metric columns must be between 1 and 4.")

    metrics = list(metrics)

    if not metrics:
        raise ValueError("At least one metric is required.")

    for start in range(0, len(metrics), columns):
        group = metrics[start:start + columns]
        containers = st.columns(len(group))

        for container, spec in zip(containers, group):
            with container:
                render_metric(spec)
