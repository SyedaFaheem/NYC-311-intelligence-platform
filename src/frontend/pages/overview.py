"""Interactive historical NYC 311 overview."""

import calendar

import streamlit as st

from src.frontend.components.layout import render_page_header
from src.frontend.components.metrics import format_metric
from src.frontend.components.charts import (
    build_time_series,
    build_bar_chart,
    render_chart,
)
from src.frontend.services.analytics_service import (
    HistoricalFilters,
    load_filter_options,
    load_overview,
)


def _category_label(value):
    if value is None:
        return "All"

    if value == "__MISSING__":
        return "Missing / unspecified"

    return value


def _month_label(value):
    if value is None:
        return "All months"

    return calendar.month_name[value]


def _render_filters(options):
    st.subheader("Historical filters")

    first, second = st.columns(2)

    with first:
        month = st.selectbox(
            "Creation month",
            [None, *options["month"]],
            format_func=_month_label,
            key="overview_month",
        )

        borough = st.selectbox(
            "Borough",
            [None, *options["borough"]],
            format_func=_category_label,
            key="overview_borough",
        )

    with second:
        agency = st.selectbox(
            "Agency",
            [None, *options["agency"]],
            format_func=_category_label,
            key="overview_agency",
        )

        complaint_type = st.selectbox(
            "Complaint category",
            [None, *options["complaint_type"]],
            format_func=_category_label,
            key="overview_complaint_type",
        )

    return HistoricalFilters(
        month=month,
        borough=borough,
        agency=agency,
        complaint_type=complaint_type,
    )


def _render_kpis(kpis):
    specifications = [
        ("Total requests", "total_requests", "integer"),
        ("Closure rate", "closure_rate", "percent"),
        ("Median closure duration", "median_resolution_hours", "hours"),
        ("Non-closed requests", "non_closed_requests", "integer"),
        ("Complaint categories", "complaint_categories", "integer"),
        ("Agencies", "agencies", "integer"),
    ]

    for start in range(0, len(specifications), 3):
        columns = st.columns(3)

        for column, specification in zip(
            columns,
            specifications[start:start + 3],
        ):
            label, field, kind = specification

            column.metric(
                label,
                format_metric(kpis[field], kind=kind),
            )

    st.caption(
        "Closure statistics describe administrative closure, "
        "not independently verified physical resolution."
    )


def _render_charts(result, filters):
    st.subheader("Historical demand")

    if filters.month is None:
        figure = build_time_series(
            result["monthly"],
            "month",
            "total_requests",
            "Monthly request volume",
        )

        render_chart(figure, key="overview_monthly_chart")

    else:
        monthly = result["monthly"].copy()

        monthly["month_label"] = (
            monthly["month"].dt.strftime("%B %Y")
        )

        figure = build_bar_chart(
            monthly,
            "month_label",
            "total_requests",
            "Selected month request volume",
            top_n=1,
        )

        render_chart(figure, key="overview_monthly_chart")

    st.subheader("Complaint distribution")

    complaint_figure = build_bar_chart(
        result["complaints"],
        "complaint_type",
        "total_requests",
        "Leading complaint categories",
        top_n=10,
    )

    render_chart(
        complaint_figure,
        key="overview_complaint_chart",
    )

    st.caption(
        "The chart displays up to ten categories. "
        "The underlying summaries include every matching category."
    )

    st.subheader("Geographical distribution")

    borough_figure = build_bar_chart(
        result["boroughs"],
        "borough",
        "total_requests",
        "Requests by borough",
        top_n=10,
    )

    render_chart(
        borough_figure,
        key="overview_borough_chart",
    )

    st.subheader("Agency workload")

    agency_figure = build_bar_chart(
        result["agencies"],
        "agency",
        "total_requests",
        "Requests by agency",
        top_n=15,
    )

    render_chart(
        agency_figure,
        key="overview_agency_chart",
    )


def _render_agency_table(result):
    st.subheader("Agency closure statistics")

    columns = [
        "agency",
        "total_requests",
        "closed_requests",
        "non_closed_requests",
        "closure_rate",
        "valid_resolution_records",
        "median_resolution_hours",
    ]

    table = result["agencies"][columns].copy()

    table = table.rename(columns={
        "agency": "Agency",
        "total_requests": "Requests",
        "closed_requests": "Closed",
        "non_closed_requests": "Non-closed",
        "closure_rate": "Closure rate (%)",
        "valid_resolution_records": "Valid durations",
        "median_resolution_hours": "Median duration (hours)",
    })

    for name in (
        "Closure rate (%)",
        "Median duration (hours)",
    ):
        table[name] = table[name].round(2)

    st.dataframe(
        table,
        hide_index=True,
    )

    st.caption(
        "Agency statistics are not adjusted for complaint mix, "
        "case complexity or administrative processes."
    )


def _render_quality(kpis):
    st.subheader("Historical data quality")

    left, right = st.columns(2)

    left.metric(
        "Valid duration records",
        format_metric(
            kpis["valid_resolution_records"],
            kind="integer",
        ),
    )

    right.metric(
        "Valid duration coverage",
        format_metric(
            kpis["valid_resolution_coverage"],
            kind="percent",
        ),
    )

    left.metric(
        "Mean closure duration",
        format_metric(
            kpis["average_resolution_hours"],
            kind="hours",
        ),
    )

    right.metric(
        "Missing or invalid duration records",
        format_metric(
            kpis["missing_resolution_records"],
            kind="integer",
        ),
    )

    st.write(
        "Negative-duration flags:",
        format_metric(
            kpis["negative_duration_records"],
            kind="integer",
        ),
    )

    st.write(
        "Zero-duration flags:",
        format_metric(
            kpis["zero_duration_records"],
            kind="integer",
        ),
    )

    st.write(
        "Missing or invalid coordinates:",
        format_metric(
            kpis["invalid_coordinate_records"],
            kind="integer",
        ),
    )

    st.caption(
        "Negative durations are excluded from valid duration "
        "statistics. Valid zero durations are retained."
    )


def render() -> None:
    render_page_header(
        "Historical Overview",
        "Explore historical NYC 311 service requests created in 2025.",
    )

    st.caption(
        "January–December 2025 | Historical dataset | Not live data"
    )

    st.info(
        "This page presents historical aggregates. "
        "It does not require a running prediction API."
    )

    try:
        options = load_filter_options()
        filters = _render_filters(options)

        with st.spinner("Calculating historical summaries..."):
            result = load_overview(filters)

    except FileNotFoundError:
        st.error(
            "Historical dataset unavailable. Complete the "
            "data engineering preparation before using this page."
        )
        return

    except Exception:
        st.error(
            "Historical analytics could not be loaded. "
            "Verify the prepared dataset and try again."
        )
        return

    kpis = result["kpis"]

    st.subheader("Historical key performance indicators")

    _render_kpis(kpis)

    if kpis["total_requests"] == 0:
        st.warning(
            "No historical requests match the selected filters."
        )
        return

    _render_charts(result, filters)
    _render_agency_table(result)
    _render_quality(kpis)

    st.subheader("Coverage and interpretation")

    st.markdown(
        "- Requests are grouped by their creation date in 2025.\n"
        "- Closure dates may extend beyond December 2025.\n"
        "- The exact dataset observation cutoff is unverified.\n"
        "- Closure duration is not a guaranteed service deadline.\n"
        "- Complaint volume is not population-adjusted.\n"
        "- Unknown borough categories remain in the summaries.\n"
        "- All statistics reflect the selected historical filters."
    )
