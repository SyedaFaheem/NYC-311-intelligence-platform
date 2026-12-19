"""Interactive NYC 311 administrative closure-time prediction."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.frontend.config import get_frontend_settings
from src.frontend.api_client import FrontendAPIError

from src.frontend.components.layout import (
    render_page_header,
    render_research_warning,
)

from src.frontend.components.metrics import (
    MetricSpec,
    render_metric_grid,
)

from src.frontend.components.charts import render_chart

from src.frontend.components.feedback import (
    render_api_error,
    render_empty_state,
    render_feedback,
)

from src.frontend.services.resolution_service import (
    OPTIONAL_TEXT_FIELDS,
    build_resolution_payload,
    build_resolution_batch_payload,
    load_resolution_demonstration,
    parse_resolution_csv,
    request_resolution,
    request_resolution_batch,
)


INPUT_MODES = (
    "Single request",
    "Batch CSV",
)

BATCH_SOURCES = (
    "Example batch",
    "Upload CSV",
)

ESTIMATOR_LABELS = {
    "complaint_median": "Complaint median (default)",
    "agency_median": "Agency median",
    "global_median": "Global median",
    "global_mean": "Global mean",
    "xgboost": "XGBoost regression",
}

FIELD_LABELS = {
    "descriptor": "Descriptor",
    "location_type": "Location type",
    "incident_zip": "Incident ZIP",
    "borough": "Borough",
    "city": "City",
    "open_data_channel_type": "Submission channel",
}


def render_model_context():
    st.subheader("Historical model performance")

    render_metric_grid([
        MetricSpec("Complaint median MAE (hours)", 163.8240),
        MetricSpec("XGBoost MAE (hours)", 180.2184),
        MetricSpec("Held-out requests", 627209, "integer"),
    ])

    performance = pd.DataFrame([
        {
            "Estimator": "Complaint median",
            "MAE (hours)": 163.8240,
            "RMSE (hours)": 624.0983,
            "R²": 0.1880,
            "Median absolute error (hours)": 5.7006,
            "Mean bias (hours)": -134.5409,
        },
        {
            "Estimator": "XGBoost",
            "MAE (hours)": 180.2184,
            "RMSE (hours)": 680.7736,
            "R²": 0.0338,
            "Median absolute error (hours)": 5.6644,
            "Mean bias (hours)": -171.3025,
        },
    ])

    st.dataframe(
        performance.round(4),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Held-out requests created during November–December 2025. "
        "Evaluation includes eligible requests with observed "
        "closure durations."
    )

    st.markdown(
        "Complaint median is the default because it achieved "
        "lower held-out MAE. This choice was made after final "
        "evaluation and requires independent future confirmation."
    )

    st.warning(
        "Both estimators substantially underestimated long-duration "
        "requests. Historical evaluation errors are not individual "
        "prediction intervals or guaranteed closure deadlines."
    )

    with st.expander("Additional scientific limitations"):
        st.markdown(
            "- Administrative closure is not necessarily physical "
            "problem resolution.\n"
            "- Requests without observed eligible closure durations "
            "were excluded from supervised evaluation.\n"
            "- Unequal follow-up and censoring may bias results.\n"
            "- XGBoost used a sampled final training population; "
            "baseline estimators used the full eligible refit population.\n"
            "- No verified live operational performance is claimed."
        )


def render_single_input(settings):
    demo = load_resolution_demonstration("single", settings)

    st.subheader("Complaint information")

    st.caption(
        "The form is prefilled with an illustrative example. "
        "Edit the fields to prepare your own request."
    )

    record = {}

    record["created_date"] = st.text_input(
        "Created date and time",
        value=demo["created_date"],
        key="resolution_created_date",
        help=(
            "Use an ISO timestamp, for example "
            "2026-01-01T22:00:00. Timestamps without offsets "
            "are interpreted by the backend as NYC local time."
        ),
    )

    left, right = st.columns(2)

    with left:
        record["agency"] = st.text_input(
            "Agency",
            value=demo["agency"],
            key="resolution_agency",
        )

    with right:
        record["complaint_type"] = st.text_input(
            "Complaint type",
            value=demo["complaint_type"],
            key="resolution_complaint_type",
        )

    with st.expander("Optional complaint attributes"):
        left, right = st.columns(2)

        for index, field in enumerate(OPTIONAL_TEXT_FIELDS):
            column = left if index % 2 == 0 else right

            with column:
                record[field] = st.text_input(
                    FIELD_LABELS[field],
                    value=demo.get(field) or "",
                    key=f"resolution_{field}",
                )

        latitude_column, longitude_column = st.columns(2)

        with latitude_column:
            latitude = st.text_input(
                "Latitude",
                value=str(demo["latitude"]),
                key="resolution_latitude",
            )

        with longitude_column:
            longitude = st.text_input(
                "Longitude",
                value=str(demo["longitude"]),
                key="resolution_longitude",
            )

        st.caption(
            "Leave optional fields blank when unavailable. "
            "Coordinates are normalized by the backend."
        )

    for field, value in (
        ("latitude", latitude),
        ("longitude", longitude),
    ):
        try:
            record[field] = float(value) if value.strip() else None
        except ValueError:
            raise ValueError(
                "Coordinates must be valid numbers."
            ) from None

    return record


def render_batch_input(estimator, settings):
    st.subheader("Batch complaint input")

    source = st.radio(
        "Batch input source",
        BATCH_SOURCES,
        key="resolution_batch_source",
    )

    if source == BATCH_SOURCES[0]:
        demo = load_resolution_demonstration("batch", settings)

        payload = build_resolution_batch_payload(
            demo["records"],
            estimator,
            settings,
        )

        st.caption(
            "Illustrative example records, not a live complaint feed."
        )

    else:
        st.caption(
            "Required CSV columns: created_date, agency, complaint_type. "
            "Optional columns: descriptor, location_type, incident_zip, "
            "borough, city, open_data_channel_type, latitude, longitude."
        )

        st.caption(
            f"Maximum {settings.maximum_batch_size} records. "
            f"Maximum upload size: "
            f"{settings.maximum_upload_bytes:,} bytes. "
            "Choose the estimator above for the entire batch."
        )

        uploaded = st.file_uploader(
            "Upload complaint records",
            type=["csv"],
            key="resolution_batch_upload",
        )

        if uploaded is None:
            return None

        payload = parse_resolution_csv(
            uploaded.getvalue(),
            estimator,
            settings,
        )

    render_metric_grid([
        MetricSpec(
            "Validated batch records",
            len(payload["records"]),
            "integer",
        ),
    ])

    with st.expander("Inspect submitted complaint records"):
        st.dataframe(
            pd.DataFrame(payload["records"]),
            width="stretch",
            hide_index=True,
        )

    return payload


def render_single_prediction(result):
    data = result.data

    st.subheader("Resolution prediction result")

    render_feedback(
        "Resolution response received and validated.",
        "success",
    )

    render_metric_grid([
        MetricSpec(
            "Estimated closure hours",
            data["predicted_resolution_hours"],
        ),
        MetricSpec(
            "Estimated closure days",
            data["predicted_resolution_days"],
        ),
    ])

    st.write(f"Estimator: {data['estimator']}")

    st.caption(
        f"Model artifact version: {data['artifact_version']}"
    )

    if data["fallback_used"]:
        st.warning(
            "The selected estimator used a fallback because "
            "the requested historical category was unavailable."
        )
    else:
        st.caption("Fallback used: No")

    if result.request_id:
        st.caption(f"Request ID: {result.request_id}")

    st.warning(
        "Experimental estimate of administrative closure duration. "
        "Not a guaranteed resolution deadline."
    )

    st.caption(
        "Prediction is displayed for this submission only. "
        "Changing inputs requires a new prediction."
    )


def render_batch_predictions(payload, result):
    predictions = result.data["predictions"]

    rows = []

    for index, (record, prediction) in enumerate(
        zip(payload["records"], predictions),
        start=1,
    ):
        rows.append({
            "Record": index,
            "Agency": record["agency"],
            "Complaint type": record["complaint_type"],
            "Estimated hours": prediction["predicted_resolution_hours"],
            "Estimated days": prediction["predicted_resolution_days"],
            "Estimator": prediction["estimator"],
            "Fallback used": prediction["fallback_used"],
            "Artifact version": prediction["artifact_version"],
        })

    table = pd.DataFrame(rows)

    st.subheader("Batch prediction results")

    render_feedback(
        "Batch response received and validated.",
        "success",
    )

    render_metric_grid([
        MetricSpec(
            "Predicted records",
            len(table),
            "integer",
        ),
        MetricSpec(
            "Median estimated hours",
            float(table["Estimated hours"].median()),
        ),
        MetricSpec(
            "Fallback records",
            int(table["Fallback used"].sum()),
            "integer",
        ),
    ])

    st.dataframe(
        table.round(4),
        width="stretch",
        hide_index=True,
    )

    figure = go.Figure(
        go.Bar(
            x=table["Record"].astype(str),
            y=table["Estimated hours"],
            name="Estimated closure duration",
        )
    )

    figure.update_layout(
        title="Estimated administrative closure duration by record",
        xaxis_title="Input record number",
        yaxis_title="Estimated hours",
        showlegend=False,
    )

    render_chart(
        figure,
        key="resolution_batch_prediction_chart",
    )

    st.caption(
        "Results are displayed in submitted record order. "
        "These are estimates, not observed closure durations."
    )

    if result.request_id:
        st.caption(f"Request ID: {result.request_id}")

    st.warning(
        "Experimental administrative closure estimates. "
        "Long-duration requests may be substantially underestimated."
    )

    st.caption(
        "Results are displayed for this submission only. "
        "Changing inputs requires a new prediction."
    )


def render() -> None:
    settings = get_frontend_settings()

    render_page_header(
        "Resolution Prediction",
        "Estimate administrative closure duration for NYC 311 requests.",
    )

    render_research_warning()

    st.info(
        "Administrative closure is not necessarily physical resolution. "
        "Provide complaint information available at request creation."
    )

    mode = st.radio(
        "Prediction mode",
        INPUT_MODES,
        key="resolution_input_mode",
    )

    estimators = settings.resolution_supported_estimators

    estimator = st.selectbox(
        "Resolution estimator",
        options=estimators,
        index=estimators.index(
            settings.resolution_default_estimator
        ),
        format_func=lambda value: ESTIMATOR_LABELS[value],
        key="resolution_estimator",
    )

    payload = None

    try:
        if mode == INPUT_MODES[0]:
            record = render_single_input(settings)

            payload = build_resolution_payload(
                record,
                estimator,
                settings,
            )

        else:
            payload = render_batch_input(
                estimator,
                settings,
            )

    except ValueError as error:
        render_feedback(str(error), "error")

    if payload is None:
        render_empty_state(
            "Provide valid complaint information to continue."
        )
        render_model_context()
        return

    submitted = st.button(
        "Estimate closure duration",
        key="resolution_submit",
        type="primary",
    )

    if submitted:
        try:
            with st.spinner("Requesting estimates from the local API..."):
                if mode == INPUT_MODES[0]:
                    result = request_resolution(
                        payload,
                        settings,
                    )
                else:
                    result = request_resolution_batch(
                        payload,
                        settings,
                    )

            if mode == INPUT_MODES[0]:
                render_single_prediction(result)
            else:
                render_batch_predictions(payload, result)

        except FrontendAPIError as error:
            render_api_error(error)

        except (ValueError, OSError):
            render_feedback(
                "Resolution prediction could not be completed. "
                "Verify the input and application configuration.",
                "error",
            )

    else:
        render_empty_state(
            "No resolution prediction has been requested "
            "for this submission."
        )

    render_model_context()
