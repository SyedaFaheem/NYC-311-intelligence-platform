"""Streamlit anomaly detection page."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from datetime import timedelta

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

from src.frontend.components.charts import (
    style_figure,
    render_chart,
)

from src.frontend.components.feedback import (
    render_api_error,
    render_feedback,
)

from src.frontend.services.anomaly_service import (
    build_anomaly_payload,
    build_anomaly_batch_payload,
    build_single_from_series,
    build_batch_from_series,
    parse_observation_csv,
    load_anomaly_demonstration,
    request_anomaly,
    request_anomaly_batch,
)


INPUT_MODES = (
    "Single observation",
    "Batch observations",
)

SINGLE_SOURCES = (
    "Actual historical demonstration",
    "Synthetic demonstration",
    "Manual observation",
    "Upload CSV",
)

BATCH_SOURCES = (
    "Example batch",
    "Upload CSV",
)


def render_model_context():
    st.subheader("Historical model performance")

    render_metric_grid([
        MetricSpec("Synthetic validation F1", 0.8888289465,
                   decimals=4),

        MetricSpec("Synthetic validation ROC-AUC", 0.9566833269,
                   decimals=4),

        MetricSpec("Held-out historical alert rate", 64.70588235,
                   kind="percent"),
    ])

    comparison = pd.DataFrame([
        {
            "Detector": "Isolation Forest",
            "Validation alerts": "5 / 51",
            "Validation alert rate": "9.80%",
            "Held-out alerts": "33 / 51",
            "Held-out alert rate": "64.71%",
        },
        {
            "Detector": "Rolling deviation (14 days)",
            "Validation alerts": "4 / 51",
            "Validation alert rate": "7.84%",
            "Held-out alerts": "6 / 51",
            "Held-out alert rate": "11.76%",
        },
    ])

    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
    )

    st.warning(
        "The Isolation Forest flagged 64.71% of held-out "
        "historical observations. Operational reliability "
        "has not been established."
    )

    with st.expander("Scientific limitations"):
        st.markdown(
            """
- No verified real-world anomaly labels were available.
- Synthetic validation scenarios are not real incidents.
- Anomaly scores are not probabilities.
- Severity is provisional and does not measure harm.
- Historical alerts are not verified operational incidents.
- The model and decision thresholds remain frozen.
- The application is not production ready.
            """
        )


def render_csv_input(settings, batch=False):
    st.caption(
        "Required columns: request_date,total_requests. "
        "Dates must be unique, ascending and contiguous."
    )

    if batch:
        st.caption(
            f"Provide 29 to "
            f"{28 + settings.maximum_batch_size} daily rows. "
            "Each day after the initial 28-day window "
            "becomes a prediction target."
        )
    else:
        st.caption(
            "Provide exactly 29 rows: 28 historical days "
            "followed by the target observation."
        )

    st.caption(
        f"Maximum upload: {settings.maximum_upload_bytes:,} bytes."
    )

    upload = st.file_uploader(
        "Upload daily observations",
        type=["csv"],
        key=(
            "anomaly_batch_upload"
            if batch else "anomaly_single_upload"
        ),
    )

    if upload is None:
        return None

    series = parse_observation_csv(
        upload.getvalue(),
        settings,
    )

    if batch:
        return build_batch_from_series(series, settings)

    return build_single_from_series(series, settings)


def render_manual_input(settings):
    example = load_anomaly_demonstration(
        "historical",
        settings,
    )

    target_date = st.date_input(
        "Observation date",
        value=pd.Timestamp(example["request_date"]).date(),
        key="anomaly_manual_date",
    )

    count = st.number_input(
        "Observed complaint count",
        min_value=0,
        value=example["total_requests"],
        step=1,
        key="anomaly_manual_count",
    )

    st.caption(
        "Enter the actual complaint counts for each of the "
        "28 preceding days. Dates are derived from the target date."
    )

    history = []

    with st.expander("Enter 28 historical observations", expanded=True):
        columns = st.columns(4)

        for index in range(28):
            day = target_date - timedelta(days=28-index)

            with columns[index % 4]:
                value = st.number_input(
                    day.isoformat(),
                    min_value=0,
                    value=0,
                    step=1,
                    key=f"anomaly_manual_history_{day.isoformat()}",
                )

            history.append({
                "request_date": day.isoformat(),
                "total_requests": int(value),
            })

    confirmed = st.checkbox(
        "I have entered the observed counts for all 28 days.",
        key="anomaly_manual_confirmed",
    )

    if not confirmed:
        return None

    return build_anomaly_payload(
        target_date,
        int(count),
        history,
        settings,
    )


def render_single_input(settings):
    source = st.radio(
        "Observation source",
        SINGLE_SOURCES,
        key="anomaly_single_source",
    )

    if source == SINGLE_SOURCES[0]:
        st.caption(
            "Actual historical complaint counts from the 2025 dataset."
        )

        return load_anomaly_demonstration(
            "historical",
            settings,
        )

    if source == SINGLE_SOURCES[1]:
        st.caption(
            "Illustrative synthetic observations, not a live complaint feed."
        )

        return load_anomaly_demonstration(
            "synthetic",
            settings,
        )

    if source == SINGLE_SOURCES[2]:
        return render_manual_input(settings)

    return render_csv_input(settings)


def render_batch_input(settings):
    source = st.radio(
        "Batch input source",
        BATCH_SOURCES,
        key="anomaly_batch_source",
    )

    if source == BATCH_SOURCES[0]:
        st.caption(
            "One actual historical demonstration and one synthetic "
            "demonstration. These are separate evaluation examples."
        )

        return build_anomaly_batch_payload([
            load_anomaly_demonstration("historical", settings),
            load_anomaly_demonstration("synthetic", settings),
        ], settings)

    return render_csv_input(settings, batch=True)


def render_history(payload):
    st.subheader("Observation and historical context")

    history = pd.DataFrame(payload["history"])
    history["request_date"] = pd.to_datetime(
        history["request_date"]
    )

    target = pd.Timestamp(payload["request_date"])

    render_metric_grid([
        MetricSpec(
            "Observed requests",
            payload["total_requests"],
            kind="integer",
        ),

        MetricSpec(
            "Historical observations",
            len(history),
            kind="integer",
        ),

        MetricSpec(
            "Previous 28-day mean",
            float(history["total_requests"].mean()),
        ),
    ])

    figure = go.Figure()

    figure.add_trace(go.Scatter(
        x=history["request_date"],
        y=history["total_requests"],
        mode="lines+markers",
        name="Historical observations",
    ))

    figure.add_trace(go.Scatter(
        x=[history["request_date"].iloc[-1], target],
        y=[
            history["total_requests"].iloc[-1],
            payload["total_requests"],
        ],
        mode="lines",
        line={"dash": "dash"},
        showlegend=False,
    ))

    figure.add_trace(go.Scatter(
        x=[target],
        y=[payload["total_requests"]],
        mode="markers",
        marker={"size": 12, "symbol": "diamond"},
        name="Target observation",
    ))

    figure.update_xaxes(title="Observation date")
    figure.update_yaxes(title="Daily complaint count")

    render_chart(
        style_figure(
            figure,
            "Historical context and observed target",
        ),
        key="anomaly_history_chart",
    )

    with st.expander("Inspect historical observations"):
        st.dataframe(
            history,
            hide_index=True,
            width="stretch",
        )


def render_single_prediction(result):
    prediction = result.data

    st.subheader("Anomaly detection result")

    render_feedback(
        "Anomaly response received and validated.",
        level="success",
    )

    if prediction["is_anomaly"]:
        st.warning(
            "The model flagged this observation as anomalous."
        )
    else:
        st.info(
            "The observation was not flagged by the model."
        )

    render_metric_grid([
        MetricSpec(
            "Anomaly score",
            prediction["anomaly_score"],
            decimals=4,
        ),

        MetricSpec(
            "Frozen threshold",
            prediction["threshold"],
            decimals=4,
        ),

        MetricSpec(
            "Threshold margin",
            prediction["threshold_margin"],
            decimals=4,
        ),
    ])

    st.write(
        "Provisional severity:",
        prediction["severity"].capitalize(),
    )

    st.write(
        "Deviation direction:",
        prediction["direction"].replace("_", " "),
    )

    render_metric_grid([
        MetricSpec(
            "Previous 7-day mean",
            prediction["rolling_mean_7"],
        ),

        MetricSpec(
            "Previous 14-day mean",
            prediction["rolling_mean_14"],
        ),

        MetricSpec(
            "Previous 28-day mean",
            prediction["rolling_mean_28"],
        ),

        MetricSpec(
            "28-day standard deviation",
            prediction["rolling_std_28"],
        ),

        MetricSpec(
            "Deviation from 28-day mean",
            prediction["deviation_28"],
        ),

        MetricSpec(
            "Statistical benchmark score",
            prediction["benchmark_score"],
            decimals=4,
        ),
    ])

    figure = go.Figure()

    figure.add_trace(go.Bar(
        x=[prediction["anomaly_score"]],
        y=["Observed score"],
        orientation="h",
        name="Anomaly score",
    ))

    figure.add_vline(
        x=prediction["threshold"],
        line_dash="dash",
        annotation_text="Frozen threshold",
    )

    figure.update_xaxes(
        title="Isolation Forest score",
        range=[0, 1],
    )

    render_chart(
        style_figure(
            figure,
            "Anomaly score relative to threshold",
            height=260,
        ),
        key="anomaly_score_chart",
    )

    st.subheader("Statistical benchmark comparison")

    comparison = pd.DataFrame([
        {
            "Detector": "Isolation Forest",
            "Score": prediction["anomaly_score"],
            "Threshold": prediction["threshold"],
            "Flagged": prediction["is_anomaly"],
        },
        {
            "Detector": "Rolling deviation (14 days)",
            "Score": prediction["benchmark_score"],
            "Threshold": prediction["benchmark_threshold"],
            "Flagged": prediction["benchmark_is_anomaly"],
        },
    ])

    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
    )

    if prediction["is_anomaly"] != prediction["benchmark_is_anomaly"]:
        st.info(
            "The detectors disagree on this observation. "
            "Neither classification is verified ground truth."
        )

    st.caption(
        "The two detectors use different score scales."
    )

    st.caption(
        f"Model artifact version: {prediction['artifact_version']}"
    )

    if result.request_id:
        st.caption(f"Request ID: {result.request_id}")

    st.warning(
        "Research model only. Held-out historical alert rate "
        "was 64.71%. Alerts and severity are not verified "
        "operational anomalies or measures of harm."
    )

    st.caption(
        "Results apply to this submission only. "
        "Changing inputs requires a new prediction."
    )


def render_batch_preview(payload):
    st.subheader("Batch observations")

    records = payload["records"]

    st.metric("Validated batch records", len(records))

    preview = pd.DataFrame([
        {
            "Record": index,
            "Observation date": record["request_date"],
            "Observed requests": record["total_requests"],
            "History start": record["history"][0]["request_date"],
            "History end": record["history"][-1]["request_date"],
        }
        for index, record in enumerate(records, start=1)
    ])

    st.dataframe(
        preview,
        hide_index=True,
        width="stretch",
    )


def render_batch_predictions(result):
    predictions = result.data["predictions"]

    st.subheader("Batch anomaly results")

    render_feedback(
        "Batch anomaly response received and validated.",
        level="success",
    )

    alerts = sum(
        prediction["is_anomaly"]
        for prediction in predictions
    )

    disagreements = sum(
        prediction["is_anomaly"]
        != prediction["benchmark_is_anomaly"]
        for prediction in predictions
    )

    render_metric_grid([
        MetricSpec("Evaluated observations", len(predictions),
                   kind="integer"),

        MetricSpec("Flagged observations", alerts,
                   kind="integer"),

        MetricSpec("Detector disagreements", disagreements,
                   kind="integer"),
    ])

    table = pd.DataFrame([
        {
            "Record": index,
            "Observation date": item["request_date"],
            "Observed requests": item["total_requests"],
            "Anomaly score": item["anomaly_score"],
            "Threshold": item["threshold"],
            "Flagged": item["is_anomaly"],
            "Provisional severity": item["severity"],
            "Direction": item["direction"],
            "Benchmark flagged": item["benchmark_is_anomaly"],
            "Artifact version": item["artifact_version"],
        }
        for index, item in enumerate(predictions, start=1)
    ])

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
    )

    figure = go.Figure()

    figure.add_trace(go.Bar(
        x=table["Record"].astype(str),
        y=table["Anomaly score"],
        name="Anomaly score",
    ))

    figure.add_hline(
        y=predictions[0]["threshold"],
        line_dash="dash",
        annotation_text="Frozen threshold",
    )

    figure.update_xaxes(
        title="Submitted record",
        type="category",
    )

    figure.update_yaxes(
        title="Isolation Forest score",
        range=[0, 1],
    )

    render_chart(
        style_figure(
            figure,
            "Anomaly scores by submitted record",
        ),
        key="anomaly_batch_score_chart",
    )

    st.caption(
        "Results retain submitted record order. "
        "Batch alert counts are not verified incident counts."
    )

    if result.request_id:
        st.caption(f"Request ID: {result.request_id}")

    st.warning(
        "Research classifications only. Severity is provisional "
        "and does not measure operational harm."
    )

    st.caption(
        "Changing inputs requires a new submission."
    )


def render():
    settings = get_frontend_settings()

    render_page_header(
        "Anomaly Detection",
        "Evaluate observed daily NYC 311 complaint volumes "
        "against their preceding 28 days of historical context.",
    )

    render_research_warning()

    st.info(
        "This page evaluates observed counts. It does not "
        "forecast future complaints or verify real-world incidents."
    )

    mode = st.radio(
        "Detection mode",
        INPUT_MODES,
        key="anomaly_input_mode",
    )

    payload = None

    try:
        if mode == INPUT_MODES[0]:
            payload = render_single_input(settings)
        else:
            payload = render_batch_input(settings)

    except ValueError as error:
        render_feedback(str(error), level="error")

    if payload is None:
        st.info("Provide valid observations to continue.")

    else:
        if mode == INPUT_MODES[0]:
            render_history(payload)
        else:
            render_batch_preview(payload)

        submitted = st.button(
            "Evaluate anomaly",
            key="anomaly_submit",
            type="primary",
        )

        if submitted:
            try:
                with st.spinner("Evaluating observations..."):
                    if mode == INPUT_MODES[0]:
                        result = request_anomaly(payload, settings)
                        render_single_prediction(result)
                    else:
                        result = request_anomaly_batch(payload, settings)
                        render_batch_predictions(result)

            except FrontendAPIError as error:
                render_api_error(error)

            except (ValueError, RuntimeError):
                render_feedback(
                    "Anomaly results could not be validated. "
                    "No prediction is displayed.",
                    level="error",
                )

    render_model_context()
