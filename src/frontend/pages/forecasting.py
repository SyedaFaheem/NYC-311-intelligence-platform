"""Interactive one-day-ahead NYC 311 demand forecasting."""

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

from src.frontend.components.charts import (
    build_time_series,
    render_chart,
)

from src.frontend.components.feedback import (
    render_api_error,
    render_empty_state,
    render_feedback,
)

from src.frontend.services.forecast_service import (
    load_demonstration,
    parse_history_csv,
    request_forecast,
    summarize_history,
    forecast_comparison,
)


INPUT_MODES = (
    "Actual historical demonstration",
    "Synthetic demonstration",
    "Upload CSV",
)


def render_model_context():
    st.subheader("Historical model performance")

    render_metric_grid([
        MetricSpec("Test MAE (requests)", 1173.0607),
        MetricSpec("Test RMSE (requests)", 1567.075),
        MetricSpec("Test MAPE", 11.6959, "percent"),
    ])

    st.caption(
        "Held-out evaluation: November 11 to December 31, 2025. "
        "51 rolling one-day-ahead predictions."
    )

    st.markdown(
        "The model improved test MAE by approximately 5.39% "
        "relative to the naive previous-day baseline."
    )

    st.warning(
        "Historical evaluation errors are not prediction-specific "
        "confidence intervals. Future demand may differ substantially "
        "from the forecast. Multi-day forecasting is unsupported."
    )


def render_history(payload):
    history = pd.DataFrame(payload["historical_daily_counts"])
    summary = summarize_history(payload)

    st.subheader("Historical demand input")

    render_metric_grid([
        MetricSpec(
            "History days",
            summary["history_days"],
            "integer",
        ),
        MetricSpec(
            "Last observed requests",
            summary["last_observed_requests"],
            "integer",
        ),
        MetricSpec(
            "Previous 7-day mean",
            summary["mean_last_7_days"],
        ),
    ])

    st.caption(
        f"History: {summary['history_start']} to "
        f"{summary['history_end']}"
    )

    st.write(f"Forecast date: {payload['forecast_date']}")
    st.caption("Forecast horizon: one day")

    figure = build_time_series(
        history,
        "request_date",
        "total_requests",
        "Historical daily request volume",
    )

    figure.update_yaxes(title="Daily requests")
    figure.update_xaxes(title="Observation date")

    render_chart(figure, key="forecast_history_chart")

    with st.expander("Inspect submitted historical observations"):
        st.dataframe(
            history,
            width="stretch",
            hide_index=True,
        )


def render_prediction(payload, result):
    data = result.data
    prediction = data["predicted_daily_requests"]
    summary = summarize_history(payload)

    st.subheader("Forecast result")

    render_feedback(
        "Forecast response received and validated.",
        "success",
    )

    render_metric_grid([
        MetricSpec(
            "Predicted daily requests",
            round(prediction),
            "integer",
        ),
        MetricSpec(
            "Model estimate (unrounded)",
            prediction,
        ),
        MetricSpec(
            "Change from last observation",
            forecast_comparison(
                prediction,
                summary["last_observed_requests"],
            ),
            "percent",
        ),
    ])

    st.write(f"Forecast date: {data['forecast_date']}")
    st.caption(
        f"Model artifact version: {data['artifact_version']} "
        "| Forecast horizon: one day"
    )

    history = pd.DataFrame(payload["historical_daily_counts"])

    figure = build_time_series(
        history,
        "request_date",
        "total_requests",
        "Historical observations and one-day-ahead forecast",
    )

    figure.update_traces(
        name="Historical observations",
        showlegend=True,
    )

    figure.add_trace(
        go.Scatter(
            x=[
                summary["history_end"],
                data["forecast_date"],
            ],
            y=[
                summary["last_observed_requests"],
                prediction,
            ],
            mode="lines+markers",
            name="One-day-ahead forecast",
            line={"color": "#D97706", "dash": "dash"},
            marker={"size": 9},
        )
    )

    figure.update_yaxes(title="Daily requests")
    figure.update_xaxes(title="Date")

    render_chart(figure, key="forecast_prediction_chart")

    st.caption(
        "The dashed segment connects the final observation "
        "to the forecast. It is not an observed future trend."
    )

    if result.request_id:
        st.caption(f"Request ID: {result.request_id}")

    st.warning(
        "Experimental one-day-ahead demand forecast. "
        "Not a guaranteed future request count."
    )

    st.caption(
        "Prediction is displayed for this submission only. "
        "Changing inputs requires a new prediction."
    )


def render() -> None:
    settings = get_frontend_settings()

    render_page_header(
        "Demand Forecasting",
        "Estimate next-day citywide NYC 311 request volume.",
    )

    render_research_warning()

    st.info(
        "Provide at least 28 consecutive completed daily "
        "observations. This page does not retrieve live NYC 311 data."
    )

    mode = st.radio(
        "Historical input source",
        INPUT_MODES,
        key="forecast_input_mode",
    )

    payload = None

    try:
        if mode == INPUT_MODES[0]:
            st.caption(
                "Actual citywide observations from December 4–31, 2025. "
                "This is a historical demonstration, not a current forecast."
            )
            payload = load_demonstration("historical", settings)

        elif mode == INPUT_MODES[1]:
            st.warning(
                "Synthetic demonstration counts. "
                "These are not actual NYC 311 observations."
            )
            payload = load_demonstration("synthetic", settings)

        else:
            st.caption(
                "CSV columns: request_date, total_requests. "
                "Use YYYY-MM-DD dates in ascending consecutive order "
                "and nonnegative whole-number counts."
            )

            uploaded = st.file_uploader(
                "Upload historical daily request counts",
                type=["csv"],
                key="forecast_history_upload",
            )

            if uploaded is not None:
                payload = parse_history_csv(
                    uploaded.getvalue(),
                    settings,
                )

                st.caption(
                    "User-supplied history. Accuracy and completeness "
                    "of the original observations are not independently verified."
                )

    except ValueError as error:
        # Validation errors originate from controlled local validators.
        render_feedback(str(error), "error")

    if payload is None:
        render_empty_state("Provide valid historical input to continue.")
        render_model_context()
        return

    render_history(payload)

    submitted = st.button(
        "Generate one-day-ahead forecast",
        key="forecast_submit",
        type="primary",
    )

    if submitted:
        try:
            with st.spinner("Requesting forecast from the local API..."):
                result = request_forecast(payload, settings)

            render_prediction(payload, result)

        except FrontendAPIError as error:
            render_api_error(error)

        except (ValueError, OSError):
            render_feedback(
                "Forecast could not be completed. "
                "Verify the input and application configuration.",
                "error",
            )

    else:
        render_empty_state(
            "No forecast has been requested for this submission."
        )

    render_model_context()
