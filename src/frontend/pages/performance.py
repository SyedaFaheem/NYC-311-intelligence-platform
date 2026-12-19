"""Historical model performance dashboard."""

import pandas as pd
import streamlit as st

from src.frontend.components.layout import (
    render_page_header,
    render_research_warning,
)

from src.frontend.components.metrics import (
    MetricSpec,
    render_metric_grid,
)

from src.frontend.components.charts import render_chart

from src.frontend.components.performance_charts import (
    RESOLUTION_METRICS,
    build_forecast_mae_chart,
    build_resolution_metric_chart,
    build_duration_error_chart,
    build_anomaly_synthetic_chart,
    build_anomaly_alert_chart,
)

from src.frontend.services.performance_service import (
    PerformanceEvidenceError,
    load_performance_evidence,
    forecast_comparison,
    resolution_comparison,
    anomaly_comparison,
    evaluation_inventory,
    performance_summary,
    percentage_change,
)


PERFORMANCE_VIEWS = (
    "All models",
    "Demand forecasting",
    "Resolution prediction",
    "Anomaly detection",
)


def render_limitations(section):
    with st.expander("Scientific limitations"):
        for limitation in section["limitations"]:
            st.markdown(f"- {limitation}")


def render_overview(data):
    summary = performance_summary(data)

    st.subheader("Historical performance overview")

    render_metric_grid([
        MetricSpec(
            "Forecast MAE (requests)",
            summary["forecast_mae"]
        ),
        MetricSpec(
            "Default resolution MAE (hours)",
            summary["resolution_default_mae"]
        ),
        MetricSpec(
            "Anomaly held-out alert rate (%)",
            summary["anomaly_held_out_alert_rate_percent"]
        ),
    ])

    st.caption(
        "These metrics measure different tasks and cannot "
        "be combined into a single accuracy ranking."
    )

    st.subheader("Historical evaluation periods")

    st.dataframe(
        evaluation_inventory(data),
        hide_index=True,
        width="stretch",
    )


def render_forecasting(data):
    section = data["forecasting"]
    metrics = section["metrics"]

    st.subheader("Demand forecasting performance")

    render_metric_grid([
        MetricSpec("MAE (requests)", metrics["mae"]),
        MetricSpec("RMSE (requests)", metrics["rmse"]),
        MetricSpec("MAPE (%)", metrics["mape_percent"]),
    ])

    st.caption(
        f"Held-out period: {section['evaluation_start']} to "
        f"{section['evaluation_end']}. "
        f"{section['evaluation_observations']} daily observations."
    )

    render_chart(
        build_forecast_mae_chart(data),
        key="performance_forecast_mae_chart"
    )

    table = forecast_comparison(data).rename(columns={
        "model": "Model",
        "mae": "MAE (requests)",
    })

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
    )

    improvement = -percentage_change(
        metrics["mae"],
        section["baseline_mae"]["naive"]
    )

    gap = metrics["mae"] - section["train_mae"]

    render_metric_grid([
        MetricSpec(
            "MAE improvement vs naive (%)",
            improvement
        ),
        MetricSpec(
            "Training MAE (requests)",
            section["train_mae"]
        ),
        MetricSpec(
            "Generalization gap (requests)",
            gap
        ),
    ])

    st.info(
        "Evaluation represents rolling one-day-ahead forecasts "
        "using observed prior-day demand, not a continuous "
        "multi-day forecast."
    )

    render_limitations(section)


def render_resolution(data):
    section = data["resolution"]
    estimators = section["estimators"]

    st.subheader("Resolution prediction performance")

    render_metric_grid([
        MetricSpec(
            "Complaint median MAE (hours)",
            estimators["complaint_median"]["mae"]
        ),
        MetricSpec(
            "XGBoost MAE (hours)",
            estimators["xgboost"]["mae"]
        ),
        MetricSpec(
            "Held-out requests",
            section["evaluation_observations"],
            kind="integer",
            decimals=0
        ),
    ])

    st.caption(
        f"Requests created from {section['evaluation_start']} "
        f"to {section['evaluation_end']} with eligible "
        "observed closure durations."
    )

    metric = st.selectbox(
        "Resolution comparison metric",
        options=list(RESOLUTION_METRICS),
        format_func=lambda value: RESOLUTION_METRICS[value][0],
        key="performance_resolution_metric",
    )

    render_chart(
        build_resolution_metric_chart(data, metric),
        key="performance_resolution_metric_chart"
    )

    table = resolution_comparison(data).rename(columns={
        "estimator": "Estimator",
        "mae": "MAE (hours)",
        "rmse": "RMSE (hours)",
        "r2": "R-squared",
        "median_absolute_error": "Median absolute error (hours)",
        "bias": "Mean signed bias (hours)",
        "rmsle": "RMSLE",
    })

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
    )

    change = percentage_change(
        estimators["xgboost"]["mae"],
        estimators["complaint_median"]["mae"]
    )

    st.metric(
        "XGBoost MAE change vs complaint median",
        f"{change:.2f}%"
    )

    st.warning(
        "Complaint median is the default because it achieved "
        "lower held-out MAE. This decision was made after "
        "held-out evaluation and requires independent "
        "future confirmation."
    )

    st.subheader("Long-duration error concentration")

    render_chart(
        build_duration_error_chart(data),
        key="performance_resolution_duration_chart"
    )

    st.caption(
        "Duration groups overlap. The over-90-days group "
        "is included in the over-7-days group."
    )

    st.warning(
        "Both estimators substantially underestimate "
        "long-duration requests. Administrative closure "
        "is not necessarily physical resolution."
    )

    render_limitations(section)


def render_anomaly(data):
    section = data["anomaly"]
    metrics = section["synthetic_validation"]

    st.subheader("Anomaly detection performance")

    render_metric_grid([
        MetricSpec(
            "Synthetic validation F1",
            metrics["f1"],
            decimals=4
        ),
        MetricSpec(
            "Synthetic validation ROC-AUC",
            metrics["roc_auc"],
            decimals=4
        ),
        MetricSpec(
            "Held-out alert rate (%)",
            performance_summary(data)[
                "anomaly_held_out_alert_rate_percent"
            ]
        ),
    ])

    st.caption(
        "Synthetic classification metrics are not "
        "verified real-world detection accuracy."
    )

    render_chart(
        build_anomaly_synthetic_chart(data),
        key="performance_anomaly_synthetic_chart"
    )

    st.dataframe(
        pd.DataFrame([
            {"Metric": name, "Value": value}
            for name, value in metrics.items()
        ]),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Historical alert behavior")

    render_chart(
        build_anomaly_alert_chart(data),
        key="performance_anomaly_alert_chart"
    )

    table = anomaly_comparison(data).rename(columns={
        "detector": "Detector",
        "validation_alerts": "Validation alerts",
        "validation_observations": "Validation observations",
        "held_out_alerts": "Held-out alerts",
        "held_out_observations": "Held-out observations",
        "validation_alert_rate_percent": "Validation alert rate (%)",
        "held_out_alert_rate_percent": "Held-out alert rate (%)",
    })

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
    )

    st.subheader("Frozen detection thresholds")

    st.dataframe(
        pd.DataFrame([
            {"Threshold": name, "Value": value}
            for name, value in section["thresholds"].items()
        ]),
        hide_index=True,
        width="stretch",
    )

    st.warning(
        "The Isolation Forest flagged 64.71% of held-out "
        "historical observations. Alert rate is not a "
        "false-positive rate. Operational reliability "
        "has not been established."
    )

    render_limitations(section)


def render_metric_definitions():
    with st.expander("Metric definitions and interpretation"):
        definitions = [
            ("MAE", "Mean absolute prediction error."),
            ("RMSE", "Root mean squared prediction error."),
            ("MAPE", "Mean absolute percentage error."),
            ("R-squared", "Variance-relative regression performance; may be negative."),
            ("Median absolute error", "Median magnitude of prediction errors."),
            ("Signed bias", "Mean predicted minus actual value."),
            ("RMSLE", "Root mean squared logarithmic error."),
            ("Precision", "Fraction of predicted positives that are positive in the labeled evaluation."),
            ("Recall", "Fraction of labeled positives detected."),
            ("F1", "Harmonic mean of precision and recall."),
            ("Average precision", "Summary of precision-recall performance across thresholds."),
            ("ROC-AUC", "Ranking discrimination across classification thresholds."),
            ("Historical alert rate", "Fraction of historical observations flagged."),
        ]

        st.dataframe(
            pd.DataFrame(
                definitions,
                columns=["Metric", "Interpretation"]
            ),
            hide_index=True,
            width="stretch",
        )


def render_evidence_context(data):
    with st.expander("Evaluation evidence and provenance"):
        st.write(
            "Evidence schema version:",
            data["schema_version"]
        )

        st.write(
            "Evidence type:",
            data["evidence_type"]
        )

        st.write(
            "Historical data year:",
            data["historical_data_year"]
        )

        st.write(
            data["provenance"]["description"]
        )

        if not data["independent_source_reconciliation_complete"]:
            st.info(
                "This curated snapshot preserves established "
                "historical results. Independent reconciliation "
                "against all original evaluation reports is pending."
            )

        st.caption(
            "No new predictions, model fitting or held-out "
            "evaluation are performed by this page."
        )


def render():
    render_page_header(
        "Model Performance",
        "Review historical evaluation evidence for all three "
        "NYC 311 modeling systems."
    )

    render_research_warning()

    try:
        data = load_performance_evidence()
    except PerformanceEvidenceError:
        st.error(
            "Historical performance evidence is unavailable "
            "or invalid. Performance results were suppressed."
        )
        return

    view = st.radio(
        "Performance view",
        PERFORMANCE_VIEWS,
        horizontal=True,
        key="performance_view",
    )

    if view == "All models":
        render_overview(data)
        render_forecasting(data)
        render_resolution(data)
        render_anomaly(data)

    elif view == "Demand forecasting":
        render_forecasting(data)

    elif view == "Resolution prediction":
        render_resolution(data)

    elif view == "Anomaly detection":
        render_anomaly(data)

    render_metric_definitions()
    render_evidence_context(data)

    st.caption(
        "Historical evaluation only. Research use only. "
        "Production ready: No."
    )
