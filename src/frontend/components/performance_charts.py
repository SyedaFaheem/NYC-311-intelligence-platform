"""Historical performance visualization builders."""

import plotly.graph_objects as go

from src.frontend.components.charts import style_figure
from src.frontend.services.performance_service import (
    forecast_comparison,
    resolution_comparison,
    anomaly_comparison,
)


RESOLUTION_METRICS = {
    "mae": ("MAE", "Hours"),
    "rmse": ("RMSE", "Hours"),
    "r2": ("R-squared", "R-squared"),
    "median_absolute_error": (
        "Median absolute error", "Hours"
    ),
    "bias": ("Mean signed bias", "Hours"),
    "rmsle": ("RMSLE", "RMSLE"),
}


def build_forecast_mae_chart(data):
    table = forecast_comparison(data)

    figure = go.Figure(go.Bar(
        x=table["model"],
        y=table["mae"],
        text=table["mae"].round(2),
        textposition="auto",
    ))

    figure.update_layout(
        xaxis_title="Forecasting model",
        yaxis_title="MAE (daily requests)",
        showlegend=False,
    )

    figure.update_yaxes(rangemode="tozero")

    return style_figure(
        figure,
        "Held-out forecasting MAE",
        height=400
    )


def build_resolution_metric_chart(data, metric="mae"):
    if metric not in RESOLUTION_METRICS:
        raise ValueError("Unsupported resolution metric.")

    table = resolution_comparison(data)
    label, unit = RESOLUTION_METRICS[metric]

    figure = go.Figure(go.Bar(
        x=table["estimator"],
        y=table[metric],
        text=table[metric].round(4),
        textposition="auto",
    ))

    figure.update_layout(
        xaxis_title="Resolution estimator",
        yaxis_title=unit,
        showlegend=False,
    )

    figure.update_yaxes(rangemode="tozero")

    return style_figure(
        figure,
        f"Held-out resolution {label}",
        height=400
    )


def build_duration_error_chart(data):
    section = data["resolution"]
    duration = section["long_duration"]
    population = section["evaluation_observations"]

    labels = ["Over 7 days", "Over 90 days"]

    population_shares = [
        100 * duration["over_7_days_records"] / population,
        100 * duration["over_90_days_records"] / population,
    ]

    error_shares = [
        duration["over_7_days_error_share_percent"],
        duration["over_90_days_error_share_percent"],
    ]

    figure = go.Figure()

    figure.add_bar(
        name="Share of requests",
        x=labels,
        y=population_shares,
    )

    figure.add_bar(
        name="Share of XGBoost absolute error",
        x=labels,
        y=error_shares,
    )

    figure.update_layout(
        barmode="group",
        xaxis_title="Observed duration group",
        yaxis_title="Percent",
    )

    figure.update_yaxes(range=[0, 100])

    return style_figure(
        figure,
        "Long-duration error concentration",
        height=400
    )


def build_anomaly_synthetic_chart(data):
    metrics = data["anomaly"]["synthetic_validation"]

    labels = [
        "Precision",
        "Recall",
        "F1",
        "Average precision",
        "ROC-AUC",
    ]

    values = [
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["average_precision"],
        metrics["roc_auc"],
    ]

    figure = go.Figure(go.Bar(
        x=labels,
        y=values,
        text=[round(value, 4) for value in values],
        textposition="auto",
    ))

    figure.update_layout(
        xaxis_title="Synthetic evaluation metric",
        yaxis_title="Metric value",
        showlegend=False,
    )

    figure.update_yaxes(range=[0, 1])

    return style_figure(
        figure,
        "Synthetic anomaly validation",
        height=400
    )


def build_anomaly_alert_chart(data):
    table = anomaly_comparison(data)

    figure = go.Figure()

    figure.add_bar(
        name="Validation",
        x=table["detector"],
        y=table["validation_alert_rate_percent"],
    )

    figure.add_bar(
        name="Held-out",
        x=table["detector"],
        y=table["held_out_alert_rate_percent"],
    )

    figure.update_layout(
        barmode="group",
        xaxis_title="Detector",
        yaxis_title="Historical alert rate (%)",
    )

    figure.update_yaxes(range=[0, 100])

    return style_figure(
        figure,
        "Historical alert rate comparison",
        height=400
    )
