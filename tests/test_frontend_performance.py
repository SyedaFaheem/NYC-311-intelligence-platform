"""Automated tests for the model performance dashboard."""

from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go
import pytest

from streamlit.testing.v1 import AppTest

from src.frontend.services import performance_service as service
from src.frontend.components import performance_charts as charts


@pytest.fixture
def evidence():
    return service.load_performance_evidence()


@pytest.mark.parametrize("value", [0, 1, -1, 1.25])
def test_finite_number(value):
    assert service.finite_number(value) == float(value)


@pytest.mark.parametrize(
    "value",
    [True, False, None, "1", float("nan"), float("inf"), -float("inf")]
)
def test_invalid_number(value):
    with pytest.raises(service.PerformanceEvidenceError):
        service.finite_number(value)


@pytest.mark.parametrize(
    "value,minimum,maximum",
    [(-1, 0, None), (2, None, 1), (101, 0, 100)]
)
def test_invalid_number_range(value, minimum, maximum):
    with pytest.raises(service.PerformanceEvidenceError):
        service.finite_number(value, minimum, maximum)


@pytest.mark.parametrize(
    "candidate,reference,expected",
    [
        (80, 100, -20),
        (120, 100, 20),
        (100, 100, 0),
        (0, 100, -100),
    ]
)
def test_percentage_change(candidate, reference, expected):
    assert service.percentage_change(
        candidate, reference
    ) == pytest.approx(expected)


def test_zero_reference():
    assert service.percentage_change(10, 0) is None


@pytest.mark.parametrize(
    "alerts,observations,expected",
    [(0, 51, 0), (51, 51, 100), (33, 51, 64.70588235294117)]
)
def test_alert_rate(alerts, observations, expected):
    assert service.alert_rate(
        alerts, observations
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "alerts,observations",
    [
        (-1, 51),
        (52, 51),
        (1, 0),
        (1, -1),
        (True, 51),
        (1.0, 51),
        (1, 51.0),
    ]
)
def test_invalid_alert_rate(alerts, observations):
    with pytest.raises(service.PerformanceEvidenceError):
        service.alert_rate(alerts, observations)


def test_load_evidence(evidence):
    assert evidence["schema_version"] == "1.0.0"
    assert evidence["production_ready"] is False


def test_evidence_not_mutated(evidence):
    original = deepcopy(evidence)

    service.validate_evidence(evidence)
    service.forecast_comparison(evidence)
    service.resolution_comparison(evidence)
    service.anomaly_comparison(evidence)
    service.performance_summary(evidence)

    assert evidence == original


def test_missing_evidence(tmp_path):
    with pytest.raises(service.PerformanceEvidenceError):
        service.load_performance_evidence(
            tmp_path / "missing.json"
        )


@pytest.mark.parametrize(
    "content",
    ["", "{", "null", "[]", "{}"]
)
def test_invalid_evidence_file(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(service.PerformanceEvidenceError):
        service.load_performance_evidence(path)


def test_valid_evidence_file(tmp_path, evidence):
    path = tmp_path / "valid.json"

    path.write_text(
        json.dumps(evidence),
        encoding="utf-8"
    )

    assert service.load_performance_evidence(path) == evidence


@pytest.mark.parametrize(
    "keys,value",
    [
        (("schema_version",), "2.0.0"),
        (("production_ready",), True),
        (("historical_data_year",), 2024),
        (("evidence_type",), "live_evaluation"),
        (("provenance", "new_evaluation_performed"), True),
        (("forecasting", "forecast_horizon_days"), 7),
        (("forecasting", "evaluation_observations"), 50),
        (("forecasting", "evaluation_method"), "multi_day"),
        (("forecasting", "evaluation_start"), "2026-01-01"),
        (("forecasting", "metrics", "mae"), -1),
        (("forecasting", "metrics", "rmse"), 1),
        (("forecasting", "metrics", "mape_percent"), float("nan")),
        (("forecasting", "limitations"), []),
        (("resolution", "default_estimator"), "xgboost"),
        (("resolution", "selection_after_test"), False),
        (("resolution", "target"), "physical_resolution"),
        (("resolution", "estimators", "xgboost", "r2"), 1.1),
        (("resolution", "estimators", "xgboost", "bias"), -10000),
        (("resolution", "estimators", "xgboost", "rmse"), 1),
        (("resolution", "long_duration", "over_90_days_records"), 1000000),
        (("resolution", "long_duration", "over_7_days_error_share_percent"), 101),
        (("anomaly", "verified_real_world_labels"), True),
        (("anomaly", "severity_provisional"), False),
        (("anomaly", "history_days"), 7),
        (("anomaly", "thresholds", "anomaly"), 0.4),
        (("anomaly", "thresholds", "medium"), 0.9),
        (("anomaly", "thresholds", "benchmark"), 3),
        (("anomaly", "synthetic_validation", "f1"), 1.1),
        (("anomaly", "historical_alerts", "isolation_forest", "held_out_alerts"), 52),
        (("anomaly", "historical_alerts", "isolation_forest", "held_out_observations"), 52),
    ]
)
def test_invalid_evidence_values(evidence, keys, value):
    modified = deepcopy(evidence)
    target = modified

    for key in keys[:-1]:
        target = target[key]

    target[keys[-1]] = value

    with pytest.raises(service.PerformanceEvidenceError):
        service.validate_evidence(modified)


@pytest.mark.parametrize(
    "key",
    ["forecasting", "resolution", "anomaly", "provenance"]
)
def test_missing_evidence_section(evidence, key):
    modified = deepcopy(evidence)
    del modified[key]

    with pytest.raises(service.PerformanceEvidenceError):
        service.validate_evidence(modified)


def test_forecast_comparison(evidence):
    table = service.forecast_comparison(evidence)

    assert len(table) == 3
    assert table["model"].tolist() == [
        "XGBoost", "Naive", "Seasonal naive"
    ]
    assert table["mae"].tolist() == pytest.approx([
        1173.0607, 1239.8627, 1666.7255
    ])


def test_resolution_comparison(evidence):
    table = service.resolution_comparison(evidence)

    assert len(table) == 2
    assert table["mae"].tolist() == pytest.approx([
        163.8240, 180.2184
    ])
    assert table["bias"].lt(0).all()


def test_anomaly_comparison(evidence):
    table = service.anomaly_comparison(evidence)

    assert table["validation_alerts"].tolist() == [5, 4]
    assert table["held_out_alerts"].tolist() == [33, 6]

    assert table["held_out_alert_rate_percent"].tolist() == (
        pytest.approx([100 * 33 / 51, 100 * 6 / 51])
    )


def test_evaluation_inventory(evidence):
    table = service.evaluation_inventory(evidence)

    assert table["observations"].tolist() == [
        51, 627209, 51
    ]
    assert table["observation_unit"].tolist() == [
        "days", "requests", "days"
    ]
    assert not table["production_ready"].any()


def test_performance_summary(evidence):
    summary = service.performance_summary(evidence)

    assert round(
        summary["forecast_naive_improvement_percent"], 2
    ) == 5.39

    assert round(
        summary["resolution_xgboost_mae_change_percent"], 2
    ) == 10.01

    assert round(
        summary["anomaly_held_out_alert_rate_percent"], 2
    ) == 64.71

    assert summary["production_ready"] is False


@pytest.mark.parametrize(
    "builder",
    [
        charts.build_forecast_mae_chart,
        charts.build_resolution_metric_chart,
        charts.build_duration_error_chart,
        charts.build_anomaly_synthetic_chart,
        charts.build_anomaly_alert_chart,
    ]
)
def test_chart_builders(evidence, builder):
    figure = builder(evidence)

    assert isinstance(figure, go.Figure)
    assert len(figure.data) > 0
    assert figure.layout.title.text
    assert figure.layout.yaxis.title.text


@pytest.mark.parametrize(
    "metric",
    list(charts.RESOLUTION_METRICS)
)
def test_resolution_metric_chart(evidence, metric):
    figure = charts.build_resolution_metric_chart(
        evidence, metric
    )

    expected = service.resolution_comparison(evidence)[metric]

    assert np.allclose(
        list(figure.data[0].y),
        expected
    )


def test_invalid_chart_metric(evidence):
    with pytest.raises(ValueError):
        charts.build_resolution_metric_chart(
            evidence, "accuracy"
        )


def test_forecast_chart_parity(evidence):
    figure = charts.build_forecast_mae_chart(evidence)

    assert np.allclose(
        list(figure.data[0].y),
        service.forecast_comparison(evidence)["mae"]
    )


def test_anomaly_chart_parity(evidence):
    figure = charts.build_anomaly_alert_chart(evidence)
    table = service.anomaly_comparison(evidence)

    assert np.allclose(
        list(figure.data[0].y),
        table["validation_alert_rate_percent"]
    )

    assert np.allclose(
        list(figure.data[1].y),
        table["held_out_alert_rate_percent"]
    )


def test_duration_chart(evidence):
    figure = charts.build_duration_error_chart(evidence)

    assert len(figure.data) == 2
    assert list(figure.data[1].y) == pytest.approx([
        93.5819, 57.4363
    ])


def new_app():
    return AppTest.from_string(
        "from src.frontend.pages.performance import render\n"
        "render()",
        default_timeout=120
    ).run(timeout=120)


def test_initial_render():
    app = new_app()

    assert len(app.exception) == 0
    assert len(app.error) == 0
    assert len(app.radio) == 1
    assert app.radio[0].value == "All models"
    assert len(app.radio[0].options) == 4


@pytest.mark.parametrize(
    "view,header",
    [
        ("Demand forecasting", "Demand forecasting performance"),
        ("Resolution prediction", "Resolution prediction performance"),
        ("Anomaly detection", "Anomaly detection performance"),
    ]
)
def test_model_view(view, header):
    app = new_app()

    app.radio[0].set_value(view).run(timeout=120)

    assert len(app.exception) == 0
    assert header in {
        item.value for item in app.subheader
    }


@pytest.mark.parametrize(
    "metric",
    list(charts.RESOLUTION_METRICS)
)
def test_metric_selection(metric):
    app = new_app()

    app.radio[0].set_value(
        "Resolution prediction"
    ).run(timeout=120)

    assert len(app.selectbox) == 1

    app.selectbox[0].set_value(metric).run(timeout=120)

    assert app.selectbox[0].value == metric
    assert len(app.exception) == 0


def test_missing_evidence_feedback():
    with patch(
        "src.frontend.pages.performance.load_performance_evidence",
        side_effect=service.PerformanceEvidenceError(
            "Controlled evidence failure"
        )
    ):
        app = new_app()

    assert len(app.error) == 1
    assert len(app.exception) == 0
    assert len(app.metric) == 0
    assert len(app.radio) == 0
