
"""Tests for frontend application integration and presentation."""

import ast
import importlib
import json

from unittest.mock import patch

import pandas as pd
import plotly.graph_objects as go
import pytest

from streamlit.testing.v1 import AppTest

from src.frontend.config import get_frontend_settings
from src.frontend.components import presentation


ROOT = get_frontend_settings().project_root
FRONTEND = ROOT / "src/frontend"


@pytest.mark.parametrize(
    "value, expected",
    [
        (3655041, "3,655,041"),
        (0, "0"),
        (1000, "1,000"),
        (None, "Not available"),
        (float("nan"), "Not available"),
        (float("inf"), "Not available"),
        (pd.NA, "Not available"),
        ("invalid", "Not available"),
    ],
)
def test_integer_formatting(value, expected):
    assert presentation.format_integer(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (6.61, "6.61"),
        (0, "0.00"),
        (-1.25, "-1.25"),
        (None, "Not available"),
    ],
)
def test_decimal_formatting(value, expected):
    assert presentation.format_decimal(value) == expected


@pytest.mark.parametrize(
    "value, fraction, expected",
    [
        (98.55, False, "98.55%"),
        (0.9855, True, "98.55%"),
        (0, False, "0.00%"),
        (1, True, "100.00%"),
        (None, False, "Not available"),
    ],
)
def test_percentage_formatting(value, fraction, expected):
    assert presentation.format_percentage(
        value,
        fraction=fraction,
    ) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (6.61, "6.61 hrs"),
        (0, "0.00 hrs"),
        (None, "Not available"),
    ],
)
def test_duration_formatting(value, expected):
    assert presentation.format_hours(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ("NYPD", "NYPD"),
        ("", "Not available"),
        ("   ", "Not available"),
        (None, "Not available"),
    ],
)
def test_optional_text(value, expected):
    assert presentation.format_optional_text(value) == expected


def test_chart_data_preservation():
    figure = go.Figure(
        data=[
            go.Bar(
                x=["January", "February"],
                y=[348180, 255364],
                name="Requests",
            )
        ]
    )

    before = json.loads(figure.to_json())["data"]

    styled = presentation.style_plotly_figure(figure)

    after = json.loads(styled.to_json())["data"]

    assert before == after


def test_chart_layout():
    figure = presentation.style_plotly_figure(
        go.Figure()
    )

    assert figure.layout.font.size == 13
    assert figure.layout.title.font.size == 18


def discover_page_modules():
    modules = []

    for path in sorted(
        (FRONTEND / "pages").glob("*.py")
    ):
        tree = ast.parse(
            path.read_text(encoding="utf-8")
        )

        if any(
            isinstance(node, ast.FunctionDef)
            and node.name == "render"
            for node in tree.body
        ):
            modules.append(
                ".".join(
                    path.relative_to(ROOT)
                    .with_suffix("").parts
                )
            )

    return modules


PAGE_MODULES = discover_page_modules()


def test_six_functional_pages():
    assert len(PAGE_MODULES) == 6


@pytest.mark.parametrize("module_name", PAGE_MODULES)
def test_page_render_interface(module_name):
    module = importlib.import_module(module_name)

    assert callable(
        getattr(module, "render", None)
    )


def test_frontend_source_syntax():
    for path in FRONTEND.rglob("*.py"):
        ast.parse(
            path.read_text(encoding="utf-8")
        )


def test_application_entry_point():
    assert (FRONTEND / "app.py").is_file()


def test_settings_interface():
    settings = get_frontend_settings()

    assert settings.project_name
    assert settings.project_root.is_dir()


def test_system_status_no_automatic_requests():
    with patch(
        "src.frontend.pages.system_status.collect_system_status"
    ) as collect, patch(
        "src.frontend.pages.system_status.request_model_metadata"
    ) as metadata:

        at = AppTest.from_string(
            "from src.frontend.pages.system_status "
            "import render\nrender()",
            default_timeout=120,
        ).run(timeout=120)

        assert len(at.exception) == 0
        assert collect.call_count == 0
        assert metadata.call_count == 0


def test_system_status_refresh_preserved():
    at = AppTest.from_string(
        "from src.frontend.pages.system_status "
        "import render\nrender()",
        default_timeout=120,
    ).run(timeout=120)

    assert len(at.exception) == 0

    assert any(
        button.key == "status_refresh"
        for button in at.button
    )
