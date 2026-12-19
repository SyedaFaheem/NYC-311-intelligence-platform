"""Reusable Plotly figure construction and rendering."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pandas.api.types import (
    is_numeric_dtype,
    is_bool_dtype
)


CHART_COLOR = "#2563EB"


def validate_chart_data(
    data: pd.DataFrame,
    required_columns,
    numeric_columns=()
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Chart data must be a DataFrame.")

    if data.empty:
        raise ValueError("Chart data cannot be empty.")

    if not data.columns.is_unique:
        raise ValueError("Chart columns must be unique.")

    missing = set(required_columns) - set(data.columns)

    if missing:
        raise ValueError("Required chart columns are missing.")

    for column in required_columns:
        if data[column].isna().any():
            raise ValueError("Chart data contains missing values.")

    for column in numeric_columns:
        if (
            not is_numeric_dtype(data[column])
            or is_bool_dtype(data[column])
        ):
            raise ValueError("Chart values must be numeric.")

        values = data[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Chart values must be finite.")

    return data.copy()


def style_figure(
    figure: go.Figure,
    title: str,
    height: int = 400
) -> go.Figure:
    if not isinstance(figure, go.Figure):
        raise TypeError("Expected a Plotly figure.")

    if type(height) is not int or not 200 <= height <= 1000:
        raise ValueError("Invalid chart height.")

    figure.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        margin=dict(l=30, r=20, t=60, b=30),
        hoverlabel=dict(namelength=-1),
        font=dict(size=13)
    )

    return figure


def build_time_series(
    data: pd.DataFrame,
    date_column: str,
    value_column: str,
    title: str
) -> go.Figure:
    frame = validate_chart_data(
        data,
        [date_column, value_column],
        [value_column]
    )

    frame[date_column] = pd.to_datetime(
        frame[date_column],
        errors="raise"
    )

    if frame[date_column].isna().any():
        raise ValueError("Invalid chart dates.")

    if frame[date_column].duplicated().any():
        raise ValueError("Time series dates must be unique.")

    frame = frame.sort_values(date_column)

    figure = px.line(
        frame,
        x=date_column,
        y=value_column,
        color_discrete_sequence=[CHART_COLOR]
    )

    return style_figure(figure, title)


def build_bar_chart(
    data: pd.DataFrame,
    category_column: str,
    value_column: str,
    title: str,
    top_n: int = 10
) -> go.Figure:
    if type(top_n) is not int or not 1 <= top_n <= 100:
        raise ValueError("Invalid category limit.")

    frame = validate_chart_data(
        data,
        [category_column, value_column],
        [value_column]
    )

    if frame[category_column].duplicated().any():
        raise ValueError("Chart categories must be unique.")

    frame = (
        frame.sort_values(
            value_column,
            ascending=False
        )
        .head(top_n)
        .sort_values(value_column)
    )

    figure = px.bar(
        frame,
        x=value_column,
        y=category_column,
        orientation="h",
        color_discrete_sequence=[CHART_COLOR]
    )

    return style_figure(figure, title)


def build_histogram(
    data: pd.DataFrame,
    value_column: str,
    title: str,
    bins: int = 30
) -> go.Figure:
    if type(bins) is not int or not 1 <= bins <= 200:
        raise ValueError("Invalid histogram bin count.")

    frame = validate_chart_data(
        data,
        [value_column],
        [value_column]
    )

    figure = px.histogram(
        frame,
        x=value_column,
        nbins=bins,
        color_discrete_sequence=[CHART_COLOR]
    )

    return style_figure(figure, title)


def render_chart(
    figure: go.Figure,
    key: str
) -> None:
    if not isinstance(figure, go.Figure):
        raise TypeError("Expected a Plotly figure.")

    if not isinstance(key, str) or not key.strip():
        raise ValueError("Chart key is required.")

    st.plotly_chart(
        figure,
        width="stretch",
        key=key,
        config={"displaylogo": False}
    )
