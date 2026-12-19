"""Historical NYC 311 aggregate analytics."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd
import streamlit as st

from src.frontend.config import get_frontend_settings


HISTORICAL_YEAR = 2025
MISSING_CATEGORY = "__MISSING__"


@dataclass(frozen=True)
class HistoricalFilters:
    """Validated historical filter selection."""

    month: Optional[int] = None
    borough: Optional[str] = None
    agency: Optional[str] = None
    complaint_type: Optional[str] = None

    def __post_init__(self):
        if self.month is not None:
            if type(self.month) is not int:
                raise ValueError("Month must be an integer.")
            if not 1 <= self.month <= 12:
                raise ValueError("Month must be between 1 and 12.")

        for name in ("borough", "agency", "complaint_type"):
            value = getattr(self, name)

            if value is not None:
                if not isinstance(value, str):
                    raise ValueError("Invalid historical category.")

                if not value.strip() or len(value) > 500:
                    raise ValueError("Invalid historical category.")


CATEGORY_COLUMNS = {
    "borough": "borough",
    "agency": "agency",
    "complaint_type": "complaint_type",
}


def _category_expression(column):
    if column not in CATEGORY_COLUMNS:
        raise ValueError("Unsupported category column.")

    return (
        f"COALESCE(NULLIF(TRIM({column}), ''), "
        f"'{MISSING_CATEGORY}')"
    )


def _source_signature(source):
    path = Path(source)

    if not path.is_file():
        raise FileNotFoundError("Historical dataset is unavailable.")

    stat = path.stat()

    return (
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
    )


def historical_source():
    settings = get_frontend_settings()

    return (
        settings.project_root
        / "data/processed/nyc_311_cleaned.parquet"
    )


def _filter_query(filters):
    if not isinstance(filters, HistoricalFilters):
        raise TypeError("HistoricalFilters is required.")

    conditions = [
        "created_date >= DATE '2025-01-01'",
        "created_date < DATE '2026-01-01'",
    ]

    parameters = []

    if filters.month is not None:
        conditions.append("EXTRACT(MONTH FROM created_date) = ?")
        parameters.append(filters.month)

    for column in CATEGORY_COLUMNS:
        value = getattr(filters, column)

        if value is not None:
            conditions.append(
                f"{_category_expression(column)} = ?"
            )
            parameters.append(value)

    return " AND ".join(conditions), parameters


def _optional_float(value):
    return None if pd.isna(value) else float(value)


def _percentage(numerator, denominator):
    if denominator == 0:
        return None

    return float(numerator / denominator * 100)


def _calculate_kpis(connection):
    row = connection.execute(
        """
        SELECT
            COUNT(*) AS total_requests,
            COUNT(*) FILTER (
                WHERE is_closed
            ) AS closed_requests,
            COUNT(*) FILTER (
                WHERE has_valid_resolution
            ) AS valid_resolution_records,
            AVG(resolution_hours) FILTER (
                WHERE has_valid_resolution
            ) AS average_resolution_hours,
            MEDIAN(resolution_hours) FILTER (
                WHERE has_valid_resolution
            ) AS median_resolution_hours,
            COUNT(DISTINCT complaint_type) AS complaint_categories,
            COUNT(DISTINCT agency) AS agencies,
            COUNT(*) FILTER (
                WHERE has_valid_coordinates
            ) AS valid_coordinate_records,
            COUNT(*) FILTER (
                WHERE is_negative_duration
            ) AS negative_duration_records,
            COUNT(*) FILTER (
                WHERE is_zero_duration
            ) AS zero_duration_records
        FROM filtered_requests
        """
    ).df().iloc[0]

    integer_fields = (
        "total_requests",
        "closed_requests",
        "valid_resolution_records",
        "complaint_categories",
        "agencies",
        "valid_coordinate_records",
        "negative_duration_records",
        "zero_duration_records",
    )

    result = {
        field: int(row[field])
        for field in integer_fields
    }

    total = result["total_requests"]
    closed = result["closed_requests"]
    valid = result["valid_resolution_records"]

    result.update({
        "non_closed_requests": total - closed,
        "closure_rate": _percentage(closed, total),
        "valid_resolution_coverage": _percentage(valid, total),
        "average_resolution_hours": _optional_float(
            row["average_resolution_hours"]
        ),
        "median_resolution_hours": _optional_float(
            row["median_resolution_hours"]
        ),
        "missing_resolution_records": total - valid,
        "invalid_coordinate_records": (
            total - result["valid_coordinate_records"]
        ),
    })

    return result


def _monthly_summary(connection, filters):
    result = connection.execute(
        """
        SELECT
            CAST(
                DATE_TRUNC('month', created_date)
                AS DATE
            ) AS month,
            COUNT(*) AS total_requests,
            COUNT(*) FILTER (
                WHERE is_closed
            ) AS closed_requests
        FROM filtered_requests
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    result["month"] = pd.to_datetime(result["month"])

    months = pd.date_range(
        "2025-01-01",
        periods=12,
        freq="MS",
    )

    if filters.month is not None:
        months = months[months.month == filters.month]

    calendar = pd.DataFrame({"month": months})

    result = calendar.merge(
        result,
        on="month",
        how="left",
        validate="one_to_one",
    )

    for column in ("total_requests", "closed_requests"):
        result[column] = (
            result[column].fillna(0).astype("int64")
        )

    return result


def _category_summary(connection, column):
    expression = _category_expression(column)

    result = connection.execute(
        f"""
        SELECT
            {expression} AS {column},
            COUNT(*) AS total_requests,
            COUNT(*) FILTER (
                WHERE is_closed
            ) AS closed_requests,
            COUNT(*) FILTER (
                WHERE has_valid_resolution
            ) AS valid_resolution_records,
            MEDIAN(resolution_hours) FILTER (
                WHERE has_valid_resolution
            ) AS median_resolution_hours
        FROM filtered_requests
        GROUP BY 1
        ORDER BY total_requests DESC, {column} ASC
        """
    ).df()

    result["non_closed_requests"] = (
        result["total_requests"] - result["closed_requests"]
    )

    result["closure_rate"] = (
        result["closed_requests"]
        / result["total_requests"]
        * 100
    )

    total = int(result["total_requests"].sum())

    result["request_share"] = (
        result["total_requests"] / total * 100
        if total
        else pd.Series(dtype="float64")
    )

    return result


def load_filter_options(source=None):
    """Return available historical categories."""

    source = historical_source() if source is None else Path(source)

    signature = _source_signature(source)

    return _cached_filter_options(*signature)


@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def _cached_filter_options(source, size_bytes, modified_ns):
    options = {"month": list(range(1, 13))}

    with duckdb.connect(":memory:") as connection:
        for column in CATEGORY_COLUMNS:
            expression = _category_expression(column)

            rows = connection.execute(
                f"""
                SELECT DISTINCT {expression} AS category
                FROM read_parquet(?)
                WHERE created_date >= DATE '2025-01-01'
                  AND created_date < DATE '2026-01-01'
                ORDER BY category
                """,
                [source],
            ).fetchall()

            options[column] = [row[0] for row in rows]

    return options


def calculate_overview(source, filters=None):
    """Calculate uncached aggregate summaries."""

    source = Path(source)
    _source_signature(source)

    filters = HistoricalFilters() if filters is None else filters

    where_clause, parameters = _filter_query(filters)

    with duckdb.connect(":memory:") as connection:
        connection.execute(
            f"""
            CREATE TEMP TABLE filtered_requests AS
            SELECT
                created_date,
                agency,
                complaint_type,
                borough,
                is_closed,
                resolution_hours,
                has_valid_resolution,
                has_valid_coordinates,
                is_negative_duration,
                is_zero_duration
            FROM read_parquet(?)
            WHERE {where_clause}
            """,
            [str(source), *parameters],
        )

        result = {
            "kpis": _calculate_kpis(connection),
            "monthly": _monthly_summary(connection, filters),
            "complaints": _category_summary(
                connection, "complaint_type"
            ),
            "boroughs": _category_summary(
                connection, "borough"
            ),
            "agencies": _category_summary(
                connection, "agency"
            ),
        }

    total = result["kpis"]["total_requests"]

    for key in ("monthly", "complaints", "boroughs", "agencies"):
        if int(result[key]["total_requests"].sum()) != total:
            raise RuntimeError(
                "Historical aggregate consistency check failed."
            )

    return result


@st.cache_data(ttl=300, max_entries=32, show_spinner=False)
def _cached_overview(source, size_bytes, modified_ns, filters):
    return calculate_overview(source, filters)


def load_overview(filters=None, source=None):
    """Return cached historical aggregates, never raw records."""

    source = historical_source() if source is None else Path(source)

    filters = HistoricalFilters() if filters is None else filters

    if not isinstance(filters, HistoricalFilters):
        raise TypeError("HistoricalFilters is required.")

    signature = _source_signature(source)

    return _cached_overview(*signature, filters)


def clear_historical_cache():
    """Clear only historical analytics caches."""

    _cached_filter_options.clear()
    _cached_overview.clear()
