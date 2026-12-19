import duckdb
import pandas as pd
from pathlib import Path

# Reuse missing-value detection from Task 2.5
from missing_values import missing_condition

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = (
    PROJECT_ROOT / "data" / "processed" / "nyc311.duckdb"
)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def validate_dates():
    """Validate creation and closure timestamps."""

    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found.")

    print("=" * 60)
    print("NYC 311 - DATE VALIDATION")
    print("=" * 60)

    with duckdb.connect(str(DB_PATH), read_only=True) as conn:

        conn.execute("SET memory_limit = '2GB'")
        conn.execute("SET threads = 2")

        # 1. Identify missing date values
        created_missing = missing_condition("created_date")
        closed_missing = missing_condition("closed_date")

        # 2. Create a temporary view with parsed timestamps
        conn.execute(f"""
            CREATE TEMP VIEW date_validation AS
            SELECT
                unique_key,
                status,
                filename,

                {created_missing} AS created_missing,
                {closed_missing} AS closed_missing,

                TRY_CAST(created_date AS TIMESTAMP)
                    AS created_ts,

                TRY_CAST(closed_date AS TIMESTAMP)
                    AS closed_ts

            FROM raw_requests
        """)

        # 3. Validate date formats and durations
        summary = conn.execute("""
            SELECT
                COUNT(*) AS total_records,

                COUNT(*) FILTER (
                    WHERE created_missing
                ) AS missing_created_dates,

                COUNT(*) FILTER (
                    WHERE closed_missing
                ) AS missing_closed_dates,

                COUNT(*) FILTER (
                    WHERE NOT created_missing
                    AND created_ts IS NULL
                ) AS invalid_created_dates,

                COUNT(*) FILTER (
                    WHERE NOT closed_missing
                    AND closed_ts IS NULL
                ) AS invalid_closed_dates,

                COUNT(*) FILTER (
                    WHERE closed_ts < created_ts
                ) AS negative_durations,

                COUNT(*) FILTER (
                    WHERE closed_ts = created_ts
                ) AS zero_durations,

                COUNT(*) FILTER (
                    WHERE YEAR(created_ts) != 2025
                ) AS created_outside_2025,

                COUNT(*) FILTER (
                    WHERE YEAR(closed_ts) > 2025
                ) AS closed_after_2025

            FROM date_validation
        """).fetchdf()

        print("\nDATE VALIDATION SUMMARY:")

        print(summary.T.to_string(header=False))

        # 4. Inspect earliest and latest timestamps
        date_range = conn.execute("""
            SELECT
                MIN(created_ts) AS earliest_created,
                MAX(created_ts) AS latest_created,
                MIN(closed_ts) AS earliest_closed,
                MAX(closed_ts) AS latest_closed
            FROM date_validation
        """).fetchdf()

        print("\nDATE RANGE:")
        print(date_range.T.to_string(header=False))

        # 5. Check monthly date coverage
        monthly_counts = conn.execute("""
            SELECT
                YEAR(created_ts) AS year,
                MONTH(created_ts) AS month,
                COUNT(*) AS total_requests
            FROM date_validation
            WHERE created_ts IS NOT NULL
            GROUP BY year, month
            ORDER BY year, month
        """).fetchdf()

        print("\nMONTHLY COMPLAINT COUNTS:")
        print(monthly_counts.to_string(index=False))

        # 6. Validate each monthly source file
        file_coverage = conn.execute("""
            SELECT
                regexp_extract(
                    filename, '[^/]+$'
                ) AS source_file,

                COUNT(*) AS total_records,

                MIN(created_ts) AS earliest_created,
                MAX(created_ts) AS latest_created,

                COUNT(DISTINCT DATE_TRUNC(
                    'month', created_ts
                )) AS distinct_months

            FROM date_validation
            GROUP BY source_file
            ORDER BY source_file
        """).fetchdf()

        # Expected month for each source file
        expected_months = {
            "jan.csv": 1,
            "feb.csv": 2,
            "march.csv": 3,
            "april.csv": 4,
            "may.csv": 5,
            "june.csv": 6,
            "july.csv": 7,
            "aug.csv": 8,
            "sep.csv": 9,
            "oct.csv": 10,
            "nov.csv": 11,
            "dec.csv": 12
        }

        file_coverage["expected_month"] = (
            file_coverage["source_file"]
            .map(expected_months)
        )

        file_coverage["month_valid"] = (
            (file_coverage["distinct_months"] == 1)
            & (
                file_coverage["earliest_created"].dt.month
                == file_coverage["expected_month"]
            )
            & (
                file_coverage["earliest_created"].dt.year
                == 2025
            )
        )

        print("\nSOURCE FILE DATE COVERAGE:")
        print(file_coverage.to_string(index=False))

        # 7. Analyze valid resolution durations
        # Only include closed complaints with valid dates
        duration_stats = conn.execute("""
            WITH durations AS (
                SELECT
                    EPOCH(closed_ts - created_ts)
                    / 3600.0 AS resolution_hours
                FROM date_validation
                WHERE LOWER(TRIM(status)) = 'closed'
                  AND created_ts IS NOT NULL
                  AND closed_ts IS NOT NULL
                  AND closed_ts >= created_ts
            )

            SELECT
                COUNT(*) AS valid_resolution_records,

                ROUND(MIN(resolution_hours), 2)
                    AS minimum_hours,

                ROUND(AVG(resolution_hours), 2)
                    AS average_hours,

                ROUND(MEDIAN(resolution_hours), 2)
                    AS median_hours,

                ROUND(
                    QUANTILE_CONT(resolution_hours, 0.90),
                    2
                ) AS p90_hours,

                ROUND(
                    QUANTILE_CONT(resolution_hours, 0.95),
                    2
                ) AS p95_hours,

                ROUND(
                    QUANTILE_CONT(resolution_hours, 0.99),
                    2
                ) AS p99_hours,

                ROUND(MAX(resolution_hours), 2)
                    AS maximum_hours

            FROM durations
        """).fetchdf()

        print("\nRESOLUTION DURATION STATISTICS:")
        print(duration_stats.T.to_string(header=False))

        # 8. Inspect negative duration examples
        negative_examples = conn.execute("""
            SELECT
                unique_key,
                status,
                created_ts,
                closed_ts,

                ROUND(
                    EPOCH(closed_ts - created_ts)
                    / 3600.0,
                    2
                ) AS resolution_hours

            FROM date_validation
            WHERE closed_ts < created_ts
            ORDER BY resolution_hours
            LIMIT 10
        """).fetchdf()

        print("\nNEGATIVE DURATION EXAMPLES:")

        if negative_examples.empty:
            print("No negative durations found.")
        else:
            print(negative_examples.to_string(index=False))

        # 9. Save data quality reports
        summary.T.rename(
            columns={0: "value"}
        ).rename_axis("metric").to_csv(
            REPORTS_DIR / "date_validation_summary.csv"
        )

        date_range.to_csv(
            REPORTS_DIR / "date_range_summary.csv",
            index=False
        )

        monthly_counts.to_csv(
            REPORTS_DIR / "monthly_request_counts.csv",
            index=False
        )

        file_coverage.to_csv(
            REPORTS_DIR / "source_file_date_coverage.csv",
            index=False
        )

        duration_stats.to_csv(
            REPORTS_DIR / "resolution_duration_summary.csv",
            index=False
        )

        negative_examples.to_csv(
            REPORTS_DIR / "negative_duration_examples.csv",
            index=False
        )

    print("\nDate validation reports saved successfully!")
    print("Date validation completed.")
    print("=" * 60)


if __name__ == "__main__":
    validate_dates()
