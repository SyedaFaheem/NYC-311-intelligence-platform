import duckdb
import pandas as pd
from pathlib import Path

# Reuse missing-value detection
from missing_values import missing_condition

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = (
    PROJECT_ROOT / "data" / "processed" / "nyc311.duckdb"
)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def clean_category(column):
    """Normalize categorical values."""

    condition = missing_condition(column)

    return f"""
        CASE
            WHEN {condition} THEN 'UNKNOWN'
            ELSE UPPER(TRIM("{column}"))
        END
    """


def clean_data():
    """Create a cleaned NYC 311 database table."""

    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found.")

    print("=" * 60)
    print("NYC 311 - DATA CLEANING PIPELINE")
    print("=" * 60)

    # Write access is required to create the cleaned table
    with duckdb.connect(str(DB_PATH)) as conn:

        conn.execute("SET memory_limit = '2GB'")
        conn.execute("SET threads = 2")

        # 1. Count original records
        raw_count = conn.execute("""
            SELECT COUNT(*)
            FROM raw_requests
        """).fetchone()[0]

        print(f"\nOriginal records: {raw_count:,}")
        print("Creating cleaned_requests table...")

        # Use a transaction so failed validation
        # does not leave a partially accepted table
        conn.execute("BEGIN TRANSACTION")

        try:

            # 2. Create cleaned table
            conn.execute(f"""
                CREATE OR REPLACE TABLE cleaned_requests AS

                WITH normalized AS (

                    SELECT

                        TRY_CAST(unique_key AS BIGINT)
                            AS unique_key,

                        TRY_CAST(created_date AS TIMESTAMP)
                            AS created_date,

                        TRY_CAST(closed_date AS TIMESTAMP)
                            AS closed_date,

                        {clean_category("agency")}
                            AS agency,

                        {clean_category("complaint_type")}
                            AS complaint_type,

                        {clean_category("descriptor")}
                            AS descriptor,

                        {clean_category("location_type")}
                            AS location_type,

                        CASE
                            WHEN regexp_full_match(
                                TRIM(incident_zip),
                                '[0-9]{{5}}'
                            )
                            THEN TRIM(incident_zip)
                            ELSE NULL
                        END AS incident_zip,

                        {clean_category("status")}
                            AS status,

                        {clean_category("borough")}
                            AS borough,

                        {clean_category("city")}
                            AS city,

                        TRY_CAST(latitude AS DOUBLE)
                            AS latitude,

                        TRY_CAST(longitude AS DOUBLE)
                            AS longitude,

                        {clean_category(
                            "open_data_channel_type"
                        )} AS open_data_channel_type,

                        regexp_extract(
                            filename, '[^/]+$'
                        ) AS filename

                    FROM raw_requests
                ),

                validated AS (

                    SELECT

                        *,

                        status = 'CLOSED'
                            AS is_closed,

                        COALESCE(
                            closed_date < created_date,
                            FALSE
                        ) AS is_negative_duration,

                        COALESCE(
                            closed_date = created_date,
                            FALSE
                        ) AS is_zero_duration,

                        COALESCE(
                            latitude BETWEEN -90 AND 90
                            AND longitude BETWEEN -180 AND 180,
                            FALSE
                        ) AS has_valid_coordinates,

                        COALESCE(
                            status = 'CLOSED'
                            AND created_date IS NOT NULL
                            AND closed_date IS NOT NULL
                            AND closed_date >= created_date,
                            FALSE
                        ) AS has_valid_resolution

                    FROM normalized
                )

                SELECT

                    unique_key,
                    created_date,
                    closed_date,
                    agency,
                    complaint_type,
                    descriptor,
                    location_type,
                    incident_zip,
                    status,
                    borough,
                    city,

                    CASE
                        WHEN has_valid_coordinates
                        THEN latitude
                        ELSE NULL
                    END AS latitude,

                    CASE
                        WHEN has_valid_coordinates
                        THEN longitude
                        ELSE NULL
                    END AS longitude,

                    open_data_channel_type,
                    filename,

                    CASE
                        WHEN has_valid_resolution
                        THEN EPOCH(
                            closed_date - created_date
                        ) / 3600.0
                        ELSE NULL
                    END AS resolution_hours,

                    is_closed,
                    has_valid_resolution,
                    is_negative_duration,
                    is_zero_duration,
                    has_valid_coordinates

                FROM validated
            """)

            # 3. Validate cleaned records
            summary = conn.execute("""
                SELECT

                    COUNT(*) AS total_records,

                    COUNT(DISTINCT unique_key)
                        AS unique_complaint_ids,

                    COUNT(*) FILTER (
                        WHERE unique_key IS NULL
                    ) AS missing_ids,

                    COUNT(*) FILTER (
                        WHERE created_date IS NULL
                    ) AS missing_created_dates,

                    COUNT(*) FILTER (
                        WHERE is_closed
                    ) AS closed_requests,

                    COUNT(*) FILTER (
                        WHERE NOT is_closed
                    ) AS non_closed_requests,

                    COUNT(*) FILTER (
                        WHERE has_valid_resolution
                    ) AS valid_resolution_records,

                    COUNT(*) FILTER (
                        WHERE resolution_hours IS NULL
                    ) AS missing_resolution_hours,

                    COUNT(*) FILTER (
                        WHERE is_negative_duration
                    ) AS negative_duration_flags,

                    COUNT(*) FILTER (
                        WHERE is_zero_duration
                    ) AS zero_duration_flags,

                    COUNT(*) FILTER (
                        WHERE resolution_hours < 0
                    ) AS invalid_resolution_targets,

                    COUNT(*) FILTER (
                        WHERE has_valid_coordinates
                    ) AS valid_coordinate_records,

                    COUNT(*) FILTER (
                        WHERE NOT has_valid_coordinates
                    ) AS invalid_coordinate_records,

                    COUNT(*) FILTER (
                        WHERE incident_zip IS NULL
                    ) AS missing_zip_codes,

                    COUNT(*) FILTER (
                        WHERE descriptor = 'UNKNOWN'
                    ) AS unknown_descriptors,

                    COUNT(*) FILTER (
                        WHERE location_type = 'UNKNOWN'
                    ) AS unknown_location_types,

                    COUNT(*) FILTER (
                        WHERE city = 'UNKNOWN'
                    ) AS unknown_cities

                FROM cleaned_requests
            """).fetchdf()

            print("\nCLEANED DATA SUMMARY:")
            print(summary.T.to_string(header=False))

            # 4. Enforce critical data quality rules
            metrics = summary.iloc[0]

            cleaned_count = int(metrics["total_records"])
            unique_ids = int(metrics["unique_complaint_ids"])

            if cleaned_count != raw_count:
                raise ValueError(
                    "Record count changed during cleaning."
                )

            if unique_ids != cleaned_count:
                raise ValueError(
                    "Complaint IDs are not unique."
                )

            if metrics["missing_ids"] != 0:
                raise ValueError("Missing complaint IDs.")

            if metrics["missing_created_dates"] != 0:
                raise ValueError("Missing creation dates.")

            if metrics["invalid_resolution_targets"] != 0:
                raise ValueError(
                    "Negative resolution targets detected."
                )

            # Check target consistency
            target_mismatches = conn.execute("""
                SELECT COUNT(*)
                FROM cleaned_requests
                WHERE has_valid_resolution
                    != (resolution_hours IS NOT NULL)
            """).fetchone()[0]

            if target_mismatches != 0:
                raise ValueError(
                    "Resolution target consistency failed."
                )

            # Commit only after validation passes
            conn.execute("COMMIT")

        except Exception:
            conn.execute("ROLLBACK")
            raise

        print("\nDATA QUALITY CHECKS:")
        print("Record count preserved: PASSED")
        print("Unique complaint IDs: PASSED")
        print("Missing complaint IDs: PASSED")
        print("Creation date completeness: PASSED")
        print("Non-negative resolution targets: PASSED")
        print("Resolution target consistency: PASSED")

        # 5. Inspect cleaned table schema
        schema = conn.execute("""
            DESCRIBE cleaned_requests
        """).fetchdf()

        print("\nCLEANED TABLE SCHEMA:")

        print(
            schema[["column_name", "column_type"]]
            .to_string(index=False)
        )

        print(f"\nTotal columns: {len(schema)}")

        # 6. Verify resolution statistics
        duration_stats = conn.execute("""
            SELECT

                COUNT(resolution_hours)
                    AS valid_records,

                ROUND(MIN(resolution_hours), 2)
                    AS minimum_hours,

                ROUND(AVG(resolution_hours), 2)
                    AS average_hours,

                ROUND(MEDIAN(resolution_hours), 2)
                    AS median_hours,

                ROUND(MAX(resolution_hours), 2)
                    AS maximum_hours

            FROM cleaned_requests
        """).fetchdf()

        print("\nCLEANED RESOLUTION STATISTICS:")
        print(duration_stats.T.to_string(header=False))

        # 7. Inspect sample cleaned records
        sample = conn.execute("""
            SELECT
                unique_key,
                created_date,
                closed_date,
                complaint_type,
                status,
                borough,
                ROUND(resolution_hours, 2)
                    AS resolution_hours,
                has_valid_resolution
            FROM cleaned_requests
            LIMIT 5
        """).fetchdf()

        print("\nSAMPLE CLEANED RECORDS:")
        print(sample.to_string(index=False))

        # 8. Save data quality reports
        summary.T.rename(
            columns={0: "value"}
        ).rename_axis("metric").to_csv(
            REPORTS_DIR / "cleaning_summary.csv"
        )

        schema.to_csv(
            REPORTS_DIR / "cleaned_data_schema.csv",
            index=False
        )

        duration_stats.to_csv(
            REPORTS_DIR / "cleaned_resolution_summary.csv",
            index=False
        )

    print("\nCleaning reports saved successfully!")
    print("Data cleaning completed successfully.")

    print(
        f"Database size: "
        f"{DB_PATH.stat().st_size / (1024 ** 2):.2f} MiB"
    )

    print("=" * 60)


if __name__ == "__main__":
    clean_data()
