import duckdb
import pandas as pd
from pathlib import Path

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = (
    PROJECT_ROOT / "data" / "processed" / "nyc311.duckdb"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def missing_condition(column):
    """Return a SQL condition for missing values."""

    return f"""
        (
            "{column}" IS NULL
            OR LOWER(TRIM("{column}"))
                IN ('', 'nan', 'null', 'none', 'n/a')
        )
    """


def analyze_missing_values():
    """Analyze missing values in the raw dataset."""

    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found.")

    print("=" * 60)
    print("NYC 311 - MISSING VALUE ANALYSIS")
    print("=" * 60)

    with duckdb.connect(str(DB_PATH), read_only=True) as conn:

        conn.execute("SET memory_limit = '2GB'")
        conn.execute("SET threads = 2")

        # 1. Count total records
        total_rows = conn.execute("""
            SELECT COUNT(*)
            FROM raw_requests
        """).fetchone()[0]

        print(f"\nTotal records: {total_rows:,}")

        # 2. Retrieve all column names
        schema = conn.execute("""
            DESCRIBE raw_requests
        """).fetchdf()

        columns = schema["column_name"].tolist()

        # 3. Build missing-value aggregation expressions
        expressions = []

        for column in columns:

            condition = missing_condition(column)

            expressions.append(f"""
                COUNT(*) FILTER (
                    WHERE {condition}
                ) AS "{column}"
            """)

        # 4. Count missing values in a single query
        query = (
            "SELECT "
            + ", ".join(expressions)
            + " FROM raw_requests"
        )

        counts = conn.execute(query).fetchdf()

        # 5. Create a missing-value summary
        results = []

        for column in columns:

            missing_count = int(counts[column].iloc[0])

            missing_percentage = (
                missing_count / total_rows
            ) * 100

            results.append({
                "column": column,
                "total_records": total_rows,
                "missing_count": missing_count,
                "non_missing_count": total_rows - missing_count,
                "missing_percentage": round(
                    missing_percentage, 4
                )
            })

        missing_df = pd.DataFrame(results)

        # Sort from highest to lowest missing percentage
        missing_df = missing_df.sort_values(
            "missing_percentage",
            ascending=False
        )

        print("\nMISSING VALUE SUMMARY:")
        print(missing_df.to_string(index=False))

        # 6. Investigate missing closure dates by status
        closed_date_condition = missing_condition(
            "closed_date"
        )

        closure_analysis = conn.execute(f"""
            SELECT
                status,
                COUNT(*) AS total_requests,

                COUNT(*) FILTER (
                    WHERE {closed_date_condition}
                ) AS missing_closed_date,

                ROUND(
                    100.0 * COUNT(*) FILTER (
                        WHERE {closed_date_condition}
                    ) / COUNT(*),
                    2
                ) AS missing_percentage

            FROM raw_requests
            GROUP BY status
            ORDER BY total_requests DESC
        """).fetchdf()

        print("\nMISSING CLOSED DATES BY STATUS:")
        print(closure_analysis.to_string(index=False))

        # 7. Analyze missing geographic coordinates
        latitude_condition = missing_condition("latitude")
        longitude_condition = missing_condition("longitude")

        geo_analysis = conn.execute(f"""
            SELECT
                borough,
                COUNT(*) AS total_requests,

                COUNT(*) FILTER (
                    WHERE {latitude_condition}
                    OR {longitude_condition}
                ) AS missing_coordinates

            FROM raw_requests
            GROUP BY borough
            ORDER BY total_requests DESC
        """).fetchdf()

        print("\nMISSING COORDINATES BY BOROUGH:")
        print(geo_analysis.to_string(index=False))

        # 8. Check unspecified or unknown boroughs
        unspecified_boroughs = conn.execute("""
            SELECT
                borough,
                COUNT(*) AS total_requests
            FROM raw_requests
            WHERE LOWER(TRIM(borough))
                IN ('unspecified', 'unknown')
            GROUP BY borough
        """).fetchdf()

        print("\nUNSPECIFIED OR UNKNOWN BOROUGHS:")
        print(unspecified_boroughs.to_string(index=False))

        # 9. Count records with missing critical fields
        critical_columns = [
            "unique_key",
            "created_date",
            "complaint_type"
        ]

        critical_condition = " OR ".join(
            missing_condition(column)
            for column in critical_columns
        )

        critical_missing = conn.execute(f"""
            SELECT COUNT(*)
            FROM raw_requests
            WHERE {critical_condition}
        """).fetchone()[0]

        print("\nCRITICAL FIELD ANALYSIS:")
        print(
            f"Records with missing critical fields: "
            f"{critical_missing:,}"
        )

        # 10. Save analysis results
        missing_df.to_csv(
            REPORTS_DIR / "missing_values_summary.csv",
            index=False
        )

        closure_analysis.to_csv(
            REPORTS_DIR / "missing_closure_by_status.csv",
            index=False
        )

        geo_analysis.to_csv(
            REPORTS_DIR / "missing_coordinates_by_borough.csv",
            index=False
        )

    print("\nReports saved successfully!")
    print("Missing value analysis completed.")
    print("=" * 60)


if __name__ == "__main__":
    analyze_missing_values()
