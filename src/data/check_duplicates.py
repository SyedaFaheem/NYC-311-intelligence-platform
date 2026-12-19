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


def check_duplicates():
    """Analyze duplicate records and complaint IDs."""

    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found.")

    print("=" * 60)
    print("NYC 311 - DUPLICATE ANALYSIS")
    print("=" * 60)

    with duckdb.connect(str(DB_PATH), read_only=True) as conn:

        conn.execute("SET memory_limit = '2GB'")
        conn.execute("SET threads = 2")

        # 1. Count total records
        total_rows = conn.execute("""
            SELECT COUNT(*)
            FROM raw_requests
        """).fetchone()[0]

        # 2. Count distinct complaint IDs
        unique_ids = conn.execute("""
            SELECT COUNT(DISTINCT unique_key)
            FROM raw_requests
        """).fetchone()[0]

        duplicate_id_rows = total_rows - unique_ids

        print("\nUNIQUE ID ANALYSIS:")
        print(f"Total records: {total_rows:,}")
        print(f"Unique complaint IDs: {unique_ids:,}")
        print(f"Excess rows by ID: {duplicate_id_rows:,}")

        print(
            f"ID duplication percentage: "
            f"{duplicate_id_rows / total_rows * 100:.6f}%"
        )

        # 3. Count IDs appearing more than once
        repeated_ids = conn.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT unique_key
                FROM raw_requests
                GROUP BY unique_key
                HAVING COUNT(*) > 1
            ) AS duplicates
        """).fetchone()[0]

        print(f"Repeated complaint IDs: {repeated_ids:,}")

        # 4. Count exact duplicate records
        # Exclude filename because it is metadata
        distinct_rows = conn.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT * EXCLUDE (filename)
                FROM raw_requests
            ) AS distinct_requests
        """).fetchone()[0]

        exact_duplicates = total_rows - distinct_rows

        print("\nEXACT DUPLICATE ANALYSIS:")
        print(f"Distinct records: {distinct_rows:,}")
        print(f"Exact duplicate excess rows: {exact_duplicates:,}")

        # 5. Count conflicting duplicate IDs
        conflicting_ids = conn.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT unique_key
                FROM (
                    SELECT DISTINCT * EXCLUDE (filename)
                    FROM raw_requests
                ) AS distinct_requests
                GROUP BY unique_key
                HAVING COUNT(*) > 1
            ) AS conflicts
        """).fetchone()[0]

        print("\nCONFLICTING ID ANALYSIS:")
        print(f"IDs with different records: {conflicting_ids:,}")

        # 6. Check duplicates across source files
        cross_file_duplicates = conn.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT unique_key
                FROM raw_requests
                GROUP BY unique_key
                HAVING COUNT(DISTINCT filename) > 1
            ) AS cross_file
        """).fetchone()[0]

        print("\nCROSS-FILE DUPLICATE ANALYSIS:")
        print(
            f"IDs appearing in multiple files: "
            f"{cross_file_duplicates:,}"
        )

        # 7. Validate numeric complaint IDs
        invalid_ids = conn.execute("""
            SELECT COUNT(*)
            FROM raw_requests
            WHERE TRY_CAST(unique_key AS BIGINT) IS NULL
               OR NOT regexp_full_match(
                   TRIM(unique_key), '[0-9]+'
               )
               OR TRY_CAST(unique_key AS BIGINT) <= 0
        """).fetchone()[0]

        print("\nID FORMAT VALIDATION:")
        print(f"Invalid complaint IDs: {invalid_ids:,}")

        # 8. Inspect examples of repeated IDs
        duplicate_examples = conn.execute("""
            SELECT
                unique_key,
                COUNT(*) AS occurrences,
                COUNT(DISTINCT filename) AS source_files,
                COUNT(DISTINCT status) AS status_count
            FROM raw_requests
            GROUP BY unique_key
            HAVING COUNT(*) > 1
            ORDER BY occurrences DESC, unique_key
            LIMIT 20
        """).fetchdf()

        print("\nDUPLICATE ID EXAMPLES:")

        if duplicate_examples.empty:
            print("No duplicate complaint IDs found.")
        else:
            print(duplicate_examples.to_string(index=False))

        # 9. Create a summary report
        summary = pd.DataFrame({
            "metric": [
                "total_records",
                "unique_complaint_ids",
                "excess_rows_by_id",
                "repeated_complaint_ids",
                "distinct_records",
                "exact_duplicate_excess_rows",
                "conflicting_duplicate_ids",
                "cross_file_duplicate_ids",
                "invalid_complaint_ids"
            ],
            "value": [
                total_rows,
                unique_ids,
                duplicate_id_rows,
                repeated_ids,
                distinct_rows,
                exact_duplicates,
                conflicting_ids,
                cross_file_duplicates,
                invalid_ids
            ]
        })

        # 10. Save reports
        summary.to_csv(
            REPORTS_DIR / "duplicate_summary.csv",
            index=False
        )

        duplicate_examples.to_csv(
            REPORTS_DIR / "duplicate_examples.csv",
            index=False
        )

    print("\nDuplicate reports saved successfully!")
    print("Duplicate analysis completed.")
    print("=" * 60)


if __name__ == "__main__":
    check_duplicates()
