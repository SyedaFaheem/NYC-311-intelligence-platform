"""
Execute reusable NYC 311 analytical SQL queries.

Each SQL file is executed against the cleaned Parquet
dataset, and its results are exported as a CSV report.
"""

from pathlib import Path

import duckdb


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PARQUET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nyc_311_cleaned.parquet"
)

SQL_DIR = PROJECT_ROOT / "sql"

REPORTS_DIR = (
    PROJECT_ROOT / "reports" / "sql_analysis"
)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Expected SQL files
# --------------------------------------------------

SQL_FILES = [
    "01_overview_kpis.sql",
    "02_temporal_analysis.sql",
    "03_borough_analysis.sql",
    "04_complaint_analysis.sql",
    "05_agency_performance.sql",
    "06_resolution_analysis.sql",
]


# --------------------------------------------------
# 3. Execute SQL analysis
# --------------------------------------------------

def run_sql_analysis():

    # Validate the input dataset
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {PARQUET_PATH}"
        )

    # Validate all required SQL files
    for filename in SQL_FILES:

        if not (SQL_DIR / filename).exists():
            raise FileNotFoundError(
                f"Missing SQL file: {filename}"
            )

    print("=" * 70)
    print("NYC 311 - REUSABLE SQL ANALYTICS")
    print("=" * 70)

    results = {}

    # Create an in-memory DuckDB connection
    with duckdb.connect(database=":memory:") as conn:

        conn.execute("SET memory_limit = '2GB'")
        conn.execute("SET threads = 2")

        # Create a view over the cleaned Parquet dataset
        conn.read_parquet(
            str(PARQUET_PATH)
        ).create_view("requests")

        total_requests = conn.execute("""
            SELECT COUNT(*)
            FROM requests
        """).fetchone()[0]

        print(f"\nTotal dataset records: {total_requests:,}")

        # Execute every SQL file
        for index, filename in enumerate(SQL_FILES, start=1):

            sql_path = SQL_DIR / filename

            print("\n" + "-" * 70)
            print(f"[{index}/{len(SQL_FILES)}] {filename}")
            print("-" * 70)

            # Read the SQL query
            query = sql_path.read_text(encoding="utf-8")

            # Execute and convert the aggregated result
            # into a pandas DataFrame
            result = conn.execute(query).fetchdf()

            # Generate the output CSV filename
            output_path = (
                REPORTS_DIR / f"{sql_path.stem}.csv"
            )

            # Export the analytical result
            result.to_csv(output_path, index=False)

            results[sql_path.stem] = result

            # Display query results
            if len(result) == 1:
                print(result.T.to_string(header=False))
            else:
                print(result.to_string(index=False))

            print(f"\nOutput rows: {len(result):,}")
            print(f"Saved: {output_path.name}")

    # --------------------------------------------------
    # 4. Cross-query validation
    # --------------------------------------------------

    overview = results["01_overview_kpis"].iloc[0]

    temporal = results["02_temporal_analysis"]

    borough = results["03_borough_analysis"]

    agency = results["05_agency_performance"]

    resolution = results["06_resolution_analysis"].iloc[0]

    # Verify dataset counts
    assert int(overview["total_requests"]) == total_requests

    assert int(overview["unique_requests"]) == total_requests

    # Verify monthly totals
    assert int(temporal["total_requests"].sum()) == total_requests

    # Verify borough totals
    assert int(borough["total_requests"].sum()) == total_requests

    # Verify agency totals
    assert int(agency["total_requests"].sum()) == total_requests

    # Verify status totals
    assert (
        int(overview["closed_requests"])
        + int(overview["non_closed_requests"])
        == total_requests
    )

    # Verify resolution eligibility
    assert (
        int(overview["eligible_resolution_requests"])
        == int(resolution["eligible_requests"])
    )

    assert (
        int(agency["eligible_requests"].sum())
        == int(resolution["eligible_requests"])
    )

    # Verify resolution statistics
    assert (
        overview["median_resolution_hours"]
        == resolution["median_hours"]
    )

    assert (
        overview["mean_resolution_hours"]
        == resolution["mean_hours"]
    )

    # --------------------------------------------------
    # 5. Final validation summary
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("SQL ANALYTICS VALIDATION")
    print("=" * 70)

    print(f"Total requests: {total_requests:,}")

    print(
        f"Unique requests: "
        f"{int(overview['unique_requests']):,}"
    )

    print(f"Months represented: {len(temporal)}")

    print(f"Borough categories: {len(borough)}")

    print(f"Agencies: {len(agency)}")

    print(
        f"Eligible resolution requests: "
        f"{int(resolution['eligible_requests']):,}"
    )

    print(
        f"Median resolution: "
        f"{resolution['median_hours']:.2f} hours"
    )

    print(
        f"Mean resolution: "
        f"{resolution['mean_hours']:.2f} hours"
    )

    print(f"SQL queries executed: {len(results)}")

    print("\nAll SQL analytics checks passed!")

    print("All SQL reports saved successfully!")

    print("=" * 70)


# --------------------------------------------------
# 6. Entry point
# --------------------------------------------------

if __name__ == "__main__":
    run_sql_analysis()