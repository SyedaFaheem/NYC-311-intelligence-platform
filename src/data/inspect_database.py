import duckdb
from pathlib import Path

# Define project and database paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = (
    PROJECT_ROOT / "data" / "processed" / "nyc311.duckdb"
)


def inspect_database():
    """Inspect the combined NYC 311 dataset."""

    # Check whether the database exists
    if not DB_PATH.exists():
        raise FileNotFoundError("DuckDB database not found.")

    print("=" * 60)
    print("NYC 311 - DATABASE INSPECTION")
    print("=" * 60)

    # Open database in read-only mode
    with duckdb.connect(str(DB_PATH), read_only=True) as conn:

        conn.execute("SET memory_limit = '2GB'")
        conn.execute("SET threads = 2")

        # 1. Count total records
        total_rows = conn.execute("""
            SELECT COUNT(*)
            FROM raw_requests
        """).fetchone()[0]

        # 2. Inspect table schema
        schema = conn.execute("""
            DESCRIBE raw_requests
        """).fetchdf()

        print("\nDATASET DIMENSIONS:")
        print(f"Total rows: {total_rows:,}")
        print(f"Total columns: {len(schema)}")

        print("\nCOLUMN DATA TYPES:")
        print(
            schema[["column_name", "column_type"]]
            .to_string(index=False)
        )

        # 3. Inspect sample records
        sample = conn.execute("""
            SELECT *
            FROM raw_requests
            LIMIT 5
        """).fetchdf()

        print("\nFIRST 5 RECORDS:")
        print(sample.to_string(index=False))

        # 4. Estimate Pandas memory usage
        sample_df = conn.execute("""
            SELECT *
            FROM raw_requests
            USING SAMPLE reservoir(10000 ROWS)
            REPEATABLE (42)
        """).fetchdf()

        sample_memory = sample_df.memory_usage(
            deep=True
        ).sum()

        estimated_memory = (
            sample_memory / len(sample_df)
        ) * total_rows

        print("\nMEMORY ANALYSIS:")
        print(f"Sample rows: {len(sample_df):,}")

        print(
            f"Sample memory: "
            f"{sample_memory / (1024 ** 2):.2f} MiB"
        )

        print(
            f"Estimated full Pandas memory: "
            f"{estimated_memory / (1024 ** 3):.2f} GiB"
        )

        print(
            f"DuckDB storage size: "
            f"{DB_PATH.stat().st_size / (1024 ** 2):.2f} MiB"
        )

        # 5. Count unique categorical values
        cardinality = conn.execute("""
            SELECT
                COUNT(DISTINCT agency) AS agencies,
                COUNT(DISTINCT complaint_type) AS complaint_types,
                COUNT(DISTINCT descriptor) AS descriptors,
                COUNT(DISTINCT location_type) AS location_types,
                COUNT(DISTINCT borough) AS boroughs,
                COUNT(DISTINCT city) AS cities,
                COUNT(DISTINCT status) AS statuses,
                COUNT(DISTINCT open_data_channel_type) AS channels
            FROM raw_requests
        """).fetchdf()

        print("\nUNIQUE CATEGORY COUNTS:")
        print(cardinality.T.to_string(header=False))

        # 6. Inspect borough distribution
        boroughs = conn.execute("""
            SELECT
                borough,
                COUNT(*) AS total_requests
            FROM raw_requests
            GROUP BY borough
            ORDER BY total_requests DESC
        """).fetchdf()

        print("\nBOROUGH DISTRIBUTION:")
        print(boroughs.to_string(index=False))

        # 7. Inspect complaint status distribution
        statuses = conn.execute("""
            SELECT
                status,
                COUNT(*) AS total_requests
            FROM raw_requests
            GROUP BY status
            ORDER BY total_requests DESC
        """).fetchdf()

        print("\nSTATUS DISTRIBUTION:")
        print(statuses.to_string(index=False))

        # 8. Find top 10 complaint types
        complaints = conn.execute("""
            SELECT
                complaint_type,
                COUNT(*) AS total_requests
            FROM raw_requests
            GROUP BY complaint_type
            ORDER BY total_requests DESC
            LIMIT 10
        """).fetchdf()

        print("\nTOP 10 COMPLAINT TYPES:")
        print(complaints.to_string(index=False))

    print("\nDatabase inspection completed.")
    print("=" * 60)


if __name__ == "__main__":
    inspect_database()
