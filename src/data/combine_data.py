import duckdb
from pathlib import Path
from load_data import get_csv_files, validate_schema

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Ensure the processed folder exists
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Define database location
DB_PATH = PROCESSED_DIR / "nyc311.duckdb"


def combine_csv_files():
    """Combine monthly CSV files into a DuckDB table."""

    # Find and validate all CSV files
    files = get_csv_files()

    if len(files) != 12:
        raise ValueError("Expected exactly 12 monthly CSV files.")

    for file in files:
        validate_schema(file)

    # Convert paths into strings for DuckDB
    file_paths = [str(file) for file in files]

    print("=" * 60)
    print("NYC 311 - COMBINE MONTHLY DATASETS")
    print("=" * 60)

    print(f"Combining {len(files)} CSV files...")

    # Connect to the local database
    with duckdb.connect(str(DB_PATH)) as conn:

        # Limit memory usage
        conn.execute("SET memory_limit = '2GB'")
        conn.execute("SET threads = 2")

        # Combine CSV files into a single table
        # Keep raw columns as text until validation
        conn.execute("""
            CREATE OR REPLACE TABLE raw_requests AS
            SELECT *
            FROM read_csv(
                ?,
                header = true,
                all_varchar = true,
                union_by_name = true,
                filename = true
            )
        """, [file_paths])

        # Count total records
        total_rows = conn.execute("""
            SELECT COUNT(*)
            FROM raw_requests
        """).fetchone()[0]

        print(f"\nTotal combined records: {total_rows:,}")

        # Count records from each source file
        monthly_counts = conn.execute("""
            SELECT
                filename,
                COUNT(*) AS total_records
            FROM raw_requests
            GROUP BY filename
            ORDER BY filename
        """).fetchall()

        print("\nRECORDS PER FILE:")

        for filename, count in monthly_counts:
            print(f"{Path(filename).name}: {count:,}")

        # Display table structure
        print("\nTABLE STRUCTURE:")

        schema = conn.execute("""
            DESCRIBE raw_requests
        """).fetchdf()

        print(schema.to_string(index=False))

    print("\nDatabase created successfully!")
    print(f"Database location: {DB_PATH}")

    size_mb = DB_PATH.stat().st_size / (1024 ** 2)

    print(f"Database size: {size_mb:.2f} MiB")
    print("=" * 60)


if __name__ == "__main__":
    combine_csv_files()
