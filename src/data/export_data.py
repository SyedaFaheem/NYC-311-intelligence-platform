import duckdb
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

DB_PATH = PROCESSED_DIR / "nyc311.duckdb"

PARQUET_PATH = (
    PROCESSED_DIR / "nyc_311_cleaned.parquet"
)

TEMP_PATH = (
    PROCESSED_DIR / "nyc_311_cleaned.tmp.parquet"
)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def export_data():
    """Export and validate the cleaned Parquet dataset."""

    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found.")

    print("=" * 60)
    print("NYC 311 - PARQUET EXPORT")
    print("=" * 60)

    try:

        with duckdb.connect(
            str(DB_PATH),
            read_only=True
        ) as conn:

            conn.execute("SET memory_limit = '2GB'")
            conn.execute("SET threads = 2")

            # 1. Inspect cleaned database table
            source_summary = conn.execute("""
                SELECT
                    COUNT(*) AS total_records,

                    COUNT(DISTINCT unique_key)
                        AS unique_ids,

                    COUNT(resolution_hours)
                        AS valid_resolution_records,

                    ROUND(MEDIAN(resolution_hours), 2)
                        AS median_resolution_hours

                FROM cleaned_requests
            """).fetchdf()

            source_schema = conn.execute("""
                DESCRIBE cleaned_requests
            """).fetchdf()

            source_count = int(
                source_summary["total_records"].iloc[0]
            )

            print(f"\nSource records: {source_count:,}")
            print(f"Source columns: {len(source_schema)}")

            # 2. Remove an old temporary export if present
            TEMP_PATH.unlink(missing_ok=True)

            print("\nExporting cleaned data to Parquet...")

            # Escape single quotes in the local file path
            export_path = str(TEMP_PATH).replace(
                "'", "''"
            )

            # 3. Export directly from DuckDB
            conn.execute(f"""
                COPY cleaned_requests
                TO '{export_path}'
                (
                    FORMAT PARQUET,
                    COMPRESSION ZSTD,
                    ROW_GROUP_SIZE 100000
                )
            """)

            print("Temporary Parquet export created.")

            # 4. Validate exported data using DuckDB
            parquet_summary = conn.execute("""
                SELECT
                    COUNT(*) AS total_records,

                    COUNT(DISTINCT unique_key)
                        AS unique_ids,

                    COUNT(resolution_hours)
                        AS valid_resolution_records,

                    ROUND(MEDIAN(resolution_hours), 2)
                        AS median_resolution_hours

                FROM read_parquet(?)
            """, [str(TEMP_PATH)]).fetchdf()

            print("\nPARQUET VALIDATION SUMMARY:")
            print(
                parquet_summary.T.to_string(header=False)
            )

            # Compare source and exported metrics
            if not source_summary.equals(parquet_summary):
                raise ValueError(
                    "Parquet metrics do not match source."
                )

            # 5. Validate Parquet schema
            parquet_schema = conn.execute("""
                DESCRIBE
                SELECT *
                FROM read_parquet(?)
            """, [str(TEMP_PATH)]).fetchdf()

            schema_columns = [
                "column_name",
                "column_type"
            ]

            if not source_schema[schema_columns].equals(
                parquet_schema[schema_columns]
            ):
                raise ValueError(
                    "Parquet schema does not match source."
                )

            print("\nPARQUET SCHEMA:")
            print(
                parquet_schema[schema_columns]
                .to_string(index=False)
            )

        # 6. Inspect Parquet metadata with PyArrow
        parquet_file = pq.ParquetFile(TEMP_PATH)
        metadata = parquet_file.metadata

        metadata_rows = metadata.num_rows
        metadata_columns = metadata.num_columns
        row_groups = metadata.num_row_groups

        compression = (
            metadata.row_group(0)
            .column(0)
            .compression
        )

        print("\nPARQUET METADATA:")
        print(f"Total rows: {metadata_rows:,}")
        print(f"Total columns: {metadata_columns}")
        print(f"Row groups: {row_groups}")
        print(f"Compression: {compression}")

        if metadata_rows != source_count:
            raise ValueError(
                "Parquet metadata row count mismatch."
            )

        if metadata_columns != len(source_schema):
            raise ValueError(
                "Parquet metadata column count mismatch."
            )

        # 7. Read a small batch into Pandas
        batch = next(
            parquet_file.iter_batches(
                batch_size=5,
                columns=[
                    "unique_key",
                    "created_date",
                    "complaint_type",
                    "borough",
                    "resolution_hours"
                ]
            )
        )

        sample_df = batch.to_pandas()

        print("\nPANDAS SAMPLE:")
        print(sample_df.to_string(index=False))

        print("\nPANDAS DATA TYPES:")
        print(sample_df.dtypes)

        # Close the Parquet reader before renaming
        parquet_file.close()

        # 8. Replace final file only after validation
        TEMP_PATH.replace(PARQUET_PATH)

    except Exception:

        TEMP_PATH.unlink(missing_ok=True)
        raise

    # 9. Calculate storage statistics
    raw_size = sum(
        file.stat().st_size
        for file in RAW_DIR.glob("*.csv")
    )

    parquet_size = PARQUET_PATH.stat().st_size
    database_size = DB_PATH.stat().st_size

    reduction = (
        1 - parquet_size / raw_size
    ) * 100

    compression_ratio = raw_size / parquet_size

    print("\nSTORAGE ANALYSIS:")
    print(f"Raw CSV size: {raw_size / 1024**2:.2f} MiB")
    print(f"DuckDB size: {database_size / 1024**2:.2f} MiB")
    print(f"Parquet size: {parquet_size / 1024**2:.2f} MiB")
    print(f"Storage reduction: {reduction:.2f}%")
    print(f"Size ratio: {compression_ratio:.2f}x")

    # 10. Save export summary
    export_summary = pd.DataFrame({
        "metric": [
            "total_records",
            "total_columns",
            "row_groups",
            "compression",
            "raw_csv_size_mib",
            "duckdb_size_mib",
            "parquet_size_mib",
            "storage_reduction_percentage",
            "raw_to_parquet_size_ratio"
        ],
        "value": [
            metadata_rows,
            metadata_columns,
            row_groups,
            compression,
            round(raw_size / 1024**2, 2),
            round(database_size / 1024**2, 2),
            round(parquet_size / 1024**2, 2),
            round(reduction, 2),
            round(compression_ratio, 2)
        ]
    })

    export_summary.to_csv(
        REPORTS_DIR / "parquet_export_summary.csv",
        index=False
    )

    print("\nEXPORT QUALITY CHECKS:")
    print("Record count: PASSED")
    print("Unique ID count: PASSED")
    print("Resolution statistics: PASSED")
    print("Column names and data types: PASSED")
    print("Parquet metadata: PASSED")
    print("Pandas compatibility: PASSED")

    print("\nParquet export completed successfully!")
    print(f"File location: {PARQUET_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    export_data()
