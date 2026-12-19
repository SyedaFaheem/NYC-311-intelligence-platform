from pathlib import Path
import pandas as pd

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Define the expected dataset columns
EXPECTED_COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "status",
    "borough",
    "city",
    "latitude",
    "longitude",
    "open_data_channel_type"
]


def get_csv_files():
    """Find all raw CSV files."""

    files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError("No CSV files found.")

    return files


def validate_schema(file_path):
    """Check whether a CSV has the expected columns."""

    columns = pd.read_csv(file_path, nrows=0).columns

    missing = set(EXPECTED_COLUMNS) - set(columns)
    unexpected = set(columns) - set(EXPECTED_COLUMNS)

    if missing or unexpected:
        raise ValueError(
            f"Schema mismatch in {file_path.name}. "
            f"Missing: {missing}. "
            f"Unexpected: {unexpected}"
        )

    return True


def load_csv(file_path, nrows=None):
    """Load a single CSV file."""

    validate_schema(file_path)

    df = pd.read_csv(
        file_path,
        dtype={
            "unique_key": "Int64",
            "incident_zip": "string"
        },
        nrows=nrows,
        low_memory=False
    )

    return df


# Test the functions
if __name__ == "__main__":

    files = get_csv_files()

    print("=" * 60)
    print("NYC 311 - DATA LOADING TEST")
    print("=" * 60)

    print(f"Total CSV files: {len(files)}")

    for file in files:
        validate_schema(file)
        print(f"Schema validated: {file.name}")

    # Load 1,000 records for testing
    sample_df = load_csv(files[0], nrows=1000)

    print("\nSample loaded successfully!")
    print(f"Rows: {sample_df.shape[0]}")
    print(f"Columns: {sample_df.shape[1]}")

    print("\nData types:")
    print(sample_df.dtypes)

    print("\nData loading test completed.")
