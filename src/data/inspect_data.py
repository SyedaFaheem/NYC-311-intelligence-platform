from pathlib import Path
import pandas as pd

# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Locate the raw dataset folder
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Find all CSV files
csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

# Display the total number of files
print("=" * 60)
print("NYC 311 - RAW DATA INSPECTION")
print("=" * 60)

print(f"Total CSV files: {len(csv_files)}")

# Calculate total file size
total_size = 0

# Inspect each CSV file
for file in csv_files:

    # Calculate file size in MB
    size_mb = file.stat().st_size / (1024 ** 2)
    total_size += size_mb

    # Read only the first 5 records
    df = pd.read_csv(file, nrows=5)

    print(f"\nFile: {file.name}")
    print(f"Size: {size_mb:.2f} MB")
    print(f"Number of columns: {len(df.columns)}")

print("\n" + "=" * 60)
print(f"Total dataset size: {total_size:.2f} MB")
print("=" * 60)

# Inspect the columns of the first CSV file
if csv_files:
    sample = pd.read_csv(csv_files[0], nrows=5)

    print("\nCOLUMN NAMES:")

    for number, column in enumerate(sample.columns, start=1):
        print(f"{number}. {column}")

    print("\nFIRST 5 RECORDS:")
    print(sample.to_string(index=False))
else:
    print("No CSV files found.")
